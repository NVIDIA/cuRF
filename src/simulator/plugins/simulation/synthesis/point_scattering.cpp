// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Point scattering: model bindings, preparation and host target queries.
 *
 * Points borrows its IPointScene and IRcsModel and keeps per-block copies of
 * the target rows (identities, fluctuation models, nominal RCS m^2 and
 * coefficients); scattering_kernels.cu has the scene and RCS models evaluate
 * every TX row on the device and turns the results into carriers. prepare
 * allocates the device storage and the mapped fault word; no CUDA work is
 * queued here.
 */
#include <cstdio>
#include <curf/core/constants.hpp>
#include <curf/core/diagnostics.hpp>
#include <curf/simulator/runtime/executor.hpp>

#include "common/models.hpp"
#include "scene/point_kernels.hpp"
#include "synthesis/rcs_geometry.hpp"

namespace curf::scene::detail {
  // Block retirement must precede any scene update, because carriers borrow
  // the derived target rows. Points provides per-window truth.
  ModelInfo Points::metadata() noexcept {
    ModelInfo value = model_info("curf.simulation.scattering.points",
                                 "IScatteringMechanism",
                                 ReusePolicy::block_retired);
    value.interface_minor = 1;  // IScatteringMechanism 1.1: kMechanismProvidesTruth
    value.capabilities = kMechanismProvidesTruth;
    return value;
  }

  ModelInfo Points::info() const noexcept { return metadata(); }

  // The carrier header stores the target count as int32.
  Status Points::bind(const ModelBindings& bindings) noexcept {
    const auto* scene = dynamic_cast<const IPointScene*>(bindings.at(0));
    const auto* rcs = dynamic_cast<const IRcsModel*>(bindings.at(1));
    if (prepared_ || scene_ || !scene || !rcs || scene->target_capacity() < 0)
      return invalid("points needs one scene and one rcs binding before prepare");
    if (scene->target_capacity() > std::numeric_limits<std::int32_t>::max())
      return unsupported("point count is not representable by the carrier header");

    try {
      const auto capacity = static_cast<std::size_t>(scene->target_capacity());
      target_ids_.resize(capacity);
      scene_rows_.resize(capacity);
      queries_.resize(capacity);
      capacity_ = capacity;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "point snapshot allocation failed");
    } catch (...) {
      return invalid("point snapshot capacity is not representable");
    }
    scene_ = scene;
    rcs_ = rcs;
    return success();
  }

  // Require the bindings, then adopt this run's scene identity.
  void log_point_fault(std::uint64_t target_id,
                       double time_s,
                       std::int64_t gps_ns,
                       const char* what) noexcept {
    char detail[384];
    std::snprintf(detail,
                  sizeof(detail),
                  "point target %llu at %.9g s after the first block (GPS %lld ns): %s",
                  static_cast<unsigned long long>(target_id),
                  time_s,
                  static_cast<long long>(gps_ns),
                  what);
    log(LogLevel::error, detail);
  }

  Status Points::prepare(const RunContext& run) noexcept {
    Status status = prepare_once(prepared_, run);
    if (!is_ok(status)) return status;
    if (!scene_ || !rcs_) {
      prepared_ = false;
      return invalid("point scene is not bound");
    }

    scenario_ = run.scene->scenario_id;
    version_ = run.scene->version;

    // Device storage for one chunk of TX rows: about 64k carriers, or one TX
    // row when the scene is larger, and at most kMaximumHistory rows.
    constexpr std::size_t chunk_carriers = std::size_t{1} << 16;
    const std::size_t rows =
        capacity_ ? std::min(kMaximumHistory, std::max<std::size_t>(1, chunk_carriers / capacity_))
                  : 0;
    StorageLayout layout{};
    layout.rows = rows;
    const std::size_t positions = align_device_bytes(kMaximumHistory * 3 * sizeof(double));
    const std::size_t looks = align_device_bytes(rows * capacity_ * 3 * sizeof(double));
    layout.tx_positions = align_device_bytes(capacity_ * 2 * sizeof(double));
    layout.rx_positions = layout.tx_positions + positions;
    layout.wavelengths = layout.rx_positions + positions;
    layout.target_ids = layout.wavelengths + align_device_bytes(kMaximumHistory * sizeof(double));
    layout.tx_times = layout.target_ids + align_device_bytes(capacity_ * sizeof(std::uint64_t));
    layout.states = layout.tx_times + align_device_bytes(kMaximumHistory * sizeof(double));
    layout.rcs = layout.states + align_device_bytes(rows * capacity_ * 6 * sizeof(double));
    layout.tx_look = layout.rcs + align_device_bytes(rows * capacity_ * sizeof(double));
    layout.rx_look = layout.tx_look + looks;
    layout.models = layout.rx_look + looks;
    layout.bytes = layout.models + std::max(scene_->evaluate_workspace_bytes(rows, capacity_),
                                            rcs_->sample_workspace_bytes(capacity_, rows));
    if (capacity_) {
      const std::int64_t bytes[] = {static_cast<std::int64_t>(layout.bytes)};
      status = prepare_tensor(run, DType::u8, Device::cuda, bytes, storage_);
    }
    // The fault record starts clear; it is host memory, so no device work.
    const std::int64_t word[] = {kFaultRecordWords};
    if (is_ok(status)) status = prepare_tensor(run, DType::u32, Device::host_pinned, word, fault_);
    void* device = nullptr;
    if (is_ok(status)) status = cuda_status(cudaHostGetDevicePointer(&device, fault_.data(), 0));
    if (!is_ok(status)) {
      prepared_ = false;
      return status;
    }
    layout_ = layout;
    fault_host_ = static_cast<unsigned*>(fault_.data());
    fault_device_ = static_cast<unsigned*>(device);
    for (std::int64_t i = 0; i < kFaultRecordWords; ++i)
      __atomic_store_n(fault_host_ + i, 0u, __ATOMIC_RELAXED);
    first_epoch_known_ = fault_logged_ = false;
    try {
      upload_.resize(layout.states);
    } catch (const std::bad_alloc&) {
      prepared_ = false;
      return failure(StatusCode::out_of_memory, "point upload staging allocation failed");
    }
    return success();
  }

  Status Points::capacity(MechanismCapacity& out) const noexcept {
    if (!scene_) return invalid("point scene is not bound");
    out = {static_cast<std::int64_t>(capacity_), 1};
    return success();
  }

  Status Points::prepare_collection(const SceneSnapshot& scene,
                                    const CollectionLookahead& lookahead,
                                    const ExecCtx& /*ctx*/) noexcept {
    if (!prepared_ || scene.scenario_id != scenario_ || scene.version != version_)
      return invalid("point collection scene differs");
    collection_ = lookahead.collection_id;
    return success();
  }

  // RCS fluctuation is drawn later per source time, so only the IDs are kept.
  Status Points::refresh_scene(Epoch epoch) const noexcept {
    snapshot_valid_ = false;
    std::size_t actual = 0;
    const Status status = scene_->snapshot(epoch, std::span(scene_rows_), actual);
    if (!is_ok(status)) return status;
    if (actual > capacity_) return invalid("point scene exceeds its prepared capacity");

    for (std::size_t i = 0; i < actual; ++i) target_ids_[i] = scene_rows_[i].target_id;
    target_count_ = actual;
    snapshot_epoch_ = epoch;
    snapshot_offset_ = 0;
    snapshot_valid_ = true;
    return success();
  }

  // Membership and order must match the block snapshot; a change means the
  // caller must split its timeline. `out` is written only after all target
  // IDs are checked.
  Status Points::scene_target(std::size_t index,
                              Epoch epoch,
                              double offset_s,
                              PointTarget& out) const noexcept {
    if (!scene_ || index >= target_count_) return invalid("point target query differs");

    // Snapshot the whole scene once per distinct source time and reuse it for
    // every target at that time.
    if (!snapshot_valid_ || snapshot_epoch_.gps_ns != epoch.gps_ns ||
        snapshot_offset_ != offset_s) {
      snapshot_valid_ = false;
      std::size_t actual = 0;
      const Status status = scene_->snapshot(epoch, offset_s, std::span(scene_rows_), actual);
      if (!is_ok(status)) return status;
      if (actual != target_count_)
        return unsupported("scene membership changed within a block; split the timeline");
      for (std::size_t i = 0; i < actual; ++i)
        if (scene_rows_[i].target_id != target_ids_[i])
          return unsupported("scene order changed within a block; split the timeline");
      snapshot_epoch_ = epoch;
      snapshot_offset_ = offset_s;
      snapshot_valid_ = true;
    }

    out = scene_rows_[index];
    return success();
  }

  Status Points::target_state(std::size_t index,
                              Epoch epoch,
                              double time_s,
                              std::array<double, 3>& position,
                              std::array<double, 3>& velocity) const noexcept {
    if (!std::isfinite(time_s)) return invalid("point state query is invalid");
    PointTarget point{};
    const Status status = scene_target(index, epoch, time_s, point);
    if (!is_ok(status)) return status;

    position = point.state.position_m;
    velocity = point.state.velocity_m_per_s;
    return success();
  }

  // One batched RCS call per tile; the collection keys slow fluctuation. The
  // looks use unit_look, as the device carriers do (rcs_geometry.cu).
  Status Points::sample_targets(Epoch epoch,
                                double time_s,
                                std::size_t begin,
                                std::int64_t transmission,
                                const std::array<double, 3>& transmit,
                                const std::array<double, 3>& receive,
                                double wavelength_m,
                                std::span<PointTarget> targets,
                                std::span<double> rcs_sqm) const noexcept {
    if (targets.size() != rcs_sqm.size() || targets.size() > queries_.size())
      return invalid("point tile differs");
    for (std::size_t i = 0; i < targets.size(); ++i) {
      const Status status = scene_target(begin + i, epoch, time_s, targets[i]);
      if (!is_ok(status)) return status;
      RcsQuery& query = queries_[i];
      query = {targets[i].target_id,
               collection_,
               transmission,
               targets[i].fluctuation_model,
               targets[i].state.effective_rcs_sqm};
      const double* position = targets[i].state.position_m.data();
      unit_look(position, transmit.data(), query.tx_look.data());
      unit_look(position, receive.data(), query.rx_look.data());
      query.wavelength_m = wavelength_m;
    }
    return rcs_->sample(std::span(queries_).first(targets.size()), rcs_sqm);
  }

  // A block without windows pairs the row with its own transmit position.
  void Points::rcs_geometry_row(const PulseBlock& pulse,
                                int row,
                                std::array<double, 3>& transmit,
                                std::array<double, 3>& receive,
                                double& wavelength_m) const noexcept {
    const auto* tx_positions =
        static_cast<const double*>(pulse.tx.TxPos.data) + 3 * static_cast<std::ptrdiff_t>(row);
    const std::int32_t window = receive_rows_.window[row];
    const double* rx_position = window >= 0
                                    ? static_cast<const double*>(pulse.windows.RcvPos.data) +
                                          3 * static_cast<std::ptrdiff_t>(window)
                                    : tx_positions;
    for (int j = 0; j < 3; ++j) {
      transmit[j] = tx_positions[j];
      receive[j] = rx_position[j];
    }
    wavelength_m = kSpeedOfLight / static_cast<const double*>(pulse.tx.carrier_hz.data)[row];
  }
}  // namespace curf::scene::detail
