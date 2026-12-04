// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Turns point-target state into carriers at each source TX time.
 *
 * Targets are evaluated at each source transmission's time, not per receive
 * window. Each carrier holds an anchor-relative f64 position, f32 velocity and
 * a c64 scalar field coefficient that includes sqrt(RCS); the scatter
 * stage's per-carrier step applies the antennas and propagation, and
 * synthesis comes later. The bound scene evaluates the states and the bound
 * RCS model draws the realized RCS on the device at every source time; one
 * kernel checks them and writes the carriers, and its faults are reported
 * from a mapped word at a later block or when the run drains. FD SAR row
 * validation and optional truth still query the scene and RCS model on the
 * host. Truth gives each nominal window's geometry and single-target power.
 */
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <curf/simulation/sar/fd_sar_support.hpp>
#include <curf/simulation/scene/forward_scatter.hpp>

#include "common/models.hpp"
#include "radio/device_math.cuh"
#include "synthesis/rcs_geometry.hpp"
#include "synthesis/receiver_sphere.hpp"
#include "synthesis/scattering_kernels.cuh"

namespace curf::scene::detail {

  // The host reference's checks, from the fault word an earlier block's device
  // work set; reading it never waits.
  Status Points::device_fault() const noexcept {
    static_assert(sizeof(PointFaultRecord) <= sizeof(unsigned) * kFaultRecordWords);
    const unsigned fault = fault_host_ ? __atomic_load_n(fault_host_, __ATOMIC_RELAXED) : 0u;
    // Name the first faulting target and its TX time once, when the record is
    // whole; the Status keeps the host reference's static text.
    const auto* record = reinterpret_cast<const PointFaultRecord*>(fault_host_);
    if (fault && !fault_logged_ && __atomic_load_n(&record->recorded, __ATOMIC_ACQUIRE)) {
      fault_logged_ = true;
      const unsigned own = record->own_bits;
      const char* what = (own & kNonfinite)         ? "its position or velocity is nonfinite"
                         : (own & kUnrepresentable) ? "its position or velocity relative to the "
                                                      "radar does not fit f32"
                         : (own & kLeg)             ? "it is at the transmit or a receive position "
                                                      "(a zero-length leg); move it or end its trajectory "
                                                      "before it reaches the radar"
                                                    : "its sampled RCS is nonfinite";
      log_point_fault(record->target_id,
                      record->time_s,
                      first_epoch_gps_ns_ + std::llround(record->time_s * 1e9),
                      what);
    }
    if (fault & kNonfinite) return invalid("point physical geometry is nonfinite");
    if (fault & kUnrepresentable)
      return invalid("point carrier position or velocity is not representable");
    if (fault & kLeg) return invalid("point physical legs must be positive finite");
    if (fault & kRcs) return unsupported("point sampled RCS is nonfinite");
    return success();
  }

  Status Points::drained_status() const noexcept { return device_fault(); }

  // Upload the coefficients, TX positions, paired receive positions and
  // wavelengths, then per chunk of TX rows queue the scene's states, the RCS
  // query looks, the RCS draws and the carrier kernel on ctx.stream.
  Status Points::device_carriers(const PulseBlock& pulse,
                                 const SceneSnapshot& scene,
                                 const ReceiverSphere& sphere,
                                 const CarrierArrays& arrays,
                                 const ExecCtx& ctx) const noexcept {
    const std::size_t count = target_count_, tx_rows = std::size_t(pulse.header.tx_count);
    auto* storage = static_cast<std::byte*>(storage_.data());
    if (!storage || !layout_.rows || count > capacity_)
      return invalid("point device storage is not prepared");
    try {
      if (upload_.size() < layout_.states) upload_.resize(layout_.states);
    } catch (...) {
      return failure(StatusCode::out_of_memory, "point upload staging allocation failed");
    }
    auto* coefficient = reinterpret_cast<double*>(upload_.data());
    for (std::size_t i = 0; i < count; ++i) {
      coefficient[2 * i] = scene_rows_[i].state.coefficient[0];
      coefficient[2 * i + 1] = scene_rows_[i].state.coefficient[1];
      queries_[i] = {scene_rows_[i].target_id,
                     collection_,
                     0,
                     scene_rows_[i].fluctuation_model,
                     scene_rows_[i].state.effective_rcs_sqm};
    }
    auto* transmit =
        reinterpret_cast<std::array<double, 3>*>(upload_.data() + layout_.tx_positions);
    auto* receive = reinterpret_cast<std::array<double, 3>*>(upload_.data() + layout_.rx_positions);
    auto* wavelengths = reinterpret_cast<double*>(upload_.data() + layout_.wavelengths);
    for (std::size_t row = 0; row < tx_rows; ++row)
      rcs_geometry_row(pulse, static_cast<int>(row), transmit[row], receive[row], wavelengths[row]);
    // The fault record's target IDs and TX times, from the first block's epoch.
    if (!first_epoch_known_) {
      first_epoch_gps_ns_ = pulse.header.epoch.gps_ns;
      first_epoch_known_ = true;
    }
    auto* ids = reinterpret_cast<std::uint64_t*>(upload_.data() + layout_.target_ids);
    for (std::size_t i = 0; i < count; ++i) ids[i] = scene_rows_[i].target_id;
    auto* times = reinterpret_cast<double*>(upload_.data() + layout_.tx_times);
    const double block_offset_s =
        1e-9 * static_cast<double>(pulse.header.epoch.gps_ns - first_epoch_gps_ns_);
    const double* tx_times = static_cast<const double*>(pulse.tx.TxTime.data);
    for (std::size_t row = 0; row < tx_rows; ++row) times[row] = block_offset_s + tx_times[row];
    Status status = cuda_status(cudaMemcpyAsync(storage,
                                                upload_.data(),
                                                layout_.states,
                                                cudaMemcpyHostToDevice,
                                                ctx.stream));
    if (!is_ok(status)) return status;

    const auto* transmissions = static_cast<const std::int64_t*>(pulse.tx.transmission_id.data);
    const std::int64_t tx_per_ramp = transmitters_per_ramp(pulse);
    // Same instantaneous target fluctuation for all TXs. Geometry remains per emission.
    std::array<std::int64_t, kMaximumHistory> ramp_ids{};
    if (tx_per_ramp > 1) {
      for (std::size_t row = 0; row < tx_rows; ++row)
        ramp_ids[row] = transmissions[row] / tx_per_ramp;
      transmissions = ramp_ids.data();
    }
    const std::size_t rows_per_chunk = layout_.rows;
    ExecCtx model = ctx;
    model.workspace = {storage + layout_.models,
                       DType::u8,
                       Device::cuda,
                       1,
                       0,
                       0,
                       {static_cast<std::int64_t>(layout_.bytes - layout_.models)}};
    for (std::size_t first = 0; first < tx_rows; first += rows_per_chunk) {
      const std::size_t rows = std::min(rows_per_chunk, tx_rows - first);
      TensorView state{storage + layout_.states,
                       DType::f64,
                       Device::cuda,
                       3,
                       0,
                       0,
                       {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(count), 6}};
      TensorView rcs{storage + layout_.rcs,
                     DType::f64,
                     Device::cuda,
                     2,
                     0,
                     0,
                     {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(count)}};
      status = scene_->evaluate(pulse.header.epoch,
                                std::span(tx_times + first, rows),
                                count,
                                state,
                                model);
      if (!is_ok(status)) return status;
      const auto looks = [&](std::size_t offset) {
        return TensorView{storage + offset,
                          DType::f64,
                          Device::cuda,
                          3,
                          0,
                          0,
                          {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(count), 3}};
      };
      const RcsGeometry geometry{looks(layout_.tx_look),
                                 looks(layout_.rx_look),
                                 {storage + layout_.wavelengths + first * sizeof(double),
                                  DType::f64,
                                  Device::cuda,
                                  1,
                                  0,
                                  0,
                                  {static_cast<std::int64_t>(rows)}}};
      status = launch_rcs_geometry(
          reinterpret_cast<const double*>(storage + layout_.states),
          reinterpret_cast<const double*>(storage + layout_.tx_positions) + 3 * first,
          reinterpret_cast<const double*>(storage + layout_.rx_positions) + 3 * first,
          rows,
          count,
          reinterpret_cast<double*>(storage + layout_.tx_look),
          reinterpret_cast<double*>(storage + layout_.rx_look),
          ctx.stream);
      if (!is_ok(status)) return status;
      status = rcs_->sample_device(std::span<const RcsQuery>(queries_).first(count),
                                   std::span(transmissions + first, rows),
                                   geometry,
                                   rcs,
                                   model);
      if (!is_ok(status)) return status;
      CarrierChunk chunk{};
      chunk.state = reinterpret_cast<const double*>(storage + layout_.states);
      chunk.rcs_sqm = reinterpret_cast<const double*>(storage + layout_.rcs);
      chunk.coefficient = reinterpret_cast<const double*>(storage);
      chunk.tx_position = reinterpret_cast<const double*>(storage + layout_.tx_positions);
      chunk.tx_time_s = reinterpret_cast<const double*>(storage + layout_.tx_times);
      chunk.target_id = reinterpret_cast<const unsigned long long*>(storage + layout_.target_ids);
      chunk.first_row = first;
      chunk.rows = rows;
      chunk.count = count;
      for (int j = 0; j < 3; ++j) {
        chunk.anchor[j] = scene.frame.reference_anchor[j];
        chunk.sphere_center[j] = sphere.center[j];
      }
      chunk.sphere_radius = sphere.radius;
      chunk.sphere_extent = sphere.extent;
      chunk.windows = pulse.header.window_count;
      chunk.channels = pulse.device.rx_phase_center.rank ? pulse.channels.shape[0] : 1;
      chunk.fault = reinterpret_cast<PointFaultRecord*>(fault_device_);
      constexpr int threads = 256;
      const std::size_t total = rows * count;
      point_carriers_kernel<<<(total + threads - 1) / threads, threads, 0, ctx.stream>>>(
          pulse.device,
          arrays,
          chunk);
      status = launch_status();
      if (!is_ok(status)) return status;
    }
    return success();
  }

  // Load the truth kernel with a warm-up launch that does no work; nothing
  // is launched when truth is disabled. The caller completes the stream.
  Status warm_scattering_kernels(cudaStream_t stream, bool truth_enabled) noexcept {
    if (truth_enabled) {
      truth_kernel<<<1, 1, 0, stream>>>(SynthesisPulse{},
                                        CarrierBatch{},
                                        TruthRecord{},
                                        DevicePoints{},
                                        0,
                                        0,
                                        DVec{},
                                        DVec{},
                                        DVec{},
                                        DVec{},
                                        0,
                                        0,
                                        1);
      return launch_status();
    }
    return success();
  }

  // Snapshot the scene at the block epoch; check the scene identity, the
  // source rows, every propagation leg and the work limits; then reserve,
  // fill and submit the sub-batch on ctx.stream. Targets are evaluated on the
  // host at each TX time and copied in runs of whole TX rows. On a
  // failure the reservation is cancelled with a tail event; work already
  // queued is neither undone nor waited for.
  Status Points::evaluate(const PulseBlock& pulse,
                          const SceneSnapshot& scene,
                          ICarrierSink& sink,
                          const ExecCtx& ctx) const noexcept {
    if (!prepared_ || scene.scenario_id != scenario_ || scene.version != version_ ||
        pulse.header.scenario_id != scenario_ || pulse.header.scene_version != version_)
      return invalid("point mechanism scene differs");
    Status status = validate(pulse);
    if (!is_ok(status)) return status;
    status = gpu_context(ctx);
    if (!is_ok(status)) return status;
    if (pulse.header.window_count > static_cast<std::int32_t>(kMaximumWindows) ||
        pulse.header.tx_count > static_cast<std::int32_t>(kMaximumHistory) ||
        ((pulse.header.presence & kHasSarGroup) &&
         pulse.header.tx_count != pulse.header.window_count))
      return unsupported("point mechanism transmission/window capacity differs");
    status = refresh_scene(pulse.header.epoch);
    if (!is_ok(status)) return status;
    const std::size_t target_count = target_count_;
    // The receive pose paired with each TX row, for the RCS geometry of the
    // carriers and of this block's truth.
    status = receive_rows(pulse, receive_rows_);
    if (!is_ok(status)) return status;

    // Check every target and propagation leg on the host f64 rows before any
    // reservation or kernel.
    const double* tx_times = static_cast<const double*>(pulse.tx.TxTime.data);
    const double* tx_positions = static_cast<const double*>(pulse.tx.TxPos.data);
    if ((pulse.header.presence & kHasSarGroup) != 0) {
      for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
        fd_sar::Row geometry{};
        const std::pair<const TensorView*, fd_sar::Vector*> vectors[]{
            {&pulse.tx.TxPos, &geometry.tx},
            {&pulse.windows.RcvPos, &geometry.rx},
            {&pulse.sar.SRPPos, &geometry.srp},
            {&pulse.tx.TxVel, &geometry.tx_velocity},
            {&pulse.windows.RcvVel, &geometry.rx_velocity}};
        for (const auto& [source, destination] : vectors)
          std::copy_n(static_cast<const double*>(source->data) + 3 * tx_row,
                      3,
                      destination->begin());
        const auto scalar = [tx_row](const TensorView& value) noexcept {
          return static_cast<const double*>(value.data)[tx_row];
        };
        const double lower = scalar(pulse.sar.TOA1), upper = scalar(pulse.sar.TOA2);
        status = fd_sar::validate_row(geometry,
                                      scalar(pulse.sar.aFDOP),
                                      lower,
                                      upper,
                                      scalar(pulse.sar.aFRR1),
                                      scalar(pulse.sar.aFRR2),
                                      scalar(pulse.sar.TDTropoSRP));
        if (!is_ok(status)) return status;
        if (target_count == 0) {
          status = fd_sar::validate_empty(lower, upper);
          if (!is_ok(status)) return status;
        }
        for (std::size_t i = 0; i < target_count; ++i) {
          std::array<double, 3> position{}, velocity{};
          status = target_state(i, pulse.header.epoch, tx_times[tx_row], position, velocity);
          if (!is_ok(status)) return status;
          const fd_sar::Point point = fd_sar::singletons(position);
          status = fd_sar::validate_point(geometry, point, lower, upper, true);
          if (!is_ok(status)) return status;
        }
      }
    }
    // The TX positions and every window's receive elements are checked here;
    // the targets' states are checked on the device (point_carriers_kernel).
    for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row)
      for (int j = 0; j < 3; ++j)
        if (!std::isfinite(tx_positions[3 * tx_row + j]))
          return invalid("point physical geometry is nonfinite");
    const int channels = pulse.device.rx_phase_center.rank ? pulse.channels.shape[0] : 1;
    const std::size_t receivers = target_count && pulse.header.tx_count > 0
                                      ? static_cast<std::size_t>(pulse.header.window_count) *
                                            static_cast<std::size_t>(channels)
                                      : 0;
    ReceiverSphere sphere{};
    for (std::size_t r = 0; r < receivers; ++r) {
      const std::array<double, 3> receiver =
          receive_position(pulse,
                           static_cast<int>(r / static_cast<std::size_t>(channels)),
                           static_cast<int>(r % static_cast<std::size_t>(channels)));
      for (int j = 0; j < 3; ++j)
        if (!std::isfinite(receiver[j])) return invalid("point physical geometry is nonfinite");
      sphere.add(receiver, r == 0);
    }
    // A fault an earlier block's device check found.
    status = device_fault();
    if (!is_ok(status)) return status;

    if (ctx.limits) {
      const std::int64_t total = static_cast<std::int64_t>(target_count) * pulse.header.tx_count;
      status =
          check_work_limits(*ctx.limits,
                            total,
                            total,
                            total * static_cast<std::int64_t>(sizeof(double) * 3 + sizeof(c64)));
      if (!is_ok(status)) return status;
    }

    CarrierBatchHeader header{};
    header.contract = kCarrierBatchId;
    header.block_index = static_cast<std::uint64_t>(pulse.header.block_index);
    header.mechanism_id = 1;
    header.presence = kHasVelocity | kHasLabels;
    header.layout = CarrierLayout::per_tx;
    header.freq_dep = FreqDep::none;
    header.end_of_block = 1;
    header.amp_form = AmpForm::scalar_identity;
    header.n_tx = pulse.header.tx_count;
    header.n_ch = 1;
    header.n_carriers = static_cast<std::int32_t>(target_count);
    header.n_pol = 1;
    header.n_terms = 1;
    CarrierReservation reservation{};
    status = sink.reserve(header, {}, &reservation, ctx);
    if (!is_ok(status)) return status;

    // The anchor and labels are copied; the carriers are formed on the device
    // in chunks of TX rows: the scene evaluates the states, the RCS model draws
    // the realized RCS and point_carriers_kernel checks every state and leg and
    // writes the carriers. Host uploads are pageable, so each copy has read its
    // source when cudaMemcpyAsync returns; the chunks reuse the device storage
    // in stream order. An empty scene still writes the anchor.
    const CarrierArrays& arrays = reservation.arrays;
    if (pulse.header.tx_count > 0) {
      status = cuda_status(cudaMemcpyAsync(arrays.anchor.data,
                                           pulse.device.anchor.data,
                                           3 * sizeof(double),
                                           cudaMemcpyDeviceToDevice,
                                           ctx.stream));
      if (is_ok(status) && target_count) {
        status = cuda_status(cudaMemcpyAsync(arrays.instance_id.data,
                                             target_ids_.data(),
                                             target_count * sizeof(std::int64_t),
                                             cudaMemcpyHostToDevice,
                                             ctx.stream));
        if (is_ok(status))
          status = cuda_status(cudaMemsetAsync(arrays.class_id.data,
                                               0,
                                               target_count * sizeof(std::uint16_t),
                                               ctx.stream));
        if (is_ok(status))
          status = cuda_status(cudaMemsetAsync(arrays.bounce_order.data,
                                               1,
                                               target_count * sizeof(std::uint8_t),
                                               ctx.stream));
      }
    }
    if (is_ok(status) && target_count && pulse.header.tx_count > 0)
      status = device_carriers(pulse, scene, sphere, arrays, ctx);
    if (!is_ok(status)) {
      const Status cancel = sink.cancel(reservation.token, ctx);
      return is_ok(cancel) ? status : cancel;
    }
    return sink.submit(header, reservation.token, ctx);
  }

  // Queue truth for each window's nominal source: target state at the source
  // time and the receiver's reference pose (history echoes add no rows). The
  // batch is the projected output of the per-carrier step. Every field is a
  // caller-owned device view.
  Status Points::truth(const PulseBlock& pulse,
                       const CarrierBatch& batch,
                       double tx_loss,
                       TruthRecord& truth,
                       const ExecCtx& ctx) const noexcept {
    constexpr std::uint32_t link = kAppliedTxGain | kAppliedRxGain | kAppliedAtmosphere;
    if (batch.header.amp_form != AmpForm::projected || (batch.header.applied & link) != link)
      return invalid("point truth needs projected carriers with antennas and propagation applied");
    if (!prepared_ || batch.header.n_carriers != static_cast<std::int32_t>(target_count_) ||
        batch.header.layout != CarrierLayout::per_tx || batch.header.n_tx != pulse.header.tx_count)
      return invalid("point truth count/layout differs");

    const double* tx_velocity = static_cast<const double*>(pulse.tx.TxVel.data);
    const double* rx_velocity = static_cast<const double*>(pulse.windows.RcvVel.data);
    const double* tx_position = static_cast<const double*>(pulse.tx.TxPos.data);
    const double* rx_position = static_cast<const double*>(pulse.windows.RcvPos.data);
    const double* tx_times = static_cast<const double*>(pulse.tx.TxTime.data);
    const double* frequencies = static_cast<const double*>(pulse.tx.carrier_hz.data);
    const float* powers = static_cast<const float*>(pulse.tx.peak_power_w.data);
    const std::int64_t* transmissions =
        static_cast<const std::int64_t*>(pulse.tx.transmission_id.data);
    std::array<PointTarget, kPointTileSize> targets{};
    std::array<double, kPointTileSize> rcs_sqm{};
    const std::int64_t tx_per_ramp = transmitters_per_ramp(pulse);
    // receive_rows_ holds this block's pairing: evaluate filled it.
    for (int window = 0; window < pulse.header.window_count; ++window)
      if (target_count_) {
        const int source = nominal_row(pulse, window);
        if (source < 0) return invalid("point truth nominal source is absent");
        // The RCS geometry of the source row, as the carriers had it.
        std::array<double, 3> transmit{}, receive{};
        double wavelength_m = 0;
        rcs_geometry_row(pulse, source, transmit, receive, wavelength_m);
        for (std::size_t begin = 0; begin < target_count_; begin += kPointTileSize) {
          const std::size_t active = std::min(kPointTileSize, target_count_ - begin);
          Status status = sample_targets(pulse.header.epoch,
                                         tx_times[source],
                                         begin,
                                         transmissions[source] / tx_per_ramp,
                                         transmit,
                                         receive,
                                         wavelength_m,
                                         std::span(targets).first(active),
                                         std::span(rcs_sqm).first(active));
          if (!is_ok(status)) return status;
          DevicePoints rows{};
          device_points(std::span(targets).first(active),
                        std::span(rcs_sqm).first(active),
                        begin,
                        rows);
          truth_kernel<<<1, kPointTileSize, 0, ctx.stream>>>(
              synthesis_pulse(pulse),
              batch,
              truth,
              rows,
              source,
              window,
              {tx_position[3 * source], tx_position[3 * source + 1], tx_position[3 * source + 2]},
              {rx_position[3 * window], rx_position[3 * window + 1], rx_position[3 * window + 2]},
              {tx_velocity[3 * source], tx_velocity[3 * source + 1], tx_velocity[3 * source + 2]},
              {rx_velocity[3 * window], rx_velocity[3 * window + 1], rx_velocity[3 * window + 2]},
              frequencies[source],
              powers[source],
              tx_loss);
          status = launch_status();
          if (!is_ok(status)) return status;
        }
      }
    return launch_status();
  }
}  // namespace curf::scene::detail
