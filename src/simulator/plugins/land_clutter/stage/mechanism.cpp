// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.land_clutter.clutter: binding, capacity, prepare and per-block evaluation.
 *
 * Host work per block is O(windows + TX rows x regions): the block checks in
 * check_block(). The carriers themselves are computed on the GPU
 * (clutter/field.cu) with no host readback or synchronization.
 */
#include "stage/mechanism.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <curf/contracts/validation.hpp>
#include <curf/core/constants.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <iterator>
#include <limits>
#include <new>

#include "stage/regions.hpp"

namespace curf::land_clutter {
  namespace {
    template <class T>
    const T* host_rows(const TensorView& view) noexcept {
      return static_cast<const T*>(view.data);
    }

    // Seconds from `origin` to `epoch`: the nanoseconds are subtracted exactly in int64
    // (both epochs are GPS nanoseconds of one run), then converted.
    double epoch_seconds(Epoch epoch, Epoch origin) noexcept {
      const std::int64_t nanoseconds = epoch.gps_ns - origin.gps_ns;
      return static_cast<double>(static_cast<long double>(nanoseconds) * 1e-9L);
    }

    Status create(void* /*state*/, const Params& params, IModel*& out) noexcept {
      return create_model<LandClutter>(out, params);
    }
  }  // namespace

  ModelInfo clutter_info() noexcept {
    return {kClutterTypeName, "IScatteringMechanism", 1, 1, 0, ReusePolicy::gpu_complete};
  }

  Status register_clutter(Registry& registry) noexcept {
    return registry.add_model({clutter_info(),
                               &clutter_schema(),
                               {nullptr, &create, delete_model},
                               {},
                               kClutterSlots,
                               static_cast<std::int32_t>(std::size(kClutterSlots))});
  }

  LandClutter::LandClutter(const Params& params) : spec_(parse_clutter(params)) {}

  Status LandClutter::bind(const ModelBindings& bindings) noexcept {
    if (bound_ || prepared_)
      return invalid("land clutter binding must happen once, before prepare");
    const Status status = guarded_setup([&] { return bind_checked(bindings); });
    bound_ = is_ok(status);
    return status;
  }

  // The earliest support origin, the latest support end and the largest finite bandwidth over
  // the bound waveform's IDs.
  Status LandClutter::waveform_extent(double& origin_s,
                                      double& support_end_s,
                                      double& bandwidth_hz) const noexcept {
    const std::int32_t ids = waveform_->count();
    if (ids < 1) return invalid("land clutter waveform exposes no waveform ID");
    origin_s = std::numeric_limits<double>::infinity();
    support_end_s = -origin_s;
    bandwidth_hz = 0;
    for (std::int32_t id = 0; id < ids; ++id) {
      WaveformForm form{};
      const Status status = waveform_->form(static_cast<std::uint32_t>(id), form);
      if (!is_ok(status)) return status;
      if (!std::isfinite(form.sample_origin_s) || !std::isfinite(form.support_end_s))
        return invalid("land clutter waveform support is not finite");
      origin_s = std::min(origin_s, form.sample_origin_s);
      support_end_s = std::max(support_end_s, form.support_end_s);
      if (std::isfinite(form.bandwidth_hz))
        bandwidth_hz = std::max(bandwidth_hz, form.bandwidth_hz);
    }
    return success();
  }

  // The receive span and the automatic patch spacing follow the waveform's support and
  // bandwidth at bind; a re-arm that replaced the waveform's parameters must keep them.
  Status LandClutter::check_waveform() const noexcept {
    double origin_s = 0, support_end_s = 0, bandwidth_hz = 0;
    const Status status = waveform_extent(origin_s, support_end_s, bandwidth_hz);
    if (!is_ok(status)) return status;
    if (origin_s != waveform_origin_s_ || support_end_s != waveform_end_s_ ||
        bandwidth_hz != waveform_bandwidth_hz_)
      return {StatusCode::not_supported,
              "land clutter is built for the waveform support and bandwidth it was prepared "
              "with; a waveform change needs a new run"};
    return success();
  }

  // Check every region against the bound carrier, bandwidth and timing; count patches.
  Status LandClutter::bind_checked(const ModelBindings& bindings) {
    timeline_ = dynamic_cast<const ITimeline*>(bindings.at(kTimelineSlot));
    waveform_ = dynamic_cast<const IWaveform*>(bindings.at(kWaveformSlot));
    if (!timeline_ || !waveform_) return invalid("land clutter needs timeline and waveform models");
    Status status = timeline_->describe(timing_);
    if (!is_ok(status)) return status;
    motion_reference_ = {spec_.has_motion_reference ? spec_.motion_reference_epoch_gps_ns
                                                    : timing_.collection_epoch.gps_ns};
    if (timing_.domain == Domain::fd_stepped)
      return unsupported("land clutter supports fast_time and dechirped timelines, not stepped FD");
    if (!(timing_.carrier_hz > 0) || !std::isfinite(timing_.carrier_hz) ||
        !(timing_.axis_step > 0) || timing_.sample_count < 1 || !(timing_.lookback_s >= 0))
      return invalid("land clutter timeline description is invalid");

    // Waveform support and bandwidth over every ID.
    status = waveform_extent(waveform_origin_s_, waveform_end_s_, waveform_bandwidth_hz_);
    if (!is_ok(status)) return status;
    const double origin_s = waveform_origin_s_, support_end_s = waveform_end_s_,
                 bandwidth_hz = waveform_bandwidth_hz_;
    // With PD history (fast time and a
    // look-back), synthesis requires every heard echo to end within the look-back, so the
    // upper edge is lookback + axis0 - e_max, less the margin.
    const double gate_end_s =
        timing_.axis0 + static_cast<double>(timing_.sample_count - 1) * timing_.axis_step;
    span_.look_back =
        static_cast<std::int32_t>(timing_.domain == Domain::fast_time && timing_.lookback_s > 0);
    span_.lower_s = timing_.axis0 - support_end_s;
    span_.upper_s = span_.look_back ? timing_.lookback_s + timing_.axis0 - support_end_s
                                    : timing_.lookback_s + gate_end_s - origin_s;
    span_.step_s = timing_.axis_step;
    span_.motion_s = timing_.lookback_s + gate_end_s + timing_.axis_step;
    span_.unbounded = spec_.unbounded_span ? 1 : 0;

    const double carrier_hz = timing_.carrier_hz;
    regions_.clear();
    counts_.clear();
    total_ = 0;
    for (std::size_t r = 0; r < spec_.regions.size(); ++r) {
      const RegionSpec& region = spec_.regions[r];
      RegionSetup setup{};
      setup.seed = region.seed;
      setup.distribution = region.distribution;
      if (region.auto_spacing) {
        if (!(bandwidth_hz > 0))
          return formatted(StatusCode::invalid_argument,
                           "$.params.regions[%zu].patch_spacing_m: auto spacing needs a waveform "
                           "bandwidth above 0; give patch_spacing_m",
                           r);
        setup.spacing_m = curf::kSpeedOfLight / (2.0 * bandwidth_hz);
        if (!(setup.spacing_m <= kMaxSpacingM))
          return formatted(StatusCode::invalid_argument,
                           "$.params.regions[%zu].patch_spacing_m: auto spacing %.6g m exceeds "
                           "1e5 m; give patch_spacing_m",
                           r,
                           setup.spacing_m);
      } else {
        setup.spacing_m = region.spacing_m;
      }
      status = build_reflectivity_table(region.terrain, carrier_hz, setup.table);
      if (!is_ok(status))
        return formatted(
            status.code,
            "$.params.regions[%zu].terrain: %s (carrier %.9g Hz)%s",
            r,
            status.message,
            carrier_hz,
            status.code == StatusCode::not_supported ? "; give gamma_db or sigma0_table" : "");
      status = billingsley_internal_motion(region.wind_mps, carrier_hz, setup.motion);
      if (!is_ok(status))
        return formatted(status.code,
                         "$.params.regions[%zu].wind_mps: %s (carrier %.9g Hz)",
                         r,
                         status.message,
                         carrier_hz);

      // Count, stopping well past the remaining allowance so the message can name the count.
      const std::int64_t remaining = spec_.max_patches - total_;
      const std::int64_t cap = std::max<std::int64_t>(4 * spec_.max_patches, std::int64_t{1} << 26);
      std::int64_t count = 0;
      try {
        count = enumerate_patches(region, setup.spacing_m, cap, nullptr);
      } catch (const Status& lattice) {
        // The message lives in the same thread-local buffer formatted() writes; copy it.
        char text[512];
        std::snprintf(text, sizeof(text), "%s", lattice.message ? lattice.message : "");
        return formatted(lattice.code, "$.params.regions[%zu]: %s", r, text);
      }
      if (count == 0)
        return formatted(StatusCode::invalid_argument,
                         "$.params.regions[%zu]: the region has no patch center inside it at "
                         "spacing %.9g m",
                         r,
                         setup.spacing_m);
      if (count > remaining) {
        if (count > cap)
          return formatted(StatusCode::invalid_argument,
                           "$.params.regions[%zu]: patch count above %lld exceeds max_patches "
                           "%lld; raise max_patches or coarsen patch_spacing_m",
                           r,
                           static_cast<long long>(cap),
                           static_cast<long long>(spec_.max_patches));
        const std::int64_t total = total_ + count;
        return formatted(StatusCode::invalid_argument,
                         "$.params.regions[%zu]: patch count %lld brings the total to %lld, above "
                         "max_patches %lld; raise max_patches or coarsen patch_spacing_m",
                         r,
                         static_cast<long long>(count),
                         static_cast<long long>(total),
                         static_cast<long long>(spec_.max_patches));
      }
      total_ += count;
      counts_.push_back(count);
      regions_.push_back(setup);
    }
    return success();
  }

  Status LandClutter::capacity(MechanismCapacity& out) const noexcept {
    if (!bound_) return invalid("land clutter is not bound");
    out = {total_, 1};
    return success();
  }

  std::size_t LandClutter::storage_bytes() const noexcept {
    return ClutterField::storage_bytes(regions_.size(), static_cast<std::size_t>(total_));
  }

  Status LandClutter::check_run(const RunContext& run) const noexcept {
    if (!bound_ || prepared_) return invalid("land clutter prepare differs");
    if (!run.scene || std::fegetround() != FE_TONEAREST)
      return invalid("land clutter needs a scene and round-to-nearest");
    const Status status = validate(*run.scene);
    if (!is_ok(status)) return status;
    for (const double coordinate : run.scene->frame.reference_anchor)
      if (!std::isfinite(coordinate)) return invalid("land clutter scene anchor is nonfinite");
    return success();
  }

  // The field's storage comes from the executor's setup pool (prepare_tensor), like the
  // waveform's tables: the executor counts it as this model's resident device bytes, against
  // device_budget_bytes and in the memory plan, with or without automatic planning.
  Status LandClutter::prepare(const RunContext& run) noexcept {
    Status status = check_run(run);
    if (!is_ok(status)) return status;
    const std::size_t bytes = storage_bytes();
    const std::array<std::int64_t, 1> shape{static_cast<std::int64_t>(bytes)};
    Tensor storage;
    status = prepare_tensor(run, DType::u8, Device::cuda, shape, storage);
    Stream stream;
    if (is_ok(status)) status = prepare_stream(run, stream);
    if (is_ok(status)) status = prepare_into(run, storage.data(), bytes, stream.handle());
    if (is_ok(status)) storage_ = std::move(storage);
    return status;
  }

  // Build the patch list and the device field; adopt the scene identity and anchor.
  Status LandClutter::prepare_into(const RunContext& run,
                                   void* storage,
                                   std::size_t storage_size,
                                   cudaStream_t stream) noexcept {
    Status status = check_run(run);
    if (!is_ok(status)) return status;
    status = cuda_status(cudaSetDevice(run.device));
    if (!is_ok(status)) return status;

    status = guarded_setup([&] {
      patches_.clear();
      bounds_.clear();
      patches_.reserve(static_cast<std::size_t>(total_));
      std::vector<LatticeIndex> indices;
      for (std::size_t r = 0; r < spec_.regions.size(); ++r) {
        indices.clear();
        enumerate_patches(spec_.regions[r], regions_[r].spacing_m, -1, &indices);
        if (static_cast<std::int64_t>(indices.size()) != counts_[r])
          return invalid("land clutter patch count changed between bind and prepare");
        for (const LatticeIndex& index : indices)
          patches_.push_back({index.i, index.j, static_cast<std::int32_t>(r)});
        bounds_.push_back(patch_bounds(spec_.regions[r], regions_[r].spacing_m, indices));
      }
      return success();
    });
    if (!is_ok(status)) return status;

    status = field_.build(regions_, patches_, spec_.motion_phasors, storage, storage_size, stream);
    if (!is_ok(status)) return status;

    scenario_id_ = run.scene->scenario_id;
    scene_version_ = run.scene->version;
    prepared_ = true;
    return success();
  }

  Status LandClutter::prepare_collection(const SceneSnapshot& scene,
                                         const CollectionLookahead& /*lookahead*/,
                                         const ExecCtx& /*ctx*/) noexcept {
    if (!prepared_ || scene.scenario_id != scenario_id_ || scene.version != scene_version_)
      return invalid("land clutter collection scene differs");
    return success();
  }

  Status LandClutter::launch(const SourceRows& rows,
                             const CarrierOutputs& out,
                             cudaStream_t stream) const noexcept {
    if (!prepared_) return invalid("land clutter is not prepared");
    return field_.launch_rows(rows, out, span_, stream);
  }

  // Host checks of a block: O(W x T) for the nominal pairing (W, T
  // at most a few hundred), O(T) for the TX box and O(hull) per region.
  Status LandClutter::check_block(const PulseBlock& pulse) const noexcept {
    const std::int32_t windows = pulse.header.window_count, rows = pulse.header.tx_count;
    const auto* nominal = host_rows<std::int64_t>(pulse.windows.NominalTx);
    const auto* receive_times = host_rows<double>(pulse.windows.RcvTime);
    const auto* ids = host_rows<std::int64_t>(pulse.tx.transmission_id);
    const auto* tx_times = host_rows<double>(pulse.tx.TxTime);
    const auto* positions = host_rows<double>(pulse.tx.TxPos);
    for (std::int32_t w = 0; w < windows; ++w) {
      if (nominal[w] < 0) continue;
      std::int32_t row = 0;
      while (row < rows && ids[row] != nominal[w]) ++row;
      if (row == rows) return invalid("land clutter window's nominal transmission is absent");
      if (tx_times[row] != receive_times[w])
        return unsupported(
            "land clutter needs each receive window to start at its nominal transmission");
    }
    // One box around every TX row (O(T)), then each region against the box (O(hull)).
    double x0 = std::numeric_limits<double>::infinity(), x1 = -x0, y0 = x0, y1 = -x0;
    double low_height = x0, high_height = -x0;
    for (std::int32_t row = 0; row < rows; ++row) {
      const std::ptrdiff_t base = 3 * static_cast<std::ptrdiff_t>(row);
      const double x = positions[base], y = positions[base + 1], h = positions[base + 2];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(h))
        return invalid("land clutter transmit position is nonfinite");
      x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
      low_height = std::min(low_height, h), high_height = std::max(high_height, h);
    }
    if (rows == 0) return success();
    // Smallest |height| over the rows' height interval.
    const double least_height = low_height > 0 ? low_height : high_height < 0 ? -high_height : 0;
    for (std::size_t r = 0; r < spec_.regions.size(); ++r) {
      double nearest = 0, farthest = 0;
      box_distance_bounds(bounds_[r], x0, x1, y0, y1, nearest, farthest);
      const double spacing = regions_[r].spacing_m;
      if (std::hypot(least_height, nearest) < 0.5 * spacing)
        return formatted(StatusCode::invalid_argument,
                         "land clutter: a transmitter of block %lld comes within half a patch "
                         "spacing (%.6g m) of a patch center of region %zu, so a patch could "
                         "sit at the antenna and its echo would have no finite range (for "
                         "example a tower radar over its own region with a coarse spacing); "
                         "keep the radar's footprint out of the region or use a finer "
                         "patch_spacing_m",
                         static_cast<long long>(pulse.header.block_index),
                         0.5 * spacing,
                         r);
      if (spec_.regions[r].terrain.kind != ReflectivitySpec::Kind::table) continue;
      // psi = atan2(h, d) rises with h and, for h > 0, falls with d.
      const double low =
          std::clamp(std::atan2(low_height, low_height > 0 ? farthest : nearest), 0.0, kHalfPi);
      const double high =
          std::clamp(std::atan2(high_height, high_height > 0 ? nearest : farthest), 0.0, kHalfPi);
      const Status status = check_grazing_span(regions_[r].table, low, high);
      if (!is_ok(status))
        return formatted(status.code,
                         "land clutter region %zu: the block's grazing span [%.6g, %.6g] deg "
                         "over the region's patch centers leaves its sigma0_table",
                         r,
                         low * (180.0 / kPi),
                         high * (180.0 / kPi));
    }
    return success();
  }

  // Check the block, reserve one per_tx scalar sub-batch, launch the carrier kernel and
  // submit, all on ctx.stream. On a failure after reserve the token is canceled.
  Status LandClutter::evaluate(const PulseBlock& pulse,
                               const SceneSnapshot& scene,
                               ICarrierSink& sink,
                               const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("land clutter is not prepared");
    Status status = validate(pulse);
    if (!is_ok(status)) return status;
    if (scene.scenario_id != scenario_id_ || scene.version != scene_version_ ||
        pulse.header.scenario_id != scenario_id_ || pulse.header.scene_version != scene_version_)
      return invalid("land clutter block scene differs from the run scene");
    if (pulse.header.presence & kHasSarGroup)
      return unsupported("land clutter does not support stepped-FD SAR blocks");
    const std::int32_t rows = pulse.header.tx_count;
    if (rows < 0 || pulse.header.window_count < 0)
      return invalid("land clutter block counts are negative");
    if (rows > 0 &&
        (!pulse.device.anchor.data || !pulse.device.tx_pos.data || !pulse.device.tx_time.data ||
         !pulse.device.tx_vel.data || !pulse.device.carrier_hz.data))
      return invalid("land clutter needs the block's device transmit rows");
    status = check_block(pulse);
    if (!is_ok(status)) return status;

    if (ctx.limits) {
      const std::int64_t total = total_ * rows;
      status = check_work_limits(
          *ctx.limits,
          total,
          total,
          total * static_cast<std::int64_t>(sizeof(double) * 3 + sizeof(float) * 3 + sizeof(c64)));
      if (!is_ok(status)) return status;
    }

    CarrierBatchHeader header{};
    header.contract = kCarrierBatchId;
    header.block_index = static_cast<std::uint64_t>(pulse.header.block_index);
    header.mechanism_id = kClutterMechanismId;
    header.presence = kHasVelocity | kHasLabels;
    header.layout = CarrierLayout::per_tx;
    header.freq_dep = FreqDep::none;
    header.end_of_block = 1;
    header.amp_form = AmpForm::scalar_identity;
    header.n_tx = rows;
    header.n_ch = 1;
    header.n_carriers = static_cast<std::int32_t>(total_);
    header.n_pol = 1;
    header.n_terms = 1;
    CarrierReservation reservation{};
    status = sink.reserve(header, {}, &reservation, ctx);
    if (!is_ok(status)) return status;

    const SourceRows source{static_cast<const double*>(pulse.device.anchor.data),
                            static_cast<const double*>(pulse.device.tx_pos.data),
                            static_cast<const double*>(pulse.device.tx_time.data),
                            static_cast<const float*>(pulse.device.tx_vel.data),
                            static_cast<const double*>(pulse.device.carrier_hz.data),
                            rows,
                            epoch_seconds(pulse.header.epoch, motion_reference_),
                            {scene.frame.reference_anchor[0],
                             scene.frame.reference_anchor[1],
                             scene.frame.reference_anchor[2]}};
    const CarrierArrays& arrays = reservation.arrays;
    const CarrierOutputs out{static_cast<double*>(arrays.entry_pos.data),
                             static_cast<float*>(arrays.velocity.data),
                             static_cast<c64*>(arrays.amplitude.data),
                             static_cast<std::int64_t*>(arrays.instance_id.data),
                             static_cast<std::uint16_t*>(arrays.class_id.data),
                             static_cast<std::uint8_t*>(arrays.bounce_order.data),
                             static_cast<double*>(arrays.anchor.data)};
    status = field_.launch_rows(source, out, span_, ctx.stream);
    if (!is_ok(status)) {
      const Status cancel = sink.cancel(reservation.token, ctx);
      return is_ok(cancel) ? status : cancel;
    }
    return sink.submit(header, reservation.token, ctx);
  }

}  // namespace curf::land_clutter
