// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Scatter stage: publishes the bound mechanisms' carriers and optional truth.
 *
 * The repeated `mechanism` slot binds an ordered list of IScatteringMechanism
 * models, so different scatterers (for example point targets, land clutter, a
 * ship and the sea) share one block of carriers. Per block, each one in
 * binding order evaluates into its own range of the one prepared sink's
 * sub-batches, each slot sized for its mechanism's carriers and source forms.
 * The per-carrier step (CarrierLink) applies the bound IAntennaPattern and
 * IPropagation models to each submitted sub-batch with its own source form
 * (scalar or diagonal), and the stage gathers the projected sub-batches, in
 * sink order, into the runtime-owned carrier output, one row per source TX and
 * carrier. Synthesis and receiver effects happen in later stages. Truth comes only from the
 * mechanisms whose ModelInfo declares kMechanismProvidesTruth, with signal
 * power after the timeline's TX loss; its CUDA scratch and pinned host
 * outputs are sized for those mechanisms' carriers alone, and none is
 * allocated with truth disabled or no such mechanism. The timeline is read
 * only through ITimeline.
 */
#include <algorithm>
#include <cmath>
#include <curf/simulation/timeline_span.hpp>
#include <curf/simulator/runtime/run_outcome.hpp>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#include "common/models.hpp"
#include "common/stage_planning.hpp"
#include "synthesis/carrier_link.hpp"
#include "synthesis/carrier_sink.hpp"

namespace curf::scene::detail {
  namespace {
    constexpr PortInfo kInputs[] = {{"pulse", kPulseBlockId, false, {}}};
    constexpr PortInfo kOutputs[] = {{"carrier", kCarrierBatchId, false, {}},
                                     {"truth", kTruthRecordId, false, {}}};
    constexpr PortInfo kOutputsWithoutTruth[] = {{"carrier", kCarrierBatchId, false, {}},
                                                 {"truth", kTruthRecordId, true, {}}};
    constexpr ModelSlotInfo kSceneSlots[] = {
        {"mechanism", "IScatteringMechanism", 1, 1, 0, false, true},
        {"tx_antenna", "IAntennaPattern", 1, 0, 0},
        {"rx_antenna", "IAntennaPattern", 1, 0, 0},
        {"propagation", "IPropagation", 1, 0, 0},
        {"timeline", "ITimeline", 1, 0, 0}};
    constexpr StageInfo kMetadata{"curf.simulation.stage.scatter",
                                  kInputs,
                                  1,
                                  kOutputs,
                                  2,
                                  kSceneSlots,
                                  5,
                                  0,
                                  {},
                                  ReusePolicy::gpu_complete};

    // Truth scratch rows of consecutive mechanisms start on this many f64/i64
    // elements (256 bytes), the CUDA view alignment.
    constexpr std::size_t kTruthAlignment = 32;

    // Point-target truth fields of a TruthRecord.
    constexpr std::size_t kTruthFieldCount = 11;

    // The eleven pinned TruthRecord point-target fields, in contract order, for
    // `rows` [window, carrier] rows.
    std::array<FieldCapacity, kTruthFieldCount> truth_fields(std::int64_t rows) noexcept {
      const Device pinned = Device::host_pinned;
      return {
          {{offsetof(TruthRecord, point_targets.instance_id),
            tensor_spec(DType::i64, pinned, {rows})},
           {offsetof(TruthRecord, point_targets.window_index),
            tensor_spec(DType::i64, pinned, {rows})},
           {offsetof(TruthRecord, point_targets.range_m), tensor_spec(DType::f64, pinned, {rows})},
           {offsetof(TruthRecord, point_targets.doppler_hz),
            tensor_spec(DType::f64, pinned, {rows})},
           {offsetof(TruthRecord, point_targets.azimuth_rad),
            tensor_spec(DType::f64, pinned, {rows})},
           {offsetof(TruthRecord, point_targets.elevation_rad),
            tensor_spec(DType::f64, pinned, {rows})},
           {offsetof(TruthRecord, point_targets.signal_power_w),
            tensor_spec(DType::f64, pinned, {rows})},
           {offsetof(TruthRecord, point_targets.tx_range_m),
            tensor_spec(DType::f64, pinned, {rows})},
           {offsetof(TruthRecord, point_targets.rx_range_m),
            tensor_spec(DType::f64, pinned, {rows})},
           {offsetof(TruthRecord, point_targets.bistatic_angle_rad),
            tensor_spec(DType::f64, pinned, {rows})},
           {offsetof(TruthRecord, point_targets.rcs_sqm),
            tensor_spec(DType::f64, pinned, {rows})}}};
    }

    // The point-target fields of a TruthRecord, in contract order.
    std::array<TensorView*, kTruthFieldCount> truth_views(TruthRecord& record) noexcept {
      PointTargetTruth& fields = record.point_targets;
      return {&fields.instance_id,
              &fields.window_index,
              &fields.range_m,
              &fields.doppler_hz,
              &fields.azimuth_rad,
              &fields.elevation_rad,
              &fields.signal_power_w,
              &fields.tx_range_m,
              &fields.rx_range_m,
              &fields.bistatic_angle_rad,
              &fields.rcs_sqm};
    }

    // The six carrier fields a mechanism fills besides the anchor, in sink
    // order: [T, C, ...] positions, velocities and amplitudes, then [C] labels.
    template <class Arrays>
    auto carrier_views(Arrays& arrays) noexcept {
      return std::array{&arrays.entry_pos,
                        &arrays.velocity,
                        &arrays.amplitude,
                        &arrays.instance_id,
                        &arrays.class_id,
                        &arrays.bounce_order};
    }

    // The runtime orders output tensors by the fields in the CarrierBatch contract.
    using ScatterFields = std::array<FieldCapacity, kPointCarrierFieldCount + 1>;

    ScatterFields scatter_fields(std::int64_t transmissions,
                                 std::int64_t carriers,
                                 bool path_correction) noexcept {
      const auto point = point_carrier_fields(transmissions, carriers);
      ScatterFields fields{};
      if (path_correction) {
        std::copy_n(point.begin(), 2, fields.begin());
        fields[2] = {offsetof(CarrierBatch, arrays.internal_path),
                     tensor_spec(DType::f32, Device::cuda, {transmissions, carriers})};
        std::copy(point.begin() + 2, point.end(), fields.begin() + 3);
      } else {
        std::copy(point.begin(), point.end(), fields.begin());
      }
      return fields;
    }

    // Copy carriers [source_first, source_first + count) of `rows` rows with
    // `source_carriers` carriers each to carriers [target_first, ...) of rows
    // with `target_carriers` carriers each; one carrier is `bytes` bytes.
    Status copy_carriers(void* target,
                         std::size_t target_carriers,
                         std::size_t target_first,
                         const void* source,
                         std::size_t source_carriers,
                         std::size_t source_first,
                         std::size_t count,
                         std::size_t rows,
                         std::size_t bytes,
                         cudaMemcpyKind kind,
                         cudaStream_t stream) noexcept {
      if (!count || !rows) return success();
      return cuda_status(
          cudaMemcpy2DAsync(static_cast<std::byte*>(target) + target_first * bytes,
                            target_carriers * bytes,
                            static_cast<const std::byte*>(source) + source_first * bytes,
                            source_carriers * bytes,
                            count * bytes,
                            rows,
                            kind,
                            stream));
    }

    // Bytes of one carrier in a [T, C, ...] or [C] carrier field.
    std::size_t carrier_bytes(const TensorView& field) noexcept {
      return dtype_size(field.dtype) *
             (field.rank == 3 ? static_cast<std::size_t>(field.shape[2]) : std::size_t{1});
    }

    // Compose-time checks of the antenna and propagation capabilities against
    // the timeline: a polarized antenna needs an authored nominal receive
    // reference and a scalar pair an H one; stepped-FD synthesis evaluates the
    // antennas only at each carrier, so it refuses frequency-dependent
    // patterns; added multipath carriers are not supported yet.
    Status check_models(const TimelineDescription& timeline, const LinkModels& models) noexcept {
      const std::uint32_t tx = models.tx->capabilities(), rx = models.rx->capabilities();
      const bool polarized = ((tx | rx) & kAntennaPolarized) != 0;
      if (polarized && !timeline.nominal_rx_jones_authored)
        return invalid(
            "a polarized tx_antenna or rx_antenna needs an authored nominal receive reference");
      if (!polarized && !nominal_hh(timeline.nominal_rx_jones))
        return unsupported("scalar tx_antenna and rx_antenna need an H nominal receive reference");
      if (timeline.domain == Domain::fd_stepped && ((tx | rx) & kAntennaFrequencyDependent))
        return unsupported("stepped-FD synthesis refuses a frequency-dependent antenna");
      if (models.propagation->info().capabilities & kAddsCarriers)
        return unsupported("propagation that adds carriers is not supported");
      return success();
    }

    // One bound mechanism: its capacity, the first of its sink slots and
    // whether it declares truth (kMechanismProvidesTruth).
    struct Bound {
      IScatteringMechanism* model = nullptr;
      MechanismCapacity capacity{};
      std::int32_t first_slot = 0;
      bool truth = false;
      bool path_correction = false;
    };

    // The mechanisms bound to slot 0, in binding order, with their sink
    // slots; the carriers per source TX across all of their sub-batches; and
    // those of the mechanisms that declare truth. Each mechanism's carriers x
    // sub-batches and the total must fit the int32 carrier header. A mechanism
    // bound twice is refused: a stateful mechanism (Points snapshots the block
    // in evaluate) is not evaluated twice per block, and its truth refers to
    // the block it just evaluated. The declared forms are scalar_identity
    // and/or diagonal, and diagonal ([S_hh, S_vv] in the BSA basis) needs a
    // polarized antenna to project. May throw std::bad_alloc.
    Status bound_mechanisms(const ModelBindings& bindings,
                            const LinkModels& models,
                            std::vector<Bound>& out,
                            std::int64_t& carriers,
                            std::int64_t& truth_carriers) {
      constexpr std::int64_t limit = std::numeric_limits<std::int32_t>::max();
      out.clear();
      carriers = truth_carriers = 0;
      const std::size_t count = bindings.size(0);
      if (!count) return invalid("scatter needs at least one mechanism");
      std::int64_t slots = 0;
      for (std::size_t i = 0; i < count; ++i) {
        auto* mechanism = dynamic_cast<IScatteringMechanism*>(bindings.at(0, i));
        if (!mechanism) return invalid("scatter needs a mechanism");
        for (const Bound& prior : out)
          if (prior.model == mechanism) return invalid("scatter binds a mechanism more than once");
        MechanismCapacity capacity{};
        const Status status = mechanism->capacity(capacity);
        if (!is_ok(status)) return status;
        if (capacity.carriers < 0 || capacity.sub_batches < 1 ||
            capacity.carriers > limit / capacity.sub_batches)
          return invalid("mechanism carrier capacity is not representable");
        if (!capacity.amp_forms || (capacity.amp_forms & ~kSupportedAmpForms))
          return invalid("mechanism amp_forms must be scalar_identity and/or diagonal");
        if ((capacity.amp_forms & amp_form_bit(AmpForm::diagonal)) &&
            !((models.tx->capabilities() | models.rx->capabilities()) & kAntennaPolarized))
          return invalid("diagonal carriers need a polarized tx_antenna or rx_antenna");
        const std::int64_t mechanism_carriers = capacity.carriers * capacity.sub_batches;
        if (mechanism_carriers > limit - carriers || capacity.sub_batches > limit - slots)
          return invalid("scatter mechanisms' total carrier capacity is not representable");
        const std::uint32_t capabilities = mechanism->info().capabilities;
        const bool truth = (capabilities & kMechanismProvidesTruth) != 0;
        out.push_back({mechanism,
                       capacity,
                       static_cast<std::int32_t>(slots),
                       truth,
                       (capabilities & kMechanismProvidesPathCorrection) != 0});
        carriers += mechanism_carriers;
        if (truth) truth_carriers += mechanism_carriers;
        slots += capacity.sub_batches;
      }
      return success();
    }

    // A bistatic timeline (a receiver on its own platform) supports point
    // targets with scalar antennas only: the polarization basis follows the
    // transmit look alone, and the other mechanisms model monostatic
    // backscatter. The antennas are checked before check_models, so a
    // bistatic polarized pair gets this refusal and not the nominal-reference one.
    Status check_bistatic_antennas(const TimelineDescription& timeline,
                                   const LinkModels& models) noexcept {
      if (timeline.geometry == LinkGeometry::bistatic &&
          ((models.tx->capabilities() | models.rx->capabilities()) & kAntennaPolarized))
        return unsupported(
            "bistatic geometry does not support a polarized tx_antenna or rx_antenna yet");
      return success();
    }

    Status check_mechanisms(const TimelineDescription& timeline,
                            const std::vector<Bound>& mechanisms) noexcept {
      if (timeline.geometry != LinkGeometry::bistatic && !timeline.ddm_transmitters)
        return success();
      for (const Bound& mechanism : mechanisms) {
        const char* type_name = mechanism.model->info().type_name;
        const std::string_view type = type_name ? type_name : "";
        if (timeline.geometry == LinkGeometry::bistatic &&
            type != "curf.simulation.scattering.points")
          return unsupported(
              "bistatic geometry supports only point targets "
              "(curf.simulation.scattering.points) yet");
        if (timeline.ddm_transmitters &&
            (type == "curf.terrain.clutter" || type == "curf.sea_clutter.ocean"))
          return unsupported("FMCW DDM does not support terrain or sea clutter");
      }
      return success();
    }

    // The bound antenna and propagation interfaces at slots 1..3.
    Status link_models(const ModelBindings& bindings, LinkModels& out) noexcept {
      out = {dynamic_cast<const IAntennaPattern*>(bindings.at(1)),
             dynamic_cast<const IAntennaPattern*>(bindings.at(2)),
             dynamic_cast<const IPropagation*>(bindings.at(3))};
      return out.tx && out.rx && out.propagation
                 ? success()
                 : invalid("scatter needs tx_antenna, rx_antenna and propagation models");
    }

    // Borrows Pipeline models. Owns only the prepared sink, the per-carrier
    // step's scratch, the diagonal projection buffer, the stream and the
    // optional truth scratch; batch_ and truth_ describe runtime output leases. The timeline is
    // read only through ITimeline.
    class Scatter final : public IStage,
                          public StagePlanning,
                          public ITruthControl,
                          public IStageCapacity,
                          public IStageDrainStatus,
                          public ICollectionStart,
                          public IParamUpdateStage {
      // One mechanism's carriers in the block's gathered batch.
      struct Span {
        std::size_t offset = 0, count = 0;
        std::uint32_t mechanism_id = 0;
        bool submitted = false;
      };
      // One truth-declaring mechanism's rows: they start at element `region`
      // of each truth scratch tensor and hold [window, carriers] rows.
      struct TruthPart {
        std::size_t region = 0, carriers = 0;
      };

      std::vector<Bound> mechanisms_;
      std::vector<SinkSlotCapacity> slots_;  // carriers and forms per sink slot
      // Carriers of the largest slot that may hold diagonal carriers: the
      // projection buffer's size; zero without diagonal carriers.
      std::size_t projection_carriers_ = 0;
      std::vector<Span> spans_;
      std::vector<ExecCtx> contexts_;
      std::vector<TruthPart> truth_parts_;
      std::int64_t carriers_ = 0;  // per source TX, across all mechanisms and sub-batches
      // Per source TX, across the truth-declaring mechanisms, and their count.
      std::int64_t truth_carriers_ = 0;
      std::size_t truth_mechanisms_ = 0;
      // With truth enabled and a truth-declaring mechanism bound next to
      // others, the largest declaring mechanism's carriers (at least one), the
      // size of the dense per-mechanism batch truth() reads; zero otherwise.
      std::int64_t view_carriers_ = 0;
      LinkModels models_{};
      CarrierLink link_;
      const ITimeline* timeline_ = nullptr;
      TimelineDescription timing_{};
      // GPS time of this collection's first receive window, found at its first block.
      Epoch collection_start_{};
      bool collection_start_known_ = false;
      std::int64_t transmissions_ = 0;  // source rows of the largest block
      RunContext run_{};
      PreparedSink sink_;
      Tensor projection_;  // c64 [T, C, 1]: a diagonal sub-batch's projection
      CarrierBatch batch_{}, mechanism_batch_{};
      TruthRecord truth_{}, device_truth_{};
      std::array<Tensor, kTruthFieldCount> truth_scratch_{};
      std::array<Tensor, 6> view_scratch_{};
      Stream stream_;
      ScatterFields carrier_capacity_{};
      MechanismList mechanism_list_{};  // the bound mechanisms, published on `carrier`
      bool path_correction_ = false;
      std::array<FieldCapacity, kTruthFieldCount> truth_capacity_{};
      bool configured_ = false, prepared_ = false, truth_enabled_ = true;
      // Set by the composition capacity query: whether a bound mechanism
      // declares truth.
      bool composed_ = false, composed_truth_ = false;

     public:
      StageInfo info() const noexcept override {
        StageInfo value = kMetadata;
        if (!truth_enabled_) value.outputs = kOutputsWithoutTruth;
        return value;
      }

      // Carriers are [source TX, carrier]: the sources come from the pulse
      // input and the carriers from the mechanisms' total capacity. Truth rows
      // are [window, carrier] over the truth-declaring mechanisms' carriers
      // only; the runtime drops them while truth is disabled.
      // The antenna and propagation capabilities are checked here, at
      // composition.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        try {
          const PortCapacity* pulse = query.input(0);
          const TensorSpec* sources =
              pulse ? pulse->field(offsetof(PulseBlock, tx.transmission_id)) : nullptr;
          const TensorSpec* windows =
              pulse ? pulse->field(offsetof(PulseBlock, windows.RcvTime)) : nullptr;
          const ITimeline* timeline = dynamic_cast<const ITimeline*>(query.models.at(4));
          if (output_count != 2 || !sources || !windows || !timeline)
            return invalid("scatter needs a pulse input capacity and a timeline");
          transmissions_ = sources->shape[0];
          LinkModels models{};
          TimelineDescription timing{};
          Status status = link_models(query.models, models);
          if (is_ok(status)) status = radio::checked_description(*timeline, timing);
          if (is_ok(status)) status = check_bistatic_antennas(timing, models);
          if (is_ok(status)) status = check_models(timing, models);
          std::vector<Bound> mechanisms;
          std::int64_t carriers = 0, truth_carriers = 0;
          if (is_ok(status))
            status = bound_mechanisms(query.models, models, mechanisms, carriers, truth_carriers);
          if (is_ok(status)) status = check_mechanisms(timing, mechanisms);
          if (!is_ok(status)) return status;

          const bool path_correction =
              timing.domain == Domain::fd_stepped &&
              std::any_of(mechanisms.begin(), mechanisms.end(), [](const Bound& m) {
                return m.path_correction;
              });
          carrier_capacity_ = scatter_fields(sources->shape[0], carriers, path_correction);
          truth_capacity_ = truth_fields(windows->shape[0] * truth_carriers);
          composed_truth_ = std::any_of(mechanisms.begin(), mechanisms.end(), [](const Bound& m) {
            return m.truth;
          });
          mechanism_list_ = {};
          for (const Bound& mechanism : mechanisms)
            add_mechanism(mechanism_list_, mechanism.model->info().type_name);
          composed_ = true;
          outputs[0] =
              port_capacity(carrier_capacity_.data(), kPointCarrierFieldCount + path_correction);
          outputs[0].mechanisms = &mechanism_list_;
          outputs[1] = port_capacity(truth_capacity_.data(), truth_capacity_.size());
          return success();
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "scatter capacity allocation failed");
        }
      }

      // Truth must be chosen before configure so planning matches the work.
      // After the composer's capacity query, enabled truth without a
      // truth-declaring mechanism is refused here, at the stage's path;
      // configure checks it again for a stage added without that query.
      Status set_truth_enabled(bool enabled) noexcept override {
        if ((configured_ || prepared_) && enabled != truth_enabled_)
          return invalid("scatter truth setting cannot change after configure");
        if (enabled && composed_ && !composed_truth_) return no_truth_mechanism();
        truth_enabled_ = enabled;
        return success();
      }

      // Bind the models, check the antenna and propagation capabilities and
      // plan every prepared and output allocation. With truth enabled, at
      // least one mechanism must declare kMechanismProvidesTruth.
      Status configure(const Params&, const ModelBindings& bindings) noexcept override {
        try {
          if (configured_) return invalid("scatter is already configured");
          timeline_ = dynamic_cast<const ITimeline*>(bindings.at(4));
          if (prepared_ || !timeline_) return invalid("scatter model bindings differ");
          Status checked = link_models(bindings, models_);
          if (is_ok(checked)) checked = radio::checked_description(*timeline_, timing_);
          if (is_ok(checked)) checked = check_bistatic_antennas(timing_, models_);
          if (is_ok(checked)) checked = check_models(timing_, models_);
          if (is_ok(checked))
            checked = bound_mechanisms(bindings, models_, mechanisms_, carriers_, truth_carriers_);
          if (is_ok(checked)) checked = check_mechanisms(timing_, mechanisms_);
          if (!is_ok(checked)) return checked;

          const std::size_t mechanism_count = mechanisms_.size();
          truth_mechanisms_ = 0;
          for (const Bound& mechanism : mechanisms_) truth_mechanisms_ += mechanism.truth;
          // Truth would never be published, so a truth consumer would wait
          // forever; refuse it here instead of at the first block.
          if (truth_enabled_ && !truth_mechanisms_) return no_truth_mechanism();
          spans_.assign(mechanism_count, {});
          contexts_.assign(mechanism_count, {});
          truth_parts_.assign(mechanism_count, {});
          slots_.clear();
          projection_carriers_ = 0;
          for (const Bound& mechanism : mechanisms_) {
            const SinkSlotCapacity slot{
                static_cast<std::size_t>(mechanism.capacity.carriers),
                mechanism.capacity.amp_forms,
                timing_.domain == Domain::fd_stepped && mechanism.path_correction};
            path_correction_ |= slot.path_correction;
            slots_.insert(slots_.end(),
                          static_cast<std::size_t>(mechanism.capacity.sub_batches),
                          slot);
            if (slot.amp_forms & amp_form_bit(AmpForm::diagonal))
              projection_carriers_ = std::max(projection_carriers_, slot.carriers);
            if (truth_enabled_ && mechanism.truth && mechanism_count > 1)
              view_carriers_ =
                  std::max({view_carriers_,
                            std::int64_t{1},
                            mechanism.capacity.carriers * mechanism.capacity.sub_batches});
          }

          // Carrier outputs 1..3 scale with the window count; truth fields and
          // their scratch scale with the truth-declaring mechanisms' carriers
          // (plus the alignment of each later declaring mechanism's rows); the
          // sink holds seven private tensors per sub-batch, the per-carrier
          // step its scratch and diagonal sub-batches one projection buffer.
          // A declaring mechanism bound next to others also needs the dense
          // per-mechanism batch.
          const std::size_t carriers = static_cast<std::size_t>(carriers_);
          plan_model_contexts_ = true;
          for (std::size_t i = 1; i < 4 + std::size_t(path_correction_); ++i)
            plan_axis(0, i, 0, 0, 1);
          if (truth_enabled_)
            for (std::size_t i = 0; i < kTruthFieldCount; ++i) {
              plan_axis(1, i, 0, truth_carriers_);
              if (truth_mechanisms_)
                plan_private_windows(Device::cuda,
                                     (truth_mechanisms_ - 1) * kTruthAlignment * sizeof(double),
                                     static_cast<std::size_t>(truth_carriers_) * sizeof(double));
            }
          for (const SinkSlotCapacity& slot : slots_) {
            const std::size_t carrier_count = slot.carriers;
            const std::size_t components =
                static_cast<std::size_t>(sink_components(slot.amp_forms));
            plan_private(Device::cuda, 3 * sizeof(double), 0);
            plan_private(Device::cuda, 0, carrier_count * 3 * sizeof(double));
            plan_private(Device::cuda, 0, carrier_count * 3 * sizeof(float));
            plan_private(Device::cuda, 0, carrier_count * components * sizeof(c64));
            plan_private(Device::cuda, carrier_count * sizeof(std::int64_t), 0);
            plan_private(Device::cuda, carrier_count * sizeof(std::uint16_t), 0);
            plan_private(Device::cuda, carrier_count * sizeof(std::uint8_t), 0);
            if (slot.path_correction) plan_private(Device::cuda, 0, carrier_count * sizeof(float));
          }
          for (const std::size_t bytes : CarrierLink::bytes_per_transmission(carriers))
            plan_private(Device::cuda, 0, bytes);
          if (projection_carriers_)
            plan_private(Device::cuda, 0, projection_carriers_ * sizeof(c64));
          if (view_carriers_) {
            const std::size_t count = static_cast<std::size_t>(view_carriers_);
            plan_private(Device::cuda, 0, count * 3 * sizeof(double));
            plan_private(Device::cuda, 0, count * 3 * sizeof(float));
            plan_private(Device::cuda, 0, count * sizeof(c64));
            plan_private(Device::cuda, count * sizeof(std::int64_t), 0);
            plan_private(Device::cuda, count * sizeof(std::uint16_t), 0);
            plan_private(Device::cuda, count * sizeof(std::uint8_t), 0);
          }
          configured_ = true;
          return success();
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "scatter planning allocation failed");
        } catch (...) {
          return invalid("scatter planning capacity is not representable");
        }
      }

      // A re-arm replaces the cached description, whose collection ID keys
      // the Swerling 1/3 draws of the next dwell. A re-arm that replaced an
      // antenna's parameters (IParamUpdate) has applied them before this check,
      // so the composition's antenna checks run again: a steer that tilts an
      // analytic pattern makes it polarized, which needs what a pipeline
      // composed with that pattern needs.
      Status check_collection_start(const CollectionStart& start) const noexcept override {
        if (!configured_) return success();
        Status status = check_bistatic_antennas(start.timeline, models_);
        if (is_ok(status)) status = check_models(start.timeline, models_);
        if (!is_ok(status)) return status;
        const bool polarized =
            ((models_.tx->capabilities() | models_.rx->capabilities()) & kAntennaPolarized) != 0;
        for (const Bound& mechanism : mechanisms_)
          if ((mechanism.capacity.amp_forms & amp_form_bit(AmpForm::diagonal)) != 0 && !polarized)
            return invalid("diagonal carriers need a polarized tx_antenna or rx_antenna");
        return success();
      }
      Status apply_collection_start(const CollectionStart& start) noexcept override {
        timing_ = start.timeline;
        collection_start_known_ = false;
        return success();
      }

      // Prepare the sink, the per-carrier step and optional truth scratch.
      // With the timeline's receive history there can be more TX rows than
      // windows, so all are sized for it; without a planned block shape the
      // pulse input's capacity bounds the TX rows.
      Status prepare(const RunContext& run) noexcept override {
        if (prepared_ || !configured_ || !timeline_) return invalid("scatter setup differs");
        Status status = check_run_context(run);
        if (!is_ok(status)) return status;
        const std::size_t transmissions =
            static_cast<std::size_t>(selected_shape_ ? selected_transmissions_ : transmissions_);

        status = prepare_stream(run, stream_);
        if (!is_ok(status)) return status;
        if (truth_enabled_ && truth_mechanisms_) {
          const std::int64_t dims[] = {
              static_cast<std::int64_t>(selected_windows_) * truth_carriers_ +
              static_cast<std::int64_t>((truth_mechanisms_ - 1) * kTruthAlignment)};
          for (std::size_t i = 0; i < truth_scratch_.size(); ++i) {
            status = prepare_tensor(run,
                                    i < 2 ? DType::i64 : DType::f64,
                                    Device::cuda,
                                    dims,
                                    truth_scratch_[i]);
            if (!is_ok(status)) return status;
          }
        }
        if (view_carriers_) {
          const std::int64_t rows = static_cast<std::int64_t>(transmissions);
          const std::int64_t vector[] = {rows, view_carriers_, 3},
                             amplitude[] = {rows, view_carriers_, 1}, labels[] = {view_carriers_};
          const std::pair<DType, std::span<const std::int64_t>> fields[] = {{DType::f64, vector},
                                                                            {DType::f32, vector},
                                                                            {DType::c64, amplitude},
                                                                            {DType::i64, labels},
                                                                            {DType::u16, labels},
                                                                            {DType::u8, labels}};
          for (std::size_t i = 0; i < view_scratch_.size(); ++i) {
            status = prepare_tensor(run,
                                    fields[i].first,
                                    Device::cuda,
                                    fields[i].second,
                                    view_scratch_[i]);
            if (!is_ok(status)) return status;
          }
        }
        status = link_.prepare(run, transmissions, static_cast<std::size_t>(carriers_));
        if (!is_ok(status)) return status;
        if (projection_carriers_) {
          const std::int64_t dims[] = {static_cast<std::int64_t>(transmissions),
                                       static_cast<std::int64_t>(projection_carriers_),
                                       1};
          status = prepare_tensor(run, DType::c64, Device::cuda, dims, projection_);
          if (!is_ok(status)) return status;
        }
        status = sink_.prepare(run, slots_, 0, transmissions);
        if (is_ok(status)) {
          run_ = run;
          prepared_ = true;
        }
        return status;
      }

      // Evaluate every mechanism, in binding order, into its sub-batches of
      // the sink; acquire the outputs, project each submitted sub-batch and
      // gather it in order, and retire the sub-batches once the reads are
      // queued. Then forward the mechanisms' truth, if any. Descriptors are
      // published on enqueue, not on completion.
      Status execute(BlockContext& ctx, const Inputs& inputs, Outputs& outputs) noexcept override {
        const PulseBlock* pulse = input<PulseBlock>(inputs, 0, kPulseBlockId);
        if (!prepared_ || !pulse || !ctx.header || ctx.stream() != stream_.handle())
          return invalid("scatter input/owning stream is absent");
        Status status = validate(*pulse);
        if (!is_ok(status)) return status;
        if (pulse->header.run_id != run_.run_id ||
            pulse->header.block_index != ctx.header->block_index)
          return invalid("scatter block identity differs");

        if (!collection_start_known_) {
          double earliest_s = 0, latest_s = 0;
          status = receive_time_range(*timeline_, timing_, 1, earliest_s, latest_s);
          if (!is_ok(status)) return status;
          collection_start_ =
              Epoch{timing_.collection_epoch.gps_ns + std::llround(earliest_s * 1e9)};
          collection_start_known_ = true;
        }
        const CollectionLookahead lookahead{pulse->header.epoch,
                                            pulse->header.epoch,
                                            nullptr,
                                            timing_.collection_id,
                                            collection_start_};
        for (std::size_t m = 0; m < mechanisms_.size() && is_ok(status); ++m) {
          const Bound& mechanism = mechanisms_[m];
          status = point_model_context(ctx, *mechanism.model, contexts_[m]);
          if (is_ok(status))
            status = mechanism.model->prepare_collection(*run_.scene, lookahead, contexts_[m]);
          if (is_ok(status)) {
            // The first failure stops the block: the failing mechanism's
            // open reservations are canceled and its status is returned
            // unchanged; later mechanisms do not run.
            SubBatchRange range(sink_, mechanism.first_slot, mechanism.capacity.sub_batches);
            status = mechanism.model->evaluate(*pulse, *run_.scene, range, contexts_[m]);
            if (!is_ok(status)) range.cancel_open();
          }
        }
        if (is_ok(status)) status = gather(ctx, *pulse);
        const Status retired = sink_.retire_all();
        if (!is_ok(status)) return status;
        if (!is_ok(retired)) return retired;

        status = validate(batch_);
        if (!is_ok(status)) return status;
        if (!truth_enabled_) return publish(outputs, 0, kCarrierBatchId, &batch_, sizeof(batch_));

        bool provided = false;
        status = forward_truth(ctx, *pulse, provided);
        if (!is_ok(status)) return status;
        status = publish(outputs, 0, kCarrierBatchId, &batch_, sizeof(batch_));
        return is_ok(status) && provided
                   ? publish(outputs, 1, kTruthRecordId, &truth_, sizeof(truth_))
                   : status;
      }

      // Drain the sink's stream; on failure the sink is never freed.
      Status finish(const RunContext&) noexcept override { return sink_.finish(); }

      // Called after every stream has completed and before any finish: the
      // first fault a mechanism's queued device checks found, in binding order.
      Status drained_status() const noexcept override {
        for (const Bound& mechanism : mechanisms_) {
          const Status status = mechanism.model->drained_status();
          if (!is_ok(status)) return status;
        }
        return success();
      }

     private:
      static Status no_truth_mechanism() noexcept {
        return invalid(
            "truth is enabled but no bound mechanism provides truth; set truth_enabled: false");
      }

      // Apply the per-carrier step (antennas, projection and propagation) to
      // one submitted sub-batch with its own form: a scalar one projects in
      // place in its sink slot, a diagonal one into the projection buffer.
      // `part` then points at the projection.
      Status project(BlockContext& ctx, const PulseBlock& pulse, CarrierBatch& part) noexcept {
        TensorView projected = part.arrays.amplitude;
        if (part.header.amp_form != AmpForm::scalar_identity) {
          AllocationLease lease;
          Status status = projection_.dense_view(projected, lease);
          if (is_ok(status) && projection_.lease().valid())
            status = projection_.record_use(stream_);
          if (!is_ok(status)) return status;
        }
        return link_.apply(ctx, pulse, models_, part, projected);
      }

      // Acquire the carrier outputs for the submitted carriers, project each
      // sub-batch and copy it into them, in sink order: binding order, then
      // each mechanism's sub-batch order; the copy reads the projection
      // buffer before the next sub-batch reuses it (stream order). Records
      // each mechanism's carrier span. Every sub-batch is relative to the
      // pulse block's anchor, so the first one's anchor is kept. Sub-batch
      // rows have a smaller pitch than the full output, so each TX plane is
      // copied with 2D copies, keeping source and carrier order.
      Status gather(BlockContext& ctx, const PulseBlock& pulse) noexcept {
        const std::int32_t tx_count = pulse.header.tx_count;
        const CarrierBatch* first = nullptr;
        std::size_t carrier_total = 0;
        for (std::size_t m = 0; m < mechanisms_.size(); ++m) {
          const Bound& mechanism = mechanisms_[m];
          Span& span = spans_[m];
          span = {carrier_total, 0, 0, false};
          for (std::int32_t k = 0; k < mechanism.capacity.sub_batches; ++k)
            if (const CarrierBatch* source =
                    sink_.submitted(static_cast<std::size_t>(mechanism.first_slot + k))) {
              if (source->header.n_tx != tx_count)
                return invalid("mechanism sub-batch TX rows differ from the pulse block");
              if (!first) first = source;
              if (!span.submitted) span.mechanism_id = source->header.mechanism_id;
              span.submitted = true;
              span.count += static_cast<std::size_t>(source->header.n_carriers);
            }
          carrier_total += span.count;
        }
        if (!first) return invalid("mechanism submitted no carriers");

        batch_ = {};
        const ScatterFields carrier_fields =
            scatter_fields(tx_count, static_cast<std::int64_t>(carrier_total), path_correction_);
        const std::size_t field_count = kPointCarrierFieldCount + path_correction_;
        for (std::size_t i = 0; i < field_count; ++i) {
          const Status status = output(ctx,
                                       0,
                                       i,
                                       carrier_fields[i].tensor,
                                       record_field(batch_, carrier_fields[i].field_offset));
          if (!is_ok(status)) return status;
        }
        TensorView extra;
        if (is_ok(ctx.output_tensor(0, field_count, extra)))
          return invalid("scatter carrier capacity has extra fields");

        CarrierBatchHeader& header = batch_.header;
        header.contract = kCarrierBatchId;
        header.block_index = static_cast<std::uint64_t>(pulse.header.block_index);
        header.mechanism_id = first->header.mechanism_id;
        header.presence = kHasVelocity | kHasLabels;
        if (path_correction_) header.presence |= kHasPathCorrection;
        header.layout = CarrierLayout::per_tx;
        header.freq_dep = FreqDep::none;
        header.end_of_block = 1;
        header.amp_form = AmpForm::projected;
        header.n_tx = tx_count;
        header.n_ch = 1;
        header.n_carriers = static_cast<std::int32_t>(carrier_total);
        header.n_pol = 1;
        header.n_terms = 1;

        Status status = cuda_status(cudaMemcpyAsync(batch_.arrays.anchor.data,
                                                    first->arrays.anchor.data,
                                                    3 * sizeof(double),
                                                    cudaMemcpyDeviceToDevice,
                                                    ctx.stream()));
        if (!is_ok(status)) return status;
        std::size_t offset = 0;
        for (std::size_t part = 0; part < sink_.count(); ++part) {
          const CarrierBatch* submitted = sink_.submitted(part);
          if (!submitted) continue;
          CarrierBatch projected = *submitted;
          status = project(ctx, pulse, projected);
          if (!is_ok(status)) return status;
          // Every sub-batch takes the same antennas and propagation.
          if (submitted == first)
            header.applied = projected.header.applied;
          else if (projected.header.applied != header.applied)
            return invalid("mechanism sub-batches differ in their applied factors");

          const CarrierBatch* source = &projected;
          const std::size_t carrier_count = static_cast<std::size_t>(source->header.n_carriers);
          const auto from = carrier_views(source->arrays);
          const auto to = carrier_views(batch_.arrays);
          for (std::size_t i = 0; i < from.size(); ++i) {
            status = copy_carriers(to[i]->data,
                                   carrier_total,
                                   offset,
                                   from[i]->data,
                                   carrier_count,
                                   0,
                                   carrier_count,
                                   i < 3 ? static_cast<std::size_t>(tx_count) : 1,
                                   carrier_bytes(*from[i]),
                                   cudaMemcpyDeviceToDevice,
                                   ctx.stream());
            if (!is_ok(status)) return status;
          }
          if (path_correction_ && tx_count > 0 && carrier_count > 0) {
            void* paths = batch_.arrays.internal_path.data;
            if (source->header.presence & kHasPathCorrection)
              status = copy_carriers(paths,
                                     carrier_total,
                                     offset,
                                     source->arrays.internal_path.data,
                                     carrier_count,
                                     0,
                                     carrier_count,
                                     tx_count,
                                     sizeof(float),
                                     cudaMemcpyDeviceToDevice,
                                     ctx.stream());
            else
              status = cuda_status(cudaMemset2DAsync(static_cast<float*>(paths) + offset,
                                                     carrier_total * sizeof(float),
                                                     0,
                                                     carrier_count * sizeof(float),
                                                     tx_count,
                                                     ctx.stream()));
            if (!is_ok(status)) return status;
          }
          offset += carrier_count;
        }
        return success();
      }

      // The batch mechanism `m`'s truth() reads: the published batch when it
      // is the only mechanism, else a dense copy of its carrier span in the
      // per-mechanism scratch, with its carrier count and mechanism ID.
      Status mechanism_batch(BlockContext& ctx, std::size_t m, const CarrierBatch*& out) noexcept {
        if (mechanisms_.size() == 1) {
          out = &batch_;
          return success();
        }
        const Span& span = spans_[m];
        if (span.count > static_cast<std::size_t>(view_carriers_))
          return invalid("mechanism carriers exceed the truth view capacity");
        mechanism_batch_ = batch_;
        mechanism_batch_.header.presence &= ~kHasPathCorrection;
        mechanism_batch_.arrays.internal_path = {};
        mechanism_batch_.header.n_carriers = static_cast<std::int32_t>(span.count);
        if (span.submitted) mechanism_batch_.header.mechanism_id = span.mechanism_id;
        const auto from = carrier_views(std::as_const(batch_).arrays);
        const auto to = carrier_views(mechanism_batch_.arrays);
        const std::size_t total = static_cast<std::size_t>(batch_.header.n_carriers),
                          rows = static_cast<std::size_t>(batch_.header.n_tx);
        for (std::size_t i = 0; i < to.size(); ++i) {
          AllocationLease lease;
          Status status = view_scratch_[i].dense_view(*to[i], lease);
          if (!is_ok(status)) return status;
          std::int64_t dims[3] = {};
          const std::uint8_t rank = from[i]->rank;
          if (rank != 3 && rank != 1) return invalid("scatter carrier field rank differs");
          std::copy(from[i]->shape, from[i]->shape + rank, dims);
          dims[rank == 3 ? 1 : 0] = static_cast<std::int64_t>(span.count);
          status = view(*to[i], from[i]->dtype, Device::cuda, {dims, rank});
          if (!is_ok(status)) return status;
          if (view_scratch_[i].lease().valid()) {
            status = view_scratch_[i].record_use(stream_);
            if (!is_ok(status)) return status;
          }
          status = copy_carriers(to[i]->data,
                                 span.count,
                                 0,
                                 from[i]->data,
                                 total,
                                 span.offset,
                                 span.count,
                                 rank == 3 ? rows : 1,
                                 carrier_bytes(*from[i]),
                                 cudaMemcpyDeviceToDevice,
                                 ctx.stream());
          if (!is_ok(status)) return status;
        }
        out = &mechanism_batch_;
        return success();
      }

      // Ask each truth-declaring mechanism, in binding order, for truth into
      // its own aligned rows of the CUDA scratch, then copy the rows to the
      // pinned outputs. The published rows are [window, carrier], the
      // carriers being those of the declaring mechanisms in binding order.
      // Other mechanisms get no truth() call and no copy; a declaring one
      // that returns not_supported is an error. `provided` stays false when
      // no mechanism declares truth.
      Status forward_truth(BlockContext& ctx, const PulseBlock& pulse, bool& provided) noexcept {
        if (!truth_mechanisms_) return success();
        const std::size_t windows = static_cast<std::size_t>(pulse.header.window_count);
        const std::array<TensorView*, kTruthFieldCount> scratch = truth_views(device_truth_);
        for (Tensor& tensor : truth_scratch_)
          if (tensor.lease().valid()) {
            const Status status = tensor.record_use(stream_);
            if (!is_ok(status)) return status;
          }

        BlockHeader truth_header{};
        std::size_t parts = 0, region = 0, truth_carriers = 0;
        for (std::size_t m = 0; m < mechanisms_.size(); ++m) {
          if (!mechanisms_[m].truth) continue;
          const CarrierBatch* carriers = nullptr;
          Status status = mechanism_batch(ctx, m, carriers);
          if (!is_ok(status)) return status;
          const std::size_t count = static_cast<std::size_t>(carriers->header.n_carriers);
          const std::size_t rows = windows * count;

          // This mechanism's rows start at `region` of each scratch tensor.
          device_truth_ = {};
          for (std::size_t i = 0; i < truth_scratch_.size(); ++i) {
            AllocationLease lease;
            status = truth_scratch_[i].dense_view(*scratch[i], lease);
            if (!is_ok(status)) return status;
            const std::int64_t shape[] = {static_cast<std::int64_t>(region + rows)};
            const DType dtype = i < 2 ? DType::i64 : DType::f64;
            status = view(*scratch[i], dtype, Device::cuda, shape);
            if (!is_ok(status)) return status;
            scratch[i]->data =
                static_cast<std::byte*>(scratch[i]->data) + region * dtype_size(dtype);
            scratch[i]->shape[0] = static_cast<std::int64_t>(rows);
          }
          device_truth_.header = pulse.header;
          device_truth_.header.contract = kTruthRecordId;
          status = mechanisms_[m].model->truth(pulse,
                                               *carriers,
                                               timing_.tx_loss,
                                               device_truth_,
                                               contexts_[m]);
          if (status.code == StatusCode::not_supported)
            return invalid("a mechanism that declares truth provided none");
          if (!is_ok(status)) return status;
          if (!parts) truth_header = device_truth_.header;
          truth_parts_[parts++] = {region, count};
          truth_carriers += count;
          region += (rows + kTruthAlignment - 1) / kTruthAlignment * kTruthAlignment;
        }
        truth_ = {};
        const std::array<FieldCapacity, kTruthFieldCount> truth_outputs =
            truth_fields(static_cast<std::int64_t>(windows * truth_carriers));
        for (std::size_t i = 0; i < truth_outputs.size(); ++i) {
          const Status status = output(ctx,
                                       1,
                                       i,
                                       truth_outputs[i].tensor,
                                       record_field(truth_, truth_outputs[i].field_offset));
          if (!is_ok(status)) return status;
        }
        TensorView extra;
        if (is_ok(ctx.output_tensor(1, truth_outputs.size(), extra)))
          return invalid("scatter truth capacity has extra fields");
        truth_.header = truth_header;
        const std::array<TensorView*, kTruthFieldCount> host = truth_views(truth_);
        for (std::size_t i = 0; i < host.size(); ++i) {
          AllocationLease lease;
          TensorView base;
          Status status = truth_scratch_[i].dense_view(base, lease);
          if (!is_ok(status)) return status;
          std::size_t column = 0;
          for (std::size_t p = 0; p < parts; ++p) {
            const TruthPart& part = truth_parts_[p];
            const std::size_t bytes = dtype_size(host[i]->dtype);
            status = copy_carriers(host[i]->data,
                                   truth_carriers,
                                   column,
                                   static_cast<const std::byte*>(base.data) + part.region * bytes,
                                   part.carriers,
                                   0,
                                   part.carriers,
                                   windows,
                                   bytes,
                                   cudaMemcpyDeviceToHost,
                                   ctx.stream());
            if (!is_ok(status)) return status;
            column += part.carriers;
          }
        }
        Status status = validate(truth_);
        if (!is_ok(status)) return status;
        provided = true;
        return success();
      }
    };
  }  // namespace

  Status register_scatter_stage(Registry& registry) noexcept {
    return registry.add_stage(
        {kMetadata,
         &empty_schema(),
         {nullptr,
          [](void*, const Params&, IStage*& out) noexcept { return create_stage<Scatter>(out); },
          delete_stage},
         {},
         true,
         // prepare refuses a run context without a scene and phases.
         true});
  }
}  // namespace curf::scene::detail
