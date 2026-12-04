// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Sums carriers and signals into one coherent SignalBlock.
 *
 * The synthesis stage owns its synthesis engine (Synthesizer), chosen by the
 * bound timeline's domain and configured by the stage params; the timeline
 * and waveform are read only through their interfaces. It accepts up to four
 * projected carrier inputs (antennas and propagation are applied by the
 * scatter stages) and two already synthesized signals, validates them all,
 * checks the PD look-back against every echo, then clears and fills one
 * c64[channel,window,sample] CUDA output in sqrt(W). The receive stage adds
 * noise afterwards. The optional direct path, the only part that still needs
 * the antennas, is added once after every input; its TX and RX antennas are
 * bound only then. When a carrier input can carry a batch that forms rows
 * (Synthesizer::forms_rows), the stage also owns device scratch for the
 * engine's per-carrier terms (SynthesisScratch).
 */
#include <algorithm>
#include <curf/simulator/runtime/run_outcome.hpp>
#include <optional>

#include "common/stage_planning.hpp"
#include "synthesis/carrier_link.hpp"
#include "synthesis/synthesizer.hpp"

namespace curf::scene::detail {
  namespace {
    // Echo history that runs without a memory plan allocates its recurrence
    // scratch outside any plan; it takes at most 1/kHistoryScratchShare of
    // the device budget (always at least one window), leaving the rest to
    // the block outputs.
    constexpr std::size_t kHistoryScratchShare = 8;

    constexpr PortInfo kInputs[] = {{"pulse", kPulseBlockId, false, {}},
                                    {"carrier", kCarrierBatchId, false, {}},
                                    {"carrier_1", kCarrierBatchId, true, {}},
                                    {"carrier_2", kCarrierBatchId, true, {}},
                                    {"carrier_3", kCarrierBatchId, true, {}},
                                    {"signal_0", kSignalBlockId, true, {}},
                                    {"signal_1", kSignalBlockId, true, {}}};
    constexpr PortInfo kOutputs[] = {{"signal", kSignalBlockId, false, {}}};
    // Every domain binds its waveform (dechirped FMCW its ramp laws). The
    // antennas are bound only for the direct path.
    constexpr ModelSlotInfo kSlots[] = {{"waveform", "IWaveform", 1, 0, 0},
                                        {"timeline", "ITimeline", 1, 0, 0},
                                        {"tx_pattern", "IAntennaPattern", 1, 0, 0, true},
                                        {"rx_pattern", "IAntennaPattern", 1, 0, 0, true}};
    constexpr StageInfo kMetadata{"curf.simulation.stage.synthesize",
                                  kInputs,
                                  7,
                                  kOutputs,
                                  1,
                                  kSlots,
                                  4,
                                  kGraphCapturable,
                                  {},
                                  ReusePolicy::gpu_complete};

    // The direct path's antennas: both bound exactly when the params enable
    // the direct path, and scalar, since the direct leg uses the co-polar H.
    Status direct_antennas(const ModelBindings& bindings,
                           bool direct_path,
                           const IAntennaPattern*& tx,
                           const IAntennaPattern*& rx) noexcept {
      tx = dynamic_cast<const IAntennaPattern*>(bindings.at(2));
      rx = dynamic_cast<const IAntennaPattern*>(bindings.at(3));
      if (!direct_path)
        return bindings.at(2) || bindings.at(3)
                   ? invalid("synthesis binds tx_pattern and rx_pattern only for the direct path")
                   : success();
      if (!tx || !rx) return invalid("the direct path needs tx_pattern and rx_pattern antennas");
      if ((tx->capabilities() | rx->capabilities()) & kAntennaPolarized)
        return unsupported("the direct path needs scalar tx_pattern and rx_pattern antennas");
      return success();
    }

    // The engine for `params` in the timeline's domain.
    Status make_engine(const Params& params,
                       Domain domain,
                       std::optional<Synthesizer>& out) noexcept {
      return guarded_setup([&] { out.emplace(params, domain); });
    }

    // Checks the block's work against the limits: the propagation paths over all carriers
    // (geometry) plus, when the direct path is enabled, its work once per output.
    Status check_block_work(const Synthesizer& engine,
                            const PulseBlock& pulse,
                            const SignalBlockHeader& header,
                            const ExecCtx& context,
                            std::int64_t geometry) noexcept {
      if (engine.direct_path) {
        std::int64_t direct_sources = 0, direct_paths = 0, direct_bytes = 0;
        const Status status =
            engine.direct_work(pulse, header.n_samp, direct_sources, direct_paths, direct_bytes);
        if (!is_ok(status)) return status;
        // The direct path adds its work once per output, not once per
        // carrier input. Check the overflow-safe sum before any output work.
        const auto add = [](std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
          if (a > INT64_MAX - b) return false;
          out = a + b;
          return true;
        };
        const auto channels = static_cast<std::int64_t>(header.n_ch);
        const auto sample_bytes = static_cast<std::int64_t>(sizeof(c64));
        std::int64_t carrier_work = 0, path_work = 0, byte_work = 0;
        if (geometry > INT64_MAX / channels || geometry * channels > INT64_MAX / sample_bytes ||
            !add(geometry, direct_sources, carrier_work) ||
            !add(geometry, direct_paths, path_work) ||
            !add(geometry * channels * sample_bytes, direct_bytes, byte_work))
          return failure(StatusCode::work_limit, "combined direct PD work overflows int64");
        if (context.limits)
          return check_work_limits(*context.limits, carrier_work, path_work, byte_work);
      } else if (context.limits) {
        return check_work_limits(*context.limits,
                                 geometry,
                                 geometry,
                                 geometry * header.n_ch * static_cast<std::int64_t>(sizeof(c64)));
      }
      return success();
    }

    constexpr char kHistoryMessage[] =
        "PD look-back must cover propagation delay and full pulse duration";

    // Borrows Pipeline-owned models; owns its engine, the direct path's
    // scratch, the large-batch scratch, and the PD history check's per-source
    // device spheres and mapped pinned fault word. The output tensor is a
    // runtime lease.
    class Synthesize final : public IStage,
                             public StagePlanning,
                             public IStageCapacity,
                             public IStageDrainStatus,
                             public ICollectionStart,
                             public IParamUpdateStage {
      std::optional<Synthesizer> engine_;
      const ITimeline* timeline_ = nullptr;
      TimelineDescription timing_{};
      const IAntennaPattern* tx_ = nullptr;
      const IAntennaPattern* rx_ = nullptr;
      DirectLink direct_;
      // The history check's device spheres [sources, 4] and its fault word: a
      // planned host_pinned word the kernel stores into through its device
      // address (no copy node, so the block stays graph-capturable).
      Tensor history_bounds_, history_fault_;
      unsigned* fault_host_ = nullptr;
      unsigned* fault_device_ = nullptr;
      SignalBlock signal_{};
      FieldCapacity signal_capacity_{};
      SignalDescription description_{};
      MechanismList mechanisms_{};  // behind `signal`, published with the description
      // windows_: the pulse input's window capacity, which sizes the history
      // recurrence's scratch (PD history blocks are not planned).
      std::int64_t channels_ = 64, transmissions_ = 0, carriers_ = 0, windows_ = 0;
      std::int64_t row_slots_ = 64;  // channel slots of the rows and partials
      // The large-batch scratch per window, sized from the largest carrier
      // input, the channel count and the timeline's sample count.
      std::size_t row_words_ = 0, partial_values_ = 0, bin_words_ = 0;
      // The planned allocation row of the carrier sort's storage, if any.
      std::optional<std::size_t> sort_allocation_;
      Tensor rows_, partials_, bins_, sort_temp_;
      bool configured_ = false, prepared_ = false;

     public:
      StageInfo info() const noexcept override { return kMetadata; }

      // The signal is c64[channel, window, sample]: channels and windows come
      // from the pulse input, samples from the timeline in every domain. Its
      // description is noise-free sqrt(W); the time domains state their sample
      // rate 1 / axis step, FD its noise bandwidth
      // K / E, with E the waveform energy in seconds, and physical FD its
      // Fourier scale and noise interval. The waveform form must suit the
      // domain: no ideal FD in fast time, no Gaussian in FD (no spectrum), an
      // FMCW form exactly when dechirped. A sampled form works in fast time
      // and, through the waveform's spectrum(), in physical FD. The params
      // are checked against the timeline's domain here.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* outputs,
                               std::size_t output_count) noexcept override {
        const PortCapacity* pulse = query.input(0);
        const TensorSpec* channels = pulse ? pulse->field(offsetof(PulseBlock, channels)) : nullptr;
        const TensorSpec* windows =
            pulse ? pulse->field(offsetof(PulseBlock, windows.RcvTime)) : nullptr;
        const TensorSpec* sources =
            pulse ? pulse->field(offsetof(PulseBlock, tx.transmission_id)) : nullptr;
        const auto* waveform = dynamic_cast<const IWaveform*>(query.models.at(0));
        const auto* timeline = dynamic_cast<const ITimeline*>(query.models.at(1));
        if (output_count != 1 || !channels || !windows || !sources || !timeline || !waveform ||
            !query.params)
          return invalid("synthesis needs a pulse input capacity, a waveform and a timeline");
        channels_ = channels->shape[0];
        transmissions_ = sources->shape[0];
        windows_ = windows->shape[0];
        // A receive array synthesizes one element per launch, so its rows and
        // partials hold one channel slot.
        row_slots_ = pulse->field(offsetof(PulseBlock, device.rx_phase_center)) ? 1 : channels_;

        TimelineDescription timing{};
        Status status = radio::checked_description(*timeline, timing);
        std::optional<Synthesizer> engine;
        if (is_ok(status)) status = make_engine(*query.params, timing.domain, engine);
        const IAntennaPattern* tx = nullptr;
        const IAntennaPattern* rx = nullptr;
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): make_engine success emplaces it.
        if (is_ok(status)) status = direct_antennas(query.models, engine->direct_path, tx, rx);
        if (!is_ok(status)) return status;
        SignalDescription description{};
        description.domain = timing.domain;
        description.geometry = timing.geometry;
        WaveformForm form{};
        status = waveform_form(*waveform, false, form);
        if (!is_ok(status)) return status;
        if ((description.domain == Domain::fast_time && form.family == WaveformFamily::ideal_fd) ||
            (description.domain == Domain::fd_stepped && form.family == WaveformFamily::gaussian) ||
            ((description.domain == Domain::dechirped) != (form.family == WaveformFamily::fmcw)))
          return unsupported("the waveform form cannot be synthesized in this signal domain");
        if (description.domain != Domain::fd_stepped) {
          description.sample_rate_hz = 1 / timing.axis_step;
          if (!std::isfinite(description.sample_rate_hz) || description.sample_rate_hz <= 0)
            return invalid("time-domain synthesis needs a finite positive sample rate");
        } else {
          const double energy = form.energy_s;
          description.noise_bandwidth_hz = static_cast<double>(timing.sample_count) / energy;
          if (!std::isfinite(energy) || energy <= 0 ||
              !std::isfinite(description.noise_bandwidth_hz) || description.noise_bandwidth_hz <= 0)
            return invalid("FD synthesis needs a finite positive waveform energy");
          if (form.family != WaveformFamily::ideal_fd) {
            status = fd_scales(timing,
                               energy,
                               description.fd_fourier_scale_s,
                               description.fd_noise_interval_s);
            if (!is_ok(status)) return status;
          }
        }
        // Summed signal inputs must be noise-free sqrt(W) streams of this domain.
        for (std::size_t port = 5; port < 7; ++port) {
          const PortCapacity* input = query.input(port);
          const SignalDescription* added = input ? input->signal : nullptr;
          if (added &&
              (added->domain != description.domain || added->unit != SampleUnit::sqrt_w ||
               added->dtype != DType::c64 || added->noise_power != 0 || !added->complex_linear ||
               !added->dc_free || added->gate_enabled || added->blank_count))
            return unsupported("synthesis sums only noise-free sqrt(W) signals of its domain");
        }
        // The large-batch scratch is sized for the largest carrier input.
        std::int64_t carriers = 0;
        for (std::size_t port = 1; port < 5; ++port) {
          if (!query.input(port)) continue;
          std::int64_t rows = 0, count = 0;
          status = carrier_extent(query, port, rows, count);
          if (!is_ok(status)) return status;
          carriers = std::max(carriers, count);
        }
        carriers_ = carriers;
        description_ = description;
        // The signal holds what every carrier and summed signal input holds,
        // and the direct path when synthesis adds it.
        mechanisms_ = {};
        for (std::size_t port = 1; port < 7; ++port) {
          const PortCapacity* input = query.input(port);
          if (!input) continue;
          if (input->mechanisms)
            merge_mechanisms(mechanisms_, *input->mechanisms);
          else
            mechanisms_.complete = false;
        }
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): make_engine success emplaces it.
        if (engine->direct_path) add_mechanism(mechanisms_, "direct_path");

        signal_capacity_ = {
            offsetof(SignalBlock, data),
            tensor_spec(DType::c64,
                        Device::cuda,
                        {channels->shape[0], windows->shape[0], timing.sample_count})};
        outputs[0] = port_capacity(&signal_capacity_, 1);
        outputs[0].signal = &description_;
        outputs[0].mechanisms = &mechanisms_;
        return success();
      }

      // Build the engine for the timeline's domain and bind the timeline and
      // waveform to it. The output window axis scales with the block size,
      // the direct path's scratch with the transmission count; the physical
      // FD tables are fixed.
      Status configure(const Params& params, const ModelBindings& bindings) noexcept override {
        if (configured_) return invalid("synthesis is already configured");

        const auto* waveform = dynamic_cast<const IWaveform*>(bindings.at(0));
        timeline_ = dynamic_cast<const ITimeline*>(bindings.at(1));
        if (!waveform || !timeline_) return invalid("synthesis model bindings differ");
        Status checked = radio::checked_description(*timeline_, timing_);
        if (is_ok(checked)) checked = make_engine(params, timing_.domain, engine_);
        // make_engine success emplaces engine_, and every use below follows it.
        // NOLINTBEGIN(bugprone-unchecked-optional-access)
        if (is_ok(checked)) checked = direct_antennas(bindings, engine_->direct_path, tx_, rx_);
        if (is_ok(checked)) checked = engine_->bind_timeline(*timeline_);
        if (is_ok(checked)) checked = engine_->bind_waveform(*waveform);
        if (!is_ok(checked)) return checked;

        plan_model_contexts_ = true;
        plan_axis(0, 0, 1, 1);
        try {
          for (const std::size_t bytes : engine_->fd_table_bytes())
            if (bytes) plan_private(Device::cuda, bytes, 0);
          // A batch that forms rows without echo history (a fast-time batch
          // that sums by recurrence from kTdRecurrenceCarriers, others from
          // kLargeBatchCarriers) gets per-window carrier rows, and a
          // recurrence its partial sums (fast time only for the carrier
          // groups its largest batch can fill); with echo history, only one
          // that sums by recurrence once per look-back source
          // (history_passes), which also keeps the FP64 sum of its passes
          // after the partials.
          if (!timing_.ddm_transmitters && engine_->forms_rows(carriers_) &&
              (!engine_->receive_history() || engine_->history_passes() > 0)) {
            const auto channels = static_cast<std::size_t>(row_slots_);
            const auto samples = static_cast<std::size_t>(timing_.sample_count);
            row_words_ = SynthesisScratch::row_words(static_cast<std::size_t>(carriers_), channels);
            if (engine_->sums_by_recurrence())
              partial_values_ =
                  SynthesisScratch::partial_values(
                      samples,
                      channels,
                      engine_->recurrence_groups(static_cast<std::size_t>(carriers_))) +
                  (engine_->receive_history() ? SynthesisScratch::history_values(samples, channels)
                                              : 0);
            // NOLINTEND(bugprone-unchecked-optional-access)
            plan_private_windows(Device::cuda, 0, row_words_ * sizeof(double));
            if (partial_values_)
              plan_private_windows(Device::cuda, 0, partial_values_ * sizeof(c128));
            // Fast time also bins its carriers: u32 words per window, and the
            // radix sort's storage. The sort storage is not proportional to
            // the window count (a small sort needs none, a larger one does),
            // so it is one fixed row sized for the largest block. The sort
            // query is a CUDA call, so discover fills in the row; configure
            // stays on the host.
            if (partial_values_ && timing_.domain == Domain::fast_time) {
              const auto carriers = static_cast<std::size_t>(carriers_);
              bin_words_ =
                  SynthesisScratch::bin_words(carriers,
                                              static_cast<std::size_t>(timing_.sample_count));
              plan_private_windows(Device::cuda, 0, bin_words_ * sizeof(std::uint32_t));
              sort_allocation_ = plan_allocation_count_;
              plan_private(Device::cuda, 0, 0);
            }
          }
          if (tx_)
            for (const std::size_t bytes :
                 DirectLink::bytes_per_transmission(static_cast<std::size_t>(channels_)))
              plan_private(Device::cuda, 0, bytes);
          if (history_check()) {
            plan_private(Device::cuda, 0, HistoryCheckScratch::kBytesPerSource);
            plan_private(Device::host_pinned, sizeof(unsigned), 0);
          }
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "synthesis planning allocation failed");
        }
        configured_ = true;
        return success();
      }

      // A re-arm replaces the cached descriptions (with the carrier and transmit loss of a
      // timeline whose parameters it replaced; each transmission's carrier and power arrive in
      // the block's transmit rows). Synthesis keeps no echo
      // history between blocks (each block re-reads the transmit history), so
      // the next dwell hears only its own transmissions, as a fresh run does.
      // Physical-FD weights are refilled on the next block from the current
      // waveform (it may have new chips); at quiescence no work reads them.
      // Today the timeline refuses to restart stepped FD, so this is latent.
      // A re-arm that replaced an antenna's parameters (IParamUpdate) has applied them
      // before this check: the direct path still needs scalar patterns. One that replaced
      // the waveform's parameters has too: the engine takes the new form (support, energy,
      // law) at the apply, after the checks of Synthesizer::next_form. With receive history,
      // a large batch sums by recurrence (once per look-back source) only with the scratch
      // planned at configure, which exists only when the pass count (history_passes, which
      // the support origin and the PRI set) was above 0 there; without it the engine keeps
      // the direct sum. A collection whose pass count, from its own timeline description and
      // the new form, is above 0 without that scratch would sum directly where a pipeline
      // composed for it sums by recurrence, so it is refused; a count that drops to 0 keeps
      // the direct sum, as a composed pipeline does, and is accepted.
      Status check_collection_start(const CollectionStart& start) const noexcept override {
        if (!engine_) return invalid("synthesis is not configured");
        if (tx_ != nullptr && rx_ != nullptr &&
            ((tx_->capabilities() | rx_->capabilities()) & kAntennaPolarized) != 0)
          return unsupported("the direct path needs scalar tx_pattern and rx_pattern antennas");
        WaveformForm form{};
        const Status status = engine_->next_form(form);
        if (!is_ok(status)) return status;
        if (carriers_ >= kLargeBatchCarriers && partial_values_ == 0 &&
            engine_->history_passes(form, start.timeline) > 0)
          return unsupported(
              "synthesis's look-back scratch is planned for the waveform support it was "
              "composed with");
        return success();
      }
      Status apply_collection_start(const CollectionStart& start) noexcept override {
        if (!engine_) return invalid("synthesis is not configured");
        WaveformForm form{};
        const Status status = engine_->next_form(form);
        if (!is_ok(status)) return status;
        engine_->form = form;
        timing_ = start.timeline;
        engine_->timing = start.timeline;
        // A re-arm that replaced the timeline's parameters may carry another transmit loss.
        engine_->tx_loss = start.timeline.tx_loss;
        engine_->fd_weights_queued = false;
        return success();
      }

      // Size the carrier sort's storage per window for the planner.
      Status discover(const RunContext& /*run*/) noexcept override {
        if (!sort_allocation_) return success();
        // The storage for the pulse input's window capacity bounds every
        // selected block: the sort's requirement does not decrease with size.
        const std::size_t windows = static_cast<std::size_t>(std::max<std::int64_t>(windows_, 1));
        const std::size_t sort_bytes =
            SynthesisScratch::sort_temp_bytes(windows * static_cast<std::size_t>(carriers_));
        if (sort_bytes == 0)
          return failure(StatusCode::invalid_argument,
                         "synthesis carrier sort storage cannot be sized");
        plan_allocations_[*sort_allocation_].fixed_bytes = sort_bytes;
        return success();
      }

      // Prepare the engine (and its physical-FD tables). With a direct path,
      // size its scratch for the block's transmissions (the history rows
      // included) and channels; with PD history, allocate and clear the
      // look-back check's device scratch and its pinned fault word.
      Status prepare(const RunContext& run) noexcept override {
        if (prepared_ || !engine_ || !timeline_) return invalid("synthesis setup differs");
        Status status = check_run_context(run);
        if (is_ok(status)) status = engine_->prepare(run);
        const auto transmissions =
            static_cast<std::size_t>(selected_shape_ ? selected_transmissions_ : transmissions_);
        if (is_ok(status) && tx_)
          status = direct_.prepare(run, transmissions, static_cast<std::size_t>(channels_));
        // The scratch scales with the planner's selected window count; without
        // a selected shape every batch keeps the direct sum. Echo
        // history that runs without a memory plan holds a chunk of the pulse
        // input's windows instead, as many as fit in kHistoryScratchShare of
        // the device budget (at least one); the engine then sums a block chunk
        // by chunk.
        const bool history_scratch = engine_->receive_history() && windows_ > 0;
        std::int64_t windows = selected_windows_;
        if (is_ok(status) && row_words_ && !selected_shape_ && history_scratch) {
          PoolStats pool{};
          status = prepare_pool_stats(run, Device::cuda, pool);
          const std::size_t per_window =
              row_words_ * sizeof(double) + partial_values_ * sizeof(c128) +
              bin_words_ * sizeof(std::uint32_t) +
              SynthesisScratch::sort_temp_bytes(static_cast<std::size_t>(carriers_));
          const auto share = static_cast<std::size_t>(pool.budget_bytes / kHistoryScratchShare);
          windows = std::clamp<std::int64_t>(
              static_cast<std::int64_t>(per_window ? share / per_window : 0),
              1,
              windows_);
        }
        if (is_ok(status) && row_words_ && (selected_shape_ || history_scratch)) {
          const std::int64_t row_dims[] = {windows * static_cast<std::int64_t>(row_words_)};
          status = prepare_tensor(run, DType::f64, Device::cuda, row_dims, rows_);
          if (is_ok(status) && partial_values_) {
            const std::int64_t partial_dims[] = {windows *
                                                 static_cast<std::int64_t>(partial_values_)};
            status = prepare_tensor(run, DType::c128, Device::cuda, partial_dims, partials_);
          }
          if (is_ok(status) && bin_words_) {
            const std::int64_t bin_dims[] = {windows * static_cast<std::int64_t>(bin_words_)};
            status = prepare_tensor(run, DType::u32, Device::cuda, bin_dims, bins_);
            const std::size_t sort_bytes = SynthesisScratch::sort_temp_bytes(
                static_cast<std::size_t>(windows) * static_cast<std::size_t>(carriers_));
            if (is_ok(status) && sort_bytes == 0)
              status = failure(StatusCode::invalid_argument,
                               "synthesis carrier sort storage cannot be sized");
            const std::int64_t sort_dims[] = {static_cast<std::int64_t>(sort_bytes)};
            if (is_ok(status))
              status = prepare_tensor(run, DType::u8, Device::cuda, sort_dims, sort_temp_);
          }
        }
        if (!is_ok(status)) return status;
        if (history_check()) {
          // The fault word starts clear; it is host memory, so no device work.
          const std::int64_t bound_dims[] = {
              static_cast<std::int64_t>(transmissions * HistoryCheckScratch::kBytesPerSource)};
          const std::int64_t fault_dims[] = {1};
          status = prepare_tensor(run, DType::u8, Device::cuda, bound_dims, history_bounds_);
          if (is_ok(status))
            status =
                prepare_tensor(run, DType::u32, Device::host_pinned, fault_dims, history_fault_);
          TensorView view{};
          AllocationLease lease;
          if (is_ok(status)) status = history_fault_.dense_view(view, lease);
          void* device = nullptr;
          if (is_ok(status)) status = cuda_status(cudaHostGetDevicePointer(&device, view.data, 0));
          if (!is_ok(status)) return status;
          fault_host_ = static_cast<unsigned*>(view.data);
          fault_device_ = static_cast<unsigned*>(device);
          __atomic_store_n(fault_host_, 0u, __ATOMIC_RELAXED);
        }
        prepared_ = true;
        return success();
      }

      // Validate every input, the work budget, PD look-back coverage and
      // output aliasing before the first clear, then clear, accumulate and
      // finish on the block stream. After a queued error the runtime must
      // complete the stream before reuse.
      Status execute(BlockContext& ctx, const Inputs& inputs, Outputs& outputs) noexcept override {
        const auto* pulse = input<PulseBlock>(inputs, 0, kPulseBlockId);
        const auto* carrier = input<CarrierBatch>(inputs, 1, kCarrierBatchId);
        if (!prepared_ || !pulse || !carrier) return invalid("synthesis inputs are absent");
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): prepare() requires engine_.
        const Synthesizer& engine = *engine_;
        // A look-back violation found by an earlier block's device check.
        if (history_check() && fault_host_ && __atomic_load_n(fault_host_, __ATOMIC_RELAXED))
          return failure(StatusCode::work_limit, kHistoryMessage);

        std::array<const CarrierBatch*, 4> carriers{carrier};
        std::array<const SignalBlock*, 2> signals{};
        auto present = [&](std::size_t port) noexcept {
          // Distinguish an absent optional input from a present malformed record.
          if (!inputs.data || port >= inputs.count) return false;
          const MessageView& message = inputs.data[port];
          return (message.data != nullptr) || (message.bytes != 0u) ||
                 message.contract != ContractId{};
        };
        for (std::size_t i = 1; i < carriers.size(); ++i) {
          if (!present(i + 1)) continue;
          carriers[i] = input<CarrierBatch>(inputs, i + 1, kCarrierBatchId);
          if (!carriers[i]) return invalid("optional synthesis carrier contract differs");
        }
        for (std::size_t i = 0; i < signals.size(); ++i) {
          if (!present(i + 5)) continue;
          signals[i] = input<SignalBlock>(inputs, i + 5, kSignalBlockId);
          if (!signals[i]) return invalid("optional synthesis signal contract differs");
        }

        // A SignalBlock does not record its FD waveform normalization, so
        // physical FD cannot safely add one to its own spectra.
        if (engine.domain == Domain::fd_stepped && engine.form.family != WaveformFamily::ideal_fd)
          for (const SignalBlock* value : signals)
            if (value)
              return unsupported("physical FD cannot aggregate unreferenced signal inputs");

        // The engine runs on the block's own stream, with no model workspace.
        ExecCtx engine_context = ctx.exec;
        engine_context.workspace = {};
        SignalBlock candidate{};
        Status status =
            engine.preflight_block(*pulse, timing_.sample_count, engine_context, candidate.header);
        if (!is_ok(status)) return status;

        // Count paths over all carrier batches, simultaneous sources and array channels.
        const std::int32_t sources_per_window = engine.receive_history()
                                                    ? pulse->header.tx_count
                                                    : std::max(1, timing_.ddm_transmitters);
        std::int64_t geometry = 0;
        for (const CarrierBatch* value : carriers) {
          if (!value) continue;
          status = engine.preflight_carrier(*pulse, *value, candidate.header, engine_context);
          if (!is_ok(status)) return status;
          geometry += static_cast<std::int64_t>(value->header.n_carriers) *
                      pulse->header.window_count * sources_per_window *
                      (pulse->device.rx_phase_center.rank ? candidate.header.n_ch : 1);
        }

        status = check_block_work(engine, *pulse, candidate.header, engine_context, geometry);
        if (!is_ok(status)) return status;
        for (const SignalBlock* value : signals) {
          if (!value) continue;
          status = engine.preflight_signal(*pulse, *value, candidate.header, engine_context);
          if (!is_ok(status)) return status;
        }

        // Dechirped ramps gate each source to its own support, so only PD
        // history needs this look-back coverage check.
        // The check runs on the device and stores into the mapped fault word,
        // which a later block's execute or drained_status() reports.
        if (history_check()) {
          TensorView view{};
          AllocationLease lease;
          status = history_bounds_.dense_view(view, lease);
          if (is_ok(status)) status = history_bounds_.record_use(engine_context.stream);
          if (is_ok(status)) status = history_fault_.record_use(engine_context.stream);
          if (!is_ok(status)) return status;
          const HistoryCheckScratch scratch{
              static_cast<double*>(view.data),
              fault_device_,
              view.shape[0] / static_cast<std::int64_t>(HistoryCheckScratch::kBytesPerSource)};
          for (const CarrierBatch* value : carriers) {
            if (!value) continue;
            status = engine.check_history(*pulse, *value, scratch, engine_context.stream);
            if (!is_ok(status)) return status;
          }
        }

        status = output(ctx,
                        0,
                        0,
                        DType::c64,
                        Device::cuda,
                        {candidate.header.n_ch, candidate.header.n_win, candidate.header.n_samp},
                        candidate.data);
        if (!is_ok(status)) return status;
        TensorView extra;
        if (is_ok(ctx.output_tensor(0, 1, extra)))
          return invalid("signal capacity has extra fields");
        status = engine.preflight_signal(*pulse, candidate, candidate.header, engine_context);
        if (is_ok(status)) status = disjoint_views(candidate.data, *pulse);
        if (!is_ok(status)) return status;
        for (const CarrierBatch* value : carriers) {
          if (!value) continue;
          status = disjoint_views(candidate.data, *value);
          if (!is_ok(status)) return status;
        }
        for (const SignalBlock* value : signals) {
          if (!value) continue;
          status = disjoint_views(candidate.data, value->data);
          if (!is_ok(status)) return status;
        }

        // Lend the scratch to every sum on the block stream.
        SynthesisScratch scratch{};
        for (auto [tensor, view] : {std::pair{&rows_, &scratch.rows},
                                    std::pair{&partials_, &scratch.partials},
                                    std::pair{&bins_, &scratch.bins},
                                    std::pair{&sort_temp_, &scratch.sort_temp}}) {
          if (!tensor->lease().valid()) continue;
          AllocationLease lease;
          status = tensor->dense_view(*view, lease);
          if (is_ok(status)) status = tensor->record_use(engine_context.stream);
          if (!is_ok(status)) return status;
        }

        // One clear, then ordered sums on the same stream. An empty scene
        // stays zero unless the direct path adds signal.
        status = engine.begin_block(*pulse, candidate, engine_context);
        for (const CarrierBatch* value : carriers) {
          if (!is_ok(status)) return status;
          if (value) status = engine.accumulate(*pulse, *value, candidate, engine_context, scratch);
        }
        for (const SignalBlock* value : signals) {
          if (!is_ok(status)) return status;
          if (value) status = engine.add_signal(*pulse, *value, candidate, engine_context);
        }
        // The optional direct path is added once, after all inputs.
        if (is_ok(status) && tx_) {
          TensorView gain{};
          status = direct_.apply(ctx, *pulse, *tx_, *rx_, engine.intra_pulse_velocity, gain);
          if (is_ok(status)) status = engine.add_direct(*pulse, gain, candidate, engine_context);
        }
        if (is_ok(status)) status = engine.end_block(*pulse, candidate, engine_context);
        if (is_ok(status)) status = engine.record_table_use(ctx.stream());
        if (is_ok(status)) signal_ = candidate;
        return is_ok(status) ? publish(outputs, 0, kSignalBlockId, &signal_, sizeof(signal_))
                             : status;
      }

      // Runtime leases track output use; there is nothing to drain here.
      Status finish(const RunContext& /*run*/) noexcept override { return success(); }

      // Called after every stream has completed and before any finish, so a
      // look-back violation in the last blocks keeps the writers from
      // finalizing a complete run (curf/simulator/runtime/run_outcome.hpp).
      Status drained_status() const noexcept override {
        if (fault_host_ && __atomic_load_n(fault_host_, __ATOMIC_RELAXED))
          return failure(StatusCode::work_limit, kHistoryMessage);
        return success();
      }

     private:
      // Fast-time PD with receive history checks every echo's look-back.
      bool history_check() const noexcept {
        return engine_ && engine_->receive_history() && engine_->domain == Domain::fast_time;
      }
    };
  }  // namespace

  Status register_synthesis_stage(Registry& registry) noexcept {
    return registry.add_stage(
        {kMetadata,
         &synthesis_stage_schema(),
         {nullptr,
          [](void*, const Params&, IStage*& out) noexcept { return create_stage<Synthesize>(out); },
          delete_stage},
         {},
         true,
         // prepare refuses a run context without a scene and phases.
         true});
  }
}  // namespace curf::scene::detail
