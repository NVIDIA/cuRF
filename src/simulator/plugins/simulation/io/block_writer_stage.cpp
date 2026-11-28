// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host stage that writes each block's records to a raw directory.
 *
 * curf.simulation.io.block_writer checks that the pulse, optional carrier, signal,
 * optional truth and optional raster records belong to one block, collects the radio
 * metadata, the signal description and the mechanisms behind the signal and the
 * carriers, and hands everything to its RawWriter (raw_writer.cpp). Without a
 * carrier input the run directory holds no carrier records. With the optional SAR reference bound
 * it also checks the image against the sealed reference and, for TD, passes the image's pinned
 * history snapshot along.
 */
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/run_outcome.hpp>
#include <memory>
#include <new>
#include <vector>

#include "common/stage_planning.hpp"
#include "io/raw_writer.hpp"

namespace curf::scene::detail {
  namespace {
    using namespace processing;

    constexpr ParamSchema kStringSchema{
        .type = ParamType::string,
        .description =
            param_string("Absolute fresh output directory; missing parents are created and its "
                         "final leaf must be absent.")};
    constexpr ParamSchema kFileLimitSchema =
        integer_schema(1, 67108864, "Maximum byte count of one raw payload file.");
    constexpr ParamSchema kMetadataLimitSchema =
        integer_schema(1, 262144, "Maximum byte count of bounded writer metadata.");
    constexpr ParamSchema kChunkSchema =
        integer_schema(1, 65536, "Maximum byte count written in one bounded payload I/O chunk.");
    constexpr Params kFalseOnly[] = {boolean_value(false)};
    constexpr ParamSchema kOverwriteSchema{
        .type = ParamType::boolean,
        .description = param_string("Must be false; preserve every existing output leaf."),
        .enum_values = kFalseOnly,
        .enum_count = 1};
    constexpr ParamField kFields[] = {
        required("output_dir", &kStringSchema),
        optional("file_limit_bytes", &kFileLimitSchema, integer_value(67108864)),
        optional("metadata_limit_bytes", &kMetadataLimitSchema, integer_value(262144)),
        optional("chunk_bytes", &kChunkSchema, integer_value(65536)),
        optional("overwrite", &kOverwriteSchema, boolean_value(false))};
    constexpr ParamSchema kSchema = object_schema(
        kFields,
        "Synchronous physical raw-directory writer with explicit file, metadata and chunk limits.");

    constexpr PortInfo kInputs[] = {{"pulse", kPulseBlockId, false, {}},
                                    {"carrier", kCarrierBatchId, true, {}},
                                    {"signal", kSignalBlockId, false, {}},
                                    {"truth", kTruthRecordId, false, {}},
                                    {"product", kComplexRasterBlockId, true, {}}};
    constexpr PortInfo kInputsWithoutTruth[] = {{"pulse", kPulseBlockId, false, {}},
                                                {"carrier", kCarrierBatchId, true, {}},
                                                {"signal", kSignalBlockId, false, {}},
                                                {"truth", kTruthRecordId, true, {}},
                                                {"product", kComplexRasterBlockId, true, {}}};
    constexpr ModelSlotInfo kSlots[] = {{"waveform", "IWaveform", 1, 0, 0},
                                        {"timeline", "ITimeline", 1, 0, 0},
                                        {"reference", "ISarImageReference", 1, 0, 0, true}};
    constexpr StageInfo kMetadata{"curf.simulation.io.block_writer",
                                  kInputs,
                                  5,
                                  nullptr,
                                  0,
                                  kSlots,
                                  3,
                                  kHostStage | kStatefulAcrossBlocks,
                                  {},
                                  ReusePolicy::gpu_complete};

    // Opens the writer on the first fully checked block, keeps the first
    // failure and closes once. The bound models are owned by the Pipeline.
    class Write final : public IStage,
                        public StagePlanning,
                        public ITruthControl,
                        public IStageCapacity,
                        public IRunFaultObserver {
      std::unique_ptr<RawWriter> writer_;
      std::vector<HostCopyField> host_copies_;
      const IWaveform* waveform_ = nullptr;
      const ITimeline* timeline_ = nullptr;
      IModel* sar_reference_ = nullptr;
      bool sar_ = false;
      WriterExecution execution_{};
      std::uint64_t run_id_ = 0;
      bool configured_ = false, prepared_ = false, opened_ = false, finished_ = false,
           truth_enabled_ = true;
      Status fault_ = success();

      // Keep the first error and abort an open writer transaction.
      Status fail(Status status) noexcept {
        if (is_ok(fault_)) fault_ = status;
        if (opened_) (void)writer_->abort(fault_);
        return fault_;
      }

     public:
      // Disabled truth only makes the truth input optional.
      [[nodiscard]] StageInfo info() const noexcept override {
        StageInfo value = kMetadata;
        if (!truth_enabled_) value.inputs = kInputsWithoutTruth;
        return value;
      }

      // The truth setting is fixed once the stage is configured.
      Status set_truth_enabled(bool enabled) noexcept override {
        if ((configured_ || prepared_) && enabled != truth_enabled_)
          return invalid("write stage truth setting cannot change after configure");
        truth_enabled_ = enabled;
        return success();
      }

      // The writer publishes nothing; it keeps the signal input's description
      // and the mechanisms behind the signal and the carrier input.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* /*outputs*/,
                               std::size_t /*output_count*/) noexcept override {
        const PortCapacity* carrier = query.input(1);
        const PortCapacity* signal = query.input(2);
        execution_.signal_described = (signal != nullptr) && (signal->signal != nullptr);
        if (execution_.signal_described) execution_.signal = *signal->signal;
        execution_.signal_listed = (signal != nullptr) && (signal->mechanisms != nullptr);
        execution_.signal_mechanisms =
            execution_.signal_listed ? *signal->mechanisms : MechanismList{};
        execution_.carrier_connected = carrier != nullptr;
        execution_.carrier_listed = (carrier != nullptr) && (carrier->mechanisms != nullptr);
        execution_.carrier_mechanisms =
            execution_.carrier_listed ? *carrier->mechanisms : MechanismList{};
        return success();
      }

      // The raw writer reads every tensor of every record on the host, so each
      // CUDA input field gets a pinned host copy.
      Status host_copies(const CapacityQuery& query,
                         const HostCopyField** kFields,
                         std::size_t* field_count) noexcept override {
        try {
          host_copies_.clear();
          for (std::size_t port = 0; port < query.input_count; ++port) {
            const PortCapacity* input = query.input(port);
            if (!input) continue;
            for (std::size_t i = 0; i < input->field_count; ++i)
              if (input->fields[i].tensor.device == Device::cuda)
                host_copies_.push_back({port, input->fields[i].field_offset});
          }
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "write stage host-copy list allocation failed");
        }

        *kFields = host_copies_.data();
        *field_count = host_copies_.size();
        return success();
      }

      // Bind the models and read the output parameters. Opens no files and
      // reads no prepared state. A bound SAR reference selects the SAR checks.
      Status configure(const Params& params, const ModelBindings& bindings) noexcept override {
        if (configured_) return invalid("write stage is already configured");
        waveform_ = dynamic_cast<const IWaveform*>(bindings.at(0));
        const auto* timeline = dynamic_cast<const ITimeline*>(bindings.at(1));
        timeline_ = timeline;
        sar_reference_ = bindings.at(2);
        sar_ = sar_reference_ != nullptr;
        if (!waveform_ || !timeline)
          return unsupported("write stage requires its waveform and timeline");
        if (!execution_.signal_described)
          return invalid("write stage needs a described signal input, e.g. from receive");
        Status status = guarded_setup([&] {
          writer_ = std::make_unique<RawWriter>(params, truth_enabled_);
          plan_private(Device::host, writer_->host_buffer_bytes(), 0);
        });
        if (!is_ok(status)) return status;

        std::shared_ptr<radio::TimelineRows> rows;
        try {
          rows = std::make_shared<radio::TimelineRows>();
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "write stage timeline rows allocation failed");
        }
        status = radio::timeline_rows(*timeline, *rows);
        if (!is_ok(status)) return status;
        execution_.timeline = rows;
        status = writer_source_configure(*waveform_, execution_);
        if (!is_ok(status)) return status;
        if (sar_ && !execution_.physical_fd && execution_.timeline->domain != Domain::fast_time)
          return unsupported("SAR writer requires physical FD or native TD input");
        execution_.truth_enabled = truth_enabled_;
        configured_ = true;
        return success();
      }

      // Prepare the raw writer and copy the scene frame and the (at most
      // eight) clock and phase references.
      Status prepare(const RunContext& run) noexcept override {
        if (!configured_ || prepared_) return invalid("write stage prepare state differs");
        Status status = check_run_context(run);
        if (is_ok(status)) status = writer_->prepare(run);
        if (!is_ok(status)) return status;
        // The SAR reference may seal in a later stage's prepare, so it is first
        // queried in execute.
        execution_.frame = run.scene->frame;
        if (run.phases->clock_count > 8 || run.phases->phase_count > 8)
          return invalid("write stage phase stores exceed bounded metadata");
        execution_.clock_count = run.phases->clock_count;
        execution_.phase_count = run.phases->phase_count;
        std::copy_n(run.phases->clocks, execution_.clock_count, execution_.clocks.begin());
        std::copy_n(run.phases->phases, execution_.phase_count, execution_.phases.begin());
        run_id_ = run.run_id;
        prepared_ = true;
        return success();
      }

      // Check every record's identity (and the SAR reference) before opening
      // the writer and writing the records in order. Any failure aborts the
      // transaction.
      Status execute(BlockContext& ctx,
                     const Inputs& values,
                     Outputs& /*outputs*/) noexcept override {
        if (!is_ok(fault_)) return fault_;
        const auto* pulse = input<PulseBlock>(values, 0, kPulseBlockId);
        const auto* carrier = input<CarrierBatch>(values, 1, kCarrierBatchId);
        const auto* signal = input<SignalBlock>(values, 2, kSignalBlockId);
        const auto* truth = input<TruthRecord>(values, 3, kTruthRecordId);
        const auto* product = input<ComplexRasterBlock>(values, 4, kComplexRasterBlockId);
        if ((truth_enabled_ && !truth) || (!truth_enabled_ && values.at(3)))
          return fail(invalid("write stage truth input differs from the run setting"));
        if ((values.at(1) != nullptr) != execution_.carrier_connected || (values.at(1) && !carrier))
          return fail(invalid("write stage carrier input differs from the composition"));
        if (!prepared_ || finished_ || !ctx.header || !pulse || !signal ||
            !same_acquisition(*ctx.header, pulse->header) || pulse->header.run_id != run_id_ ||
            (truth && !same_acquisition(pulse->header, truth->header)) ||
            (carrier && (carrier->header.block_index !=
                             static_cast<std::uint64_t>(pulse->header.block_index) ||
                         carrier->header.n_tx != pulse->header.tx_count)) ||
            signal->header.block_index != static_cast<std::uint64_t>(pulse->header.block_index) ||
            signal->header.receiver_id != pulse->header.receiver_id ||
            signal->header.n_win != pulse->header.window_count ||
            signal->header.n_samp != execution_.timeline->sample_count ||
            signal->header.domain != execution_.timeline->domain ||
            signal->header.noise_power != execution_.signal.noise_power ||
            signal->header.unit != execution_.signal.unit)
          return fail(invalid("write stage current block or source identity differs"));
        if (values.at(4) && !product)
          return fail(invalid("write stage optional product contract differs"));

        Status status = validate(*pulse, ContractLocation::host_export);
        if (is_ok(status) && carrier) status = validate(*carrier, ContractLocation::host_export);
        if (is_ok(status)) status = validate(*signal, false);
        if (is_ok(status) && truth) status = validate(*truth);
        if (is_ok(status) && product) {
          status = validate(*product, ContractLocation::host_export);
          if (is_ok(status) &&
              (!same_acquisition(pulse->header, product->header) ||
               !processing::identical_signal(product->source_signal, signal->header) ||
               product->collection_id != execution_.timeline->collection_id))
            status = invalid("write stage product source or collection identity differs");
        }
        if (!is_ok(status)) return fail(status);

        SarImageReferenceProfile sar_profile{};
        SarTdSnapshot td_snapshot{};
        if (sar_) {
          if (!product || product->kind != RasterKind::sar_image)
            return fail(invalid("SAR writer requires its image product"));
          status = match_sar_reference(*sar_reference_, *timeline_, execution_.signal);
          if (is_ok(status))
            status = scene::sar_image_reference_profile(*sar_reference_, sar_profile);
          if (is_ok(status) && (sar_profile.run_id != run_id_ ||
                                product->processing.sum_scale != sar_profile.sum_scale ||
                                signal->header.noise_power != sar_profile.output_noise_power_w))
            status = invalid("SAR writer image reference/receiver quantity differs");
          // A valid raster may still describe another, shorter collection;
          // reject it before the raw writer compares the full reference arrays.
          const radio::TimelineRows& timing = *sar_profile.signal.timeline;
          if (is_ok(status) &&
              (product->collection_id != timing.collection_id ||
               product->collection_epoch.gps_ns != timing.collection_epoch.gps_ns ||
               product->collection_first_window != timing.first_window ||
               product->collection_windows != timing.planned_windows ||
               product->source_signal.domain != timing.domain ||
               product->source_signal.n_samp != timing.sample_count ||
               product->source_signal.axis0 != timing.axis0 ||
               product->source_signal.axis_step != timing.axis_step ||
               product->header.receiver_id != timing.receiver_id ||
               product->tx_phase_ref_id != timing.tx_phase_ref_id ||
               product->rx_phase_ref_id != timing.rx_phase_ref_id))
            status = invalid("SAR writer image collection or sampling identity differs");
          const bool td = sar_profile.input_law == SarReferenceInputLaw::td_sampled_zoh;
          if (is_ok(status) && !td)
            status = processing::shape(product->window_x,
                                       DType::f64,
                                       Device::host_pinned,
                                       {timing.sample_count});
          if (is_ok(status) && td) {
            // The raster records the native Ns rectangular time window; the K
            // RF weights stay in the reference. This stage's raster input edge
            // makes the snapshot ready on the host.
            if (product->window_x.rank || product->window_x.data ||
                product->processing.window_x != RasterWindow::rectangular ||
                product->processing.window_length_x != timing.sample_count ||
                product->processing.fft_length_x != sar_profile.td.fft_length ||
                product->processing.fft_scale_x != 1)
              status = invalid("SAR TD writer time-window/FFT metadata differs");
            if (is_ok(status))
              status = sar_td_snapshot(*sar_reference_, pulse->header, td_snapshot);
          }
          if (is_ok(status))
            status = processing::shape(product->window_y,
                                       DType::f64,
                                       Device::host_pinned,
                                       {timing.planned_windows});
          if (!is_ok(status)) return fail(status);
        }

        execution_.rng = ctx.exec.rng;
        status = writer_->set_execution(execution_);
        if (is_ok(status) && sar_) status = writer_->set_sar_reference(sar_profile);
        if (is_ok(status) && sar_ && sar_profile.input_law == SarReferenceInputLaw::td_sampled_zoh)
          status = writer_->set_sar_td_snapshot(pulse->header, td_snapshot);
        if (is_ok(status)) status = writer_->preflight(values);
        if (is_ok(status) && !opened_) {
          status = writer_->open(run_id_);
          if (is_ok(status)) opened_ = true;
        }
        if (is_ok(status)) status = writer_->write(kPulseBlockId, pulse);
        if (is_ok(status) && carrier) status = writer_->write(kCarrierBatchId, carrier);
        if (is_ok(status)) status = writer_->write(kSignalBlockId, signal);
        if (is_ok(status) && truth) status = writer_->write(kTruthRecordId, truth);
        if (is_ok(status) && product) status = writer_->write(kComplexRasterBlockId, product);
        return is_ok(status) ? status : fail(status);
      }

      // A fault elsewhere in the run (an execute error, or one found only after the
      // device work drained) keeps the raw directory from closing as complete.
      void run_faulted(Status fault) noexcept override { (void)fail(fault); }

      // Close at most once; an earlier failure takes priority.
      Status finish(const RunContext& /*run*/) noexcept override {
        if (finished_) return fault_;
        finished_ = true;
        const Status status = prepared_ ? writer_->close() : success();
        if (!is_ok(status)) return fail(status);
        return fault_;
      }
    };
  }  // namespace

  Status register_block_writer(Registry& registry) noexcept {
    return registry.add_stage(
        {kMetadata,
         &kSchema,
         {nullptr,
          [](void*, const Params&, IStage*& out) noexcept { return create_stage<Write>(out); },
          delete_stage},
         {},
         true,
         // prepare refuses a run context without a scene and phases.
         true});
  }
}  // namespace curf::scene::detail
