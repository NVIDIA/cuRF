// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host sink that writes each SignalBlock's IQ and metadata to files.
 *
 * Every block becomes a dense little-endian c64[channel, window, sample] file
 * plus one JSON line in frames.jsonl, with header units and axes unchanged.
 * When the input port carries a signal description, the writer also checks
 * each block against it and records its noise power, noise bandwidth, sample
 * rate, quantization step and gate/blank intervals.
 */
#include <cstddef>
#include <curf/contracts/validation.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf/simulator/runtime/run_outcome.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "writer_support.hpp"

namespace curf::io {
  namespace {
    constexpr ParamSchema kPathSchema{.type = ParamType::string};
    constexpr ParamSchema kSizeSchema{.type = ParamType::integer,
                                      .has_minimum = true,
                                      .minimum = integer_value(1)};
    constexpr ParamSchema kFrameSchema{
        .type = ParamType::integer,
        .description = param_string(
            "Largest IQ payload of one block in bytes; at least 1. Absent: the largest block "
            "the input port's capacity allows (67108864, 64 MiB, when the input does not size "
            "its samples)."),
        .has_minimum = true,
        .minimum = integer_value(1)};
    constexpr ParamField kFields[] = {
        {.name = param_string("output_dir"), .schema = &kPathSchema, .required = true},
        {.name = param_string("max_frame_bytes"), .schema = &kFrameSchema},
        {.name = param_string("max_metadata_bytes"),
         .schema = &kSizeSchema,
         .has_default = true,
         .default_value = integer_value(65536)}};
    constexpr ParamSchema kSchema{
        .type = ParamType::object,
        .description = param_string(
            "Fresh-directory SignalBlock writer. Requires runtime host_copies; no "
            "CUDA calls. A described input adds its description and receive controls."),
        .fields = kFields,
        .field_count = std::size(kFields)};
    constexpr PortInfo kInputs[] = {{"signal", kSignalBlockId, false, {}},
                                    {"pulse", kPulseBlockId, true, {}}};
    constexpr ModelSlotInfo kSlots[] = {{"timeline", "ITimeline", 1, 0, 0, true}};
    constexpr StageInfo kInfo{"curf.signal_io.signal_writer",
                              kInputs,
                              std::size(kInputs),
                              nullptr,
                              0,
                              kSlots,
                              std::size(kSlots),
                              kHostStage | kStatefulAcrossBlocks,
                              {},
                              ReusePolicy::block_retired};

    // The writer reads only the IQ samples on the host.
    constexpr HostCopyField kHostFields[] = {{0, offsetof(SignalBlock, data)}};

    // The described signal's blank intervals are owned by the pipeline's models.
    class SignalWriter final : public IStage,
                               public IStagePlanning,
                               public IStageCapacity,
                               public ICollectionStart,
                               public IRunFaultObserver {
      OutputDirectory output_;
      std::size_t maximum_frame_bytes_ = kFallbackFrameBytes;
      // The largest IQ payload the input's port capacity allows, 0 if unknown.
      std::size_t capacity_bytes_ = 0;
      std::size_t maximum_metadata_bytes_ = 65536;
      std::vector<char> row_storage_;
      bool configured_ = false, prepared_ = false, finished_ = false;
      bool described_ = false;
      SignalDescription signal_{};
      DdmCodeDescription ddm_{};
      bool ddm_written_ = false;

     public:
      [[nodiscard]] StageInfo info() const noexcept override { return kInfo; }

      // No outputs; the runtime sizes the host copy from the producer. Keeps
      // the input's signal description when it has one.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* /*outputs*/,
                               std::size_t /*output_count*/) noexcept override {
        const PortCapacity* input = query.input(0);
        described_ = input != nullptr && input->signal != nullptr;
        if (described_) signal_ = *input->signal;
        capacity_bytes_ = frame_capacity_bytes(input, {offsetof(SignalBlock, data)});
        return success();
      }

      Status host_copies(const CapacityQuery& /*query*/,
                         const HostCopyField** fields,
                         std::size_t* field_count) noexcept override {
        *fields = kHostFields;
        *field_count = std::size(kHostFields);
        return success();
      }

      Status discover(const RunContext& /*run*/) noexcept override {
        return configured_ ? success() : invalid("signal writer is not configured");
      }

      // No device workspace or outputs: the runtime owns the host copies.
      Status planning_info(PlanningStageInfo& out) const noexcept override {
        if (!configured_) return invalid("signal writer is not configured");
        out = {};
        return success();
      }

      // Blocks may carry earlier transmissions (a halo) beyond their windows.
      Status select_shape(PlanShape shape) noexcept override {
        return configured_ && shape.windows > 0 && shape.transmissions >= shape.windows
                   ? success()
                   : invalid("signal writer planning shape differs");
      }

      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (configured_ || finished_ || models.count > 1)
          return invalid("signal writer configuration state differs");
        config::Error error{};
        Status status = config::validate_params(kSchema, params, error);
        if (!is_ok(status)) return status;

        if (IModel* binding = models.at(0)) {
          if (!dynamic_cast<const ITimeline*>(binding))
            return invalid("signal writer timeline binding differs");
          if (const auto* timeline = dynamic_cast<const IDdmTimeline*>(binding)) {
            DdmCodeDescription authored{};
            status = timeline->ddm_code(authored);
            if (is_ok(status))
              ddm_ = authored;
            else if (status.code != StatusCode::not_supported)
              return status;
          }
        }
        status = configure_output(output_, params);
        // Without max_frame_bytes the cap is the largest block the input can
        // carry, so a run the plan admits is never refused here.
        maximum_frame_bytes_ = capacity_bytes_ ? capacity_bytes_ : kFallbackFrameBytes;
        if (is_ok(status)) status = byte_limit(params, "max_frame_bytes", maximum_frame_bytes_);
        if (is_ok(status))
          status = byte_limit(params, "max_metadata_bytes", maximum_metadata_bytes_);
        if (!is_ok(status)) return status;

        configured_ = true;
        return success();
      }

      // Reserves the metadata row and creates the output directory.
      Status prepare(const RunContext& /*run*/) noexcept override {
        if (!is_ok(output_.fault())) return output_.fault();
        if (!configured_ || prepared_ || finished_)
          return invalid("signal writer preparation state differs");

        try {
          row_storage_.resize(maximum_metadata_bytes_);
        } catch (...) {
          return output_.fail(
              failure(StatusCode::out_of_memory, "signal metadata allocation failed"));
        }

        const Status status = output_.create();
        if (is_ok(status)) prepared_ = true;
        return status;
      }

      // Validates the host copy (identity, shape, size and any signal
      // description), builds the JSON row within the metadata budget, then writes
      // the IQ file and appends the row.
      Status execute(BlockContext& ctx, const Inputs& in, Outputs& /*outputs*/) noexcept override {
        if (!is_ok(output_.fault())) return output_.fault();
        if (!prepared_ || finished_ || !ctx.header ||
            reinterpret_cast<std::uintptr_t>(ctx.header) % alignof(BlockHeader))
          return output_.fail(invalid("signal writer is not prepared"));
        Status status = validate(*ctx.header, kPulseBlockId);
        if (!is_ok(status)) return output_.fail(status);

        const MessageView* message = in.at(0);
        if (!message || message->bytes != sizeof(SignalBlock) ||
            message->contract.id != kSignalBlockId.id ||
            message->contract.major != kSignalBlockId.major ||
            message->contract.minor != kSignalBlockId.minor)
          return output_.fail(invalid("signal writer input contract differs"));
        if (reinterpret_cast<std::uintptr_t>(message->data) % alignof(SignalBlock))
          return output_.fail(invalid("signal writer input alignment differs"));
        const SignalBlock& signal = *static_cast<const SignalBlock*>(message->data);
        const MessageView* pulse_input = in.at(1);
        const PulseBlock* pulse = nullptr;
        if (pulse_input && pulse_input->data) {
          if (pulse_input->bytes != sizeof(PulseBlock) ||
              pulse_input->contract.id != kPulseBlockId.id ||
              pulse_input->contract.major != kPulseBlockId.major ||
              pulse_input->contract.minor != kPulseBlockId.minor ||
              reinterpret_cast<std::uintptr_t>(pulse_input->data) % alignof(PulseBlock))
            return output_.fail(invalid("signal writer pulse input contract differs"));
          pulse = static_cast<const PulseBlock*>(pulse_input->data);
          status = validate(*pulse);
          if (!is_ok(status)) return output_.fail(status);
        }
        const bool ddm = ddm_.num_tx != 0;
        if (ddm != (pulse && pulse->tx.code_phase_cycles.rank))
          return output_.fail(invalid("DDM signal writer requires its timeline and pulse stream"));
        if (pulse && !same_acquisition(pulse->header, *ctx.header))
          return output_.fail(invalid("signal writer pulse identity differs"));
        if (ddm && !ddm_written_) {
          status = write_ddm_description(output_, ddm_, *pulse, row_storage_);
          if (!is_ok(status)) return status;
          ddm_written_ = true;
        }
        return write_signal_record(output_,
                                   ctx.header,
                                   signal,
                                   maximum_frame_bytes_,
                                   row_storage_,
                                   described_,
                                   signal_,
                                   ddm);
      }

      // After a re-arm, dwell k's files and frames.jsonl go into
      // collection-<c_k>/ under the output directory; dwell 0 is unchanged. A restage (the
      // configured dwell 0 staged again) is refused: dwell 0 stays in the root directory.
      Status check_collection_start(const CollectionStart& start) const noexcept override {
        if (!prepared_ || finished_) return invalid("signal writer is not prepared for re-arm");
        if (start.dwell == 0) return unsupported("signal writer does not support restage");
        return output_.check_collection(start.timeline.collection_id);
      }
      Status apply_collection_start(const CollectionStart& start) noexcept override {
        if (!prepared_ || finished_) return invalid("signal writer is not prepared for re-arm");
        if (start.dwell == 0) return unsupported("signal writer does not support restage");
        const Status status = output_.start_collection(start.timeline.collection_id);
        if (is_ok(status)) ddm_written_ = false;
        return status;
      }

      // Idempotent; returns the first write or close error. No fsync.
      // A faulted or stopped run leaves this directory's manifest incomplete.
      void run_faulted(Status /*fault*/) noexcept override { output_.mark_incomplete(); }

      Status finish(const RunContext& /*run*/) noexcept override {
        if (finished_) return output_.fault();
        finished_ = true;
        return output_.close();
      }
    };
  }  // namespace

  Status register_signal_writer(Registry& registry) noexcept {
    return registry.add_stage({kInfo,
                               &kSchema,
                               {nullptr,
                                [](void*, const Params&, IStage*& out) noexcept {
                                  return create_stage<SignalWriter>(out);
                                },
                                delete_stage},
                               {},
                               true});
  }
}  // namespace curf::io
