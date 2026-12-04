// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host sink that writes detection maps and their axes to files.
 *
 * Each DetectionMapBlock ([batch, Doppler, range] c64 RDM plus f32 power,
 * noise estimate and detections) becomes four little-endian raw files and one
 * frames.jsonl record. The axes are the MapAxes its input port carries from
 * the stages that formed the map. The input is optional: a block whose
 * producer published no map writes no files and no row, so its block index is
 * a gap in the records. Bistatic axes (MapAxes::geometry) name the range axis
 * range_sum_m and the velocity axis range_rate_sum_m_s; monostatic axes keep
 * range_m and velocity_mps. A row also records the map's Doppler window and range
 * taper, with their gains, when either differs from the default (a Hamming
 * Doppler window and no range taper), so default rows keep their bytes.
 */
#include <array>
#include <cmath>
#include <cstddef>
#include <curf/contracts/validation.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf/simulator/runtime/run_outcome.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <new>
#include <string>

#include "writer_support.hpp"

namespace curf::io {
  namespace {
    constexpr ParamSchema kPathSchema{.type = ParamType::string};
    constexpr ParamSchema kSize{
        .type = ParamType::integer,
        .description = param_string(
            "Largest frame in bytes, counting the four raw arrays together; at least 1. "
            "Absent: the largest map the input port's capacity allows (67108864, 64 MiB, when "
            "the input does not size its maps)."),
        .has_minimum = true,
        .minimum = integer_value(1)};
    constexpr ParamField kFields[] = {
        {.name = param_string("output_dir"), .schema = &kPathSchema, .required = true},
        {.name = param_string("max_frame_bytes"), .schema = &kSize}};
    constexpr ParamSchema kSchema{
        .type = ParamType::object,
        .description =
            param_string("Fresh-directory detection map writer. The range and Doppler axes come "
                         "from the stages that formed the map."),
        .fields = kFields,
        .field_count = std::size(kFields)};
    constexpr PortInfo kInput[] = {{"frame", kDetectionMapBlockId, true, {}}};
    constexpr StageInfo kInfo{"curf.signal_io.detection_writer",
                              kInput,
                              1,
                              nullptr,
                              0,
                              nullptr,
                              0,
                              kHostStage | kStatefulAcrossBlocks,
                              {},
                              ReusePolicy::block_retired};

    // The writer reads all four maps on the host.
    constexpr HostCopyField kHostFields[] = {{0, offsetof(DetectionMapBlock, rdmap)},
                                             {0, offsetof(DetectionMapBlock, power)},
                                             {0, offsetof(DetectionMapBlock, noise_estimate)},
                                             {0, offsetof(DetectionMapBlock, rdmap_detects)}};

    // One row holds the headers, axes and four file records.
    constexpr std::size_t kRowCapacity = 16384;

    class DetectionWriter final : public IStage,
                                  public IStagePlanning,
                                  public IStageCapacity,
                                  public ICollectionStart,
                                  public IRunFaultObserver {
      OutputDirectory output_;
      std::size_t maximum_bytes_ = kFallbackFrameBytes;
      // The largest map the input's port capacity allows, 0 if unknown.
      std::size_t capacity_bytes_ = 0;
      // The input map's axes, read from its port capacity at composition.
      MapAxes axes_{};
      bool axes_known_ = false;
      std::array<char, kRowCapacity> row_storage_{};
      bool configured_ = false, prepared_ = false, finished_ = false;
      bool shape_selected_ = false;

     public:
      [[nodiscard]] StageInfo info() const noexcept override { return kInfo; }

      // No outputs; the runtime sizes each host copy from the producer. The
      // input map must carry both axes, with the zero-Doppler bin on its
      // Doppler axis.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* /*outputs*/,
                               std::size_t /*output_count*/) noexcept override {
        const PortCapacity* input = query.input(0);
        // The input is optional per block, so composition no longer rejects an
        // unconnected one; say so here.
        if (!input) return invalid("detection writer input frame is not connected");
        // The four maps are published together by CFAR; a bare range-Doppler
        // map (PD range-Doppler, FMCW Doppler FFT) publishes only rdmap.
        if (!input->field(offsetof(DetectionMapBlock, power)) ||
            !input->field(offsetof(DetectionMapBlock, noise_estimate)) ||
            !input->field(offsetof(DetectionMapBlock, rdmap_detects)))
          return invalid(
              "detection writer input carries only the range-Doppler map; the writer needs all "
              "four maps (rdmap, power, noise_estimate, rdmap_detects), which CFAR publishes: "
              "connect frame to a curf.dsp_cfar.cfar output");
        if (!input->axes)
          return invalid(
              "detection writer input has no range axis: the stage that forms the range bins "
              "(PD pulse compression, or the FMCW range FFT with its timeline and waveform "
              "bound) publishes it");
        const MapAxes& axes = *input->axes;
        if (!axes.has_doppler())
          return invalid(
              "detection writer input has no Doppler axis: the Doppler stage publishes it (PD "
              "range-Doppler, or the FMCW Doppler FFT with its timeline and waveform bound and "
              "uniformly spaced selected chirps)");
        if (axes.geometry != LinkGeometry::monostatic && axes.geometry != LinkGeometry::bistatic)
          return invalid("detection writer input axes have an unknown geometry");
        if (!std::isfinite(axes.range_origin_m) || !std::isfinite(axes.range_bin_spacing_m) ||
            axes.range_bin_spacing_m <= 0 || !std::isfinite(axes.doppler_bin_spacing_hz) ||
            axes.doppler_bin_spacing_hz <= 0 || !std::isfinite(axes.velocity_bin_spacing_mps) ||
            axes.velocity_bin_spacing_mps == 0)
          return invalid("detection axis spacing differs");
        const TensorSpec* rdmap = input->field(offsetof(DetectionMapBlock, rdmap));
        if (rdmap && rdmap->rank == 3 && axes.doppler_zero_bin >= rdmap->shape[1])
          return invalid("detection writer zero-Doppler bin is outside the input map");
        axes_ = axes;
        axes_known_ = true;
        capacity_bytes_ = frame_capacity_bytes(input,
                                               {offsetof(DetectionMapBlock, rdmap),
                                                offsetof(DetectionMapBlock, power),
                                                offsetof(DetectionMapBlock, noise_estimate),
                                                offsetof(DetectionMapBlock, rdmap_detects)});
        return success();
      }

      Status host_copies(const CapacityQuery& /*query*/,
                         const HostCopyField** fields,
                         std::size_t* field_count) noexcept override {
        *fields = kHostFields;
        *field_count = std::size(kHostFields);
        return success();
      }

      // max_frame_bytes caps the four raw arrays together; without it, the cap
      // is the largest map the input can carry, so a run the plan admits is
      // never refused here.
      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (configured_ || finished_ || models.count)
          return invalid("detection writer configuration state differs");
        if (!axes_known_) return invalid("detection writer needs its input axes before configure");
        config::Error error{};
        Status status = config::validate_params(kSchema, params, error);
        if (!is_ok(status)) return status;
        status = configure_output(output_, params);
        if (!is_ok(status)) return status;
        maximum_bytes_ = capacity_bytes_ ? capacity_bytes_ : kFallbackFrameBytes;
        status = byte_limit(params, "max_frame_bytes", maximum_bytes_);
        if (!is_ok(status)) return status;

        configured_ = true;
        return success();
      }

      // No pool allocation; the runtime budgets the host input copies.
      Status discover(const RunContext& /*run*/) noexcept override {
        return configured_ && !prepared_ && !finished_ ? success()
                                                       : invalid("writer discovery state differs");
      }

      // The map's producers bound the receive-window count; the writer adds none.
      Status planning_info(PlanningStageInfo& out) const noexcept override {
        if (!configured_) return invalid("writer planning requires configuration");
        out = {};
        return success();
      }

      // Blocks of 1..512 windows, each with at least one transmit row. A frame is
      // one map: a CPI that spans several blocks writes one, on its last block.
      Status select_shape(PlanShape shape) noexcept override {
        if (!configured_ || shape_selected_ || prepared_ || finished_ || shape.windows < 1 ||
            shape.windows > kMaximumBlockWindows || shape.transmissions < shape.windows)
          return invalid("writer planned frame differs");
        shape_selected_ = true;
        return success();
      }

      Status prepare(const RunContext& /*run*/) noexcept override {
        if (!is_ok(output_.fault())) return output_.fault();
        if (!configured_ || prepared_ || finished_)
          return invalid("detection writer preparation state differs");
        const Status status = output_.create();
        if (is_ok(status)) prepared_ = true;
        return status;
      }

      // Validates the host-exported frame (contract, identity, byte budget and
      // finite axes), writes the four raw arrays unchanged (CFAR NaNs
      // included), then appends the JSON row.
      Status execute(BlockContext& ctx, const Inputs& in, Outputs& /*outputs*/) noexcept override {
        if (!is_ok(output_.fault())) return output_.fault();
        if (!prepared_ || finished_ || !ctx.header ||
            reinterpret_cast<std::uintptr_t>(ctx.header) % alignof(BlockHeader) || in.count != 1)
          return output_.fail(invalid("detection writer execution context differs"));
        Status status = validate(*ctx.header, kPulseBlockId);
        if (!is_ok(status)) return output_.fail(status);

        // No map for this block: nothing to write.
        const MessageView* message = in.at(0);
        if (!message) return success();
        if (message->bytes != sizeof(DetectionMapBlock) ||
            message->contract.id != kDetectionMapBlockId.id ||
            message->contract.major != kDetectionMapBlockId.major ||
            message->contract.minor != kDetectionMapBlockId.minor)
          return output_.fail(invalid("detection writer input contract differs"));
        DetectionMapBlock frame;
        std::memcpy(&frame, message->data, sizeof(frame));
        return write_detection_record(output_,
                                      ctx.header,
                                      frame,
                                      axes_,
                                      maximum_bytes_,
                                      row_storage_);
      }

      // After a re-arm, dwell k's files and frames.jsonl go into
      // collection-<c_k>/ under the output directory; dwell 0 is unchanged. A restage (the
      // configured dwell 0 staged again) is refused: dwell 0 stays in the root directory.
      Status check_collection_start(const CollectionStart& start) const noexcept override {
        if (!prepared_ || finished_) return invalid("detection writer is not prepared for re-arm");
        if (start.dwell == 0) return unsupported("detection writer does not support restage");
        return output_.check_collection(start.timeline.collection_id);
      }
      Status apply_collection_start(const CollectionStart& start) noexcept override {
        if (!prepared_ || finished_) return invalid("detection writer is not prepared for re-arm");
        if (start.dwell == 0) return unsupported("detection writer does not support restage");
        return output_.start_collection(start.timeline.collection_id);
      }

      // Idempotent; returns the first write or close error.
      // A faulted or stopped run leaves this directory's manifest incomplete.
      void run_faulted(Status /*fault*/) noexcept override { output_.mark_incomplete(); }

      Status finish(const RunContext& /*run*/) noexcept override {
        if (finished_) return output_.fault();
        finished_ = true;
        return output_.close();
      }
    };
  }  // namespace

  Status register_detection_writer(Registry& registry) noexcept {
    return registry.add_stage({kInfo,
                               &kSchema,
                               {nullptr,
                                [](void*, const Params&, IStage*& out) noexcept {
                                  return create_stage<DetectionWriter>(out);
                                },
                                delete_stage},
                               {},
                               true});
  }
}  // namespace curf::io
