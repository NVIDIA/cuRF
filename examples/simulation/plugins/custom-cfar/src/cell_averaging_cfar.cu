// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief example.cfar.cell_averaging: a two-dimensional cell-averaging CFAR stage.
 *
 * It consumes an input-only DetectionMapBlock (presence 0, rdmap only) and
 * publishes a block with all four maps: rdmap (copied), power = |rdmap|^2,
 * noise_estimate (mean power over the training cells) and rdmap_detects
 * (1 where power > alpha * noise_estimate, else 0). Training cells that fall
 * outside the map are left out and the training-cell count N shrinks to match.
 */
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>

#include "custom_cfar.hpp"
#include "map_stage_support.hpp"
#include "window_independent_planning.hpp"

// The override plugin target builds this file again under the shipped stage's name.
#ifndef CUSTOM_CFAR_STAGE_NAME
#define CUSTOM_CFAR_STAGE_NAME "example.cfar.cell_averaging"
#endif

namespace example::custom_cfar {
  namespace {
    using namespace curf;

    // --- Registration data: name, ports and parameters -------------------------
    // The ports match the stage this one replaces, so a flow written for it
    // connects unchanged.
    constexpr PortInfo kInputPorts[] = {{"array_in", kDetectionMapBlockId, true, {}}};
    constexpr PortInfo kOutputPorts[] = {{"frame_out", kDetectionMapBlockId, false, {}}};
    constexpr StageInfo kInfo{CUSTOM_CFAR_STAGE_NAME,
                              kInputPorts,
                              std::size(kInputPorts),
                              kOutputPorts,
                              std::size(kOutputPorts),
                              nullptr,
                              0,
                              0,
                              {},
                              ReusePolicy::gpu_complete};

    // Window extents are small non-negative integers. The false-alarm probability is left
    // unbounded here and checked in configure, to show where a stage checks what its schema
    // does not express (the shipped CFAR stage declares the same range as exclusive bounds).
    constexpr ParamSchema kExtentSchema{.type = ParamType::integer,
                                        .has_minimum = true,
                                        .has_maximum = true,
                                        .minimum = {ParamKind::integer, {.integer = 0}},
                                        .maximum = {ParamKind::integer, {.integer = 1024}}};
    constexpr ParamSchema kProbabilitySchema{.type = ParamType::real};
    constexpr ParamField kParamFields[] = {
        {.name = param_string("doppler_train"), .schema = &kExtentSchema, .required = true},
        {.name = param_string("doppler_guard"), .schema = &kExtentSchema, .required = true},
        {.name = param_string("range_train"), .schema = &kExtentSchema, .required = true},
        {.name = param_string("range_guard"), .schema = &kExtentSchema, .required = true},
        {.name = param_string("fa_prob"), .schema = &kProbabilitySchema, .required = true}};
    constexpr ParamSchema kParams{.type = ParamType::object,
                                  .description = param_string("Cell-averaging CFAR (example)"),
                                  .fields = kParamFields,
                                  .field_count = std::size(kParamFields)};

    // The detector's parameters, passed to the kernel by value.
    struct Options {
      std::int64_t doppler_train = 0, doppler_guard = 0, range_train = 0, range_guard = 0;
      double fa_prob = 0;
    };

    // One thread per [batch, Doppler, range] cell. The training cells are the
    // window (train + guard cells each side) minus the guard block, which also
    // removes the cell itself; cells outside the map are skipped, with no wrap.
    __global__ void cfar_kernel(const float2* in,
                                float2* rdmap,
                                float* power,
                                float* noise,
                                float* detects,
                                std::int64_t doppler_bins,
                                std::int64_t range_bins,
                                std::int64_t cells,
                                Options o) {
      const std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x;
      if (i >= cells) return;
      const std::int64_t r = i % range_bins;
      const std::int64_t d = (i / range_bins) % doppler_bins;
      const std::int64_t plane = i - d * range_bins - r;  // start of this batch's plane
      const float2 center = in[i];
      const float center_power = center.x * center.x + center.y * center.y;

      const std::int64_t dd_max = o.doppler_train + o.doppler_guard;
      const std::int64_t rr_max = o.range_train + o.range_guard;
      double sum = 0;
      std::int64_t used = 0;
      for (std::int64_t dd = -dd_max; dd <= dd_max; ++dd) {
        const std::int64_t dn = d + dd;
        if (dn < 0 || dn >= doppler_bins) continue;
        const bool guard_row = dd >= -o.doppler_guard && dd <= o.doppler_guard;
        for (std::int64_t rr = -rr_max; rr <= rr_max; ++rr) {
          const std::int64_t rn = r + rr;
          if (rn < 0 || rn >= range_bins) continue;
          if (guard_row && rr >= -o.range_guard && rr <= o.range_guard) continue;
          const float2 v = in[plane + dn * range_bins + rn];
          sum += double(v.x) * v.x + double(v.y) * v.y;
          ++used;
        }
      }
      const double mean = used ? sum / double(used) : 0.0;
      // alpha = N * (pfa^(-1/N) - 1), the cell-averaging threshold factor.
      const double alpha = used ? double(used) * expm1(-log(o.fa_prob) / double(used)) : 0.0;
      rdmap[i] = center;
      power[i] = center_power;
      noise[i] = static_cast<float>(mean);
      detects[i] = used && double(center_power) > alpha * mean ? 1.0f : 0.0f;
    }

    class CellAveragingCfar final : public IStage,
                                    public IStageCapacity,
                                    public WindowIndependentPlanning {
      std::array<FieldCapacity, kMapSlotCount> capacity_fields_{};
      MapShape shape_{};
      Options options_;
      bool configured_ = false;

      // Launch the kernel: read `input`, fill the four maps of `result`.
      Status launch(const DetectionMapBlock& input,
                    DetectionMapBlock& result,
                    cudaStream_t stream) const noexcept {
        const std::int64_t cells = shape_[0] * shape_[1] * shape_[2];
        if (cells == 0) return success();
        constexpr int kThreads = 128;
        const auto blocks = static_cast<unsigned>((cells + kThreads - 1) / kThreads);
        cfar_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const float2*>(input.rdmap.data),
            static_cast<float2*>(result.rdmap.data),
            static_cast<float*>(result.power.data),
            static_cast<float*>(result.noise_estimate.data),
            static_cast<float*>(result.rdmap_detects.data),
            shape_[1],
            shape_[2],
            cells,
            options_);
        return cuda_status(cudaGetLastError());
      }

     public:
      StageInfo info() const noexcept override { return kInfo; }

      // The outputs have the input's shape, so capacity follows from the input.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* ports,
                               std::size_t count) noexcept override {
        const PortCapacity* upstream = query.input(0);
        if (!upstream) return reject("array_in is not connected");
        if (count != 1) return reject("the detector has one output port");
        const Status status =
            describe_maps(upstream->field(kMapOffsets[kRdmap]), capacity_fields_, shape_);
        if (!is_ok(status)) return status;
        // Bins are unchanged, so the axes pass through to downstream stages.
        ports[0] = {true,
                    capacity_fields_.data(),
                    capacity_fields_.size(),
                    nullptr,
                    upstream->axes};
        return success();
      }

      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (models.count) return reject("the detector has no model slots");
        if (shape_[0] == 0) return reject("configure needs the input capacity first");
        const Status read = guarded_setup([&] {
          options_.doppler_train = integer(get(params, "doppler_train"));
          options_.doppler_guard = integer(get(params, "doppler_guard"));
          options_.range_train = integer(get(params, "range_train"));
          options_.range_guard = integer(get(params, "range_guard"));
          options_.fa_prob = number(get(params, "fa_prob"));
        });
        if (!is_ok(read)) return read;
        if (!(options_.fa_prob > 0 && options_.fa_prob < 1))
          return reject("fa_prob must be in (0, 1)");
        configured_ = true;
        return success();
      }

      Status prepare(const RunContext&) noexcept override {
        return configured_ ? success() : reject("prepare before configure");
      }

      Status execute(BlockContext& context,
                     const Inputs& inputs,
                     Outputs& outputs) noexcept override {
        if (!configured_ || !context.header || inputs.count != 1)
          return reject("bad execution context");
        const MessageView* message = inputs.at(0);
        if (!message) return success();  // no map this block: publish nothing

        DetectionMapBlock input;
        Status status = read_map_record(*message, input);
        if (!is_ok(status)) return status;
        if (input.header.presence != 0) return reject("input block must carry only rdmap");
        if (!is_map(input.rdmap, DType::c64, shape_))
          return reject("input rdmap differs from the composed shape");

        // The result record: this block's header with the four maps present, the
        // input's time and window records, and the runtime's output tensors.
        DetectionMapBlock result{};
        result.header = *context.header;
        result.header.contract = kDetectionMapBlockId;
        result.header.presence = kDetectionMapsPresent;
        result.policy = DetectionMapPolicy::strict;  // detections are power > threshold
        result.tnow = input.tnow;
        result.doppler_window = input.doppler_window;
        result.range_taper = input.range_taper;
        status = borrow_output_maps(context, result);
        if (!is_ok(status)) return status;
        status = launch(input, result, context.stream());
        if (!is_ok(status)) return status;
        return outputs.publish(0, kDetectionMapBlockId, &result, sizeof(result));
      }

      Status finish(const RunContext&) noexcept override { return success(); }
    };
  }  // namespace

  Status register_cell_averaging_cfar(Registry& registry) noexcept {
    return registry.add_stage({kInfo,
                               &kParams,
                               {nullptr,
                                [](void*, const Params&, IStage*& stage) noexcept {
                                  return create_stage<CellAveragingCfar>(stage);
                                },
                                delete_stage},
                               {},
                               true});
  }
}  // namespace example::custom_cfar
