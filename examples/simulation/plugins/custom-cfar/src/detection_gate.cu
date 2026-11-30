// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief example.detection.gate: clear detections outside a range/Doppler gate.
 *
 * It consumes a complete four-map DetectionMapBlock and republishes it with the
 * same rdmap, power and noise_estimate. rdmap_detects keeps its value for the
 * cells inside the inclusive bin intervals and is zero everywhere else.
 */
#include <cstddef>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>

#include "custom_cfar.hpp"
#include "map_stage_support.hpp"
#include "window_independent_planning.hpp"

namespace example::custom_cfar {
  namespace {
    using namespace curf;

    constexpr PortInfo kInputPorts[] = {{"frame", kDetectionMapBlockId, true, {}}};
    constexpr PortInfo kOutputPorts[] = {{"frame_out", kDetectionMapBlockId, false, {}}};
    constexpr StageInfo kInfo{"example.detection.gate",
                              kInputPorts,
                              std::size(kInputPorts),
                              kOutputPorts,
                              std::size(kOutputPorts),
                              nullptr,
                              0,
                              0,
                              {},
                              ReusePolicy::gpu_complete};

    constexpr ParamSchema kBinSchema{.type = ParamType::integer,
                                     .has_minimum = true,
                                     .minimum = {ParamKind::integer, {.integer = 0}}};
    constexpr ParamField kParamFields[] = {
        {.name = param_string("range_bin_min"), .schema = &kBinSchema, .required = true},
        {.name = param_string("range_bin_max"), .schema = &kBinSchema, .required = true},
        {.name = param_string("doppler_bin_min"), .schema = &kBinSchema, .required = true},
        {.name = param_string("doppler_bin_max"), .schema = &kBinSchema, .required = true}};
    constexpr ParamSchema kParams{
        .type = ParamType::object,
        .description = param_string("Keep detections inside an inclusive range/Doppler bin gate"),
        .fields = kParamFields,
        .field_count = std::size(kParamFields)};

    struct Gate {
      std::int64_t range_min = 0, range_max = 0, doppler_min = 0, doppler_max = 0;
    };

    // One thread per [batch, Doppler, range] cell.
    __global__ void gate_kernel(const float2* rdmap_in,
                                const float* power_in,
                                const float* noise_in,
                                const float* detects_in,
                                float2* rdmap,
                                float* power,
                                float* noise,
                                float* detects,
                                std::int64_t doppler_bins,
                                std::int64_t range_bins,
                                std::int64_t cells,
                                Gate gate) {
      const std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x;
      if (i >= cells) return;
      const std::int64_t r = i % range_bins;
      const std::int64_t d = (i / range_bins) % doppler_bins;
      const bool inside = r >= gate.range_min && r <= gate.range_max && d >= gate.doppler_min &&
                          d <= gate.doppler_max;
      rdmap[i] = rdmap_in[i];
      power[i] = power_in[i];
      noise[i] = noise_in[i];
      detects[i] = inside ? detects_in[i] : 0.0f;
    }

    class DetectionGate final : public IStage,
                                public IStageCapacity,
                                public WindowIndependentPlanning {
      std::array<FieldCapacity, kMapSlotCount> capacity_fields_{};
      MapShape shape_{};
      Gate gate_;
      bool configured_ = false;

      Status launch(const DetectionMapBlock& input,
                    DetectionMapBlock& result,
                    cudaStream_t stream) const noexcept {
        const std::int64_t cells = shape_[0] * shape_[1] * shape_[2];
        if (cells == 0) return success();
        constexpr int kThreads = 128;
        const auto blocks = static_cast<unsigned>((cells + kThreads - 1) / kThreads);
        gate_kernel<<<blocks, kThreads, 0, stream>>>(
            static_cast<const float2*>(input.rdmap.data),
            static_cast<const float*>(input.power.data),
            static_cast<const float*>(input.noise_estimate.data),
            static_cast<const float*>(input.rdmap_detects.data),
            static_cast<float2*>(result.rdmap.data),
            static_cast<float*>(result.power.data),
            static_cast<float*>(result.noise_estimate.data),
            static_cast<float*>(result.rdmap_detects.data),
            shape_[1],
            shape_[2],
            cells,
            gate_);
        return cuda_status(cudaGetLastError());
      }

     public:
      StageInfo info() const noexcept override { return kInfo; }

      // The gate keeps every map and the bins, so capacity is the input's.
      Status output_capacities(const CapacityQuery& query,
                               PortCapacity* ports,
                               std::size_t count) noexcept override {
        const PortCapacity* upstream = query.input(0);
        if (!upstream) return reject("frame is not connected");
        if (count != 1) return reject("the gate has one output port");
        const Status status =
            describe_maps(upstream->field(kMapOffsets[kRdmap]), capacity_fields_, shape_);
        if (!is_ok(status)) return status;
        // The three result maps must be present upstream with matching dtypes.
        for (std::size_t slot = kPower; slot < kMapSlotCount; ++slot) {
          const TensorSpec* spec = upstream->field(kMapOffsets[slot]);
          if (!spec || spec->dtype != DType::f32 || spec->rank != 3)
            return reject("frame needs all four maps");
        }
        ports[0] = {true,
                    capacity_fields_.data(),
                    capacity_fields_.size(),
                    nullptr,
                    upstream->axes};
        return success();
      }

      Status configure(const Params& params, const ModelBindings& models) noexcept override {
        if (models.count) return reject("the gate has no model slots");
        const Status read = guarded_setup([&] {
          gate_.range_min = integer(get(params, "range_bin_min"));
          gate_.range_max = integer(get(params, "range_bin_max"));
          gate_.doppler_min = integer(get(params, "doppler_bin_min"));
          gate_.doppler_max = integer(get(params, "doppler_bin_max"));
        });
        if (!is_ok(read)) return read;
        if (gate_.range_min > gate_.range_max || gate_.doppler_min > gate_.doppler_max)
          return reject("gate minimum exceeds maximum");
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
        if (input.header.presence != kDetectionMapsPresent)
          return reject("the gate needs all four maps");
        if (!is_map(input.rdmap, DType::c64, shape_) || !is_map(input.power, DType::f32, shape_) ||
            !is_map(input.noise_estimate, DType::f32, shape_) ||
            !is_map(input.rdmap_detects, DType::f32, shape_))
          return reject("input maps differ from the composed shape");

        // Everything but the tensor storage is the input's: identity, policy,
        // time and window records.
        DetectionMapBlock result = input;
        status = borrow_output_maps(context, result);
        if (!is_ok(status)) return status;
        status = launch(input, result, context.stream());
        if (!is_ok(status)) return status;
        return outputs.publish(0, kDetectionMapBlockId, &result, sizeof(result));
      }

      Status finish(const RunContext&) noexcept override { return success(); }
    };
  }  // namespace

  Status register_detection_gate(Registry& registry) noexcept {
    return registry.add_stage({kInfo,
                               &kParams,
                               {nullptr,
                                [](void*, const Params&, IStage*& stage) noexcept {
                                  return create_stage<DetectionGate>(stage);
                                },
                                delete_stage},
                               {},
                               true});
  }
}  // namespace example::custom_cfar
