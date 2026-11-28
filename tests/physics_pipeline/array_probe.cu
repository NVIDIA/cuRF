// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief test.array_probe: a test-only sink that writes a PulseArrayBlock and the axes of
 * the port that feeds it, so the physics tests can read a stage's public array output.
 *
 * At composition the stage records the MapAxes its input port carries (none when the
 * producer publishes none). Each block copies the c64 [channel, pulse, range] tensor to the
 * host and writes it to `<output_dir>/block-<n>-array.c64` (the directory is created). At
 * finish it writes `<output_dir>/axes.json`: the tensor shape and {"range_m": {"start",
 * "step"}}, or {} without axes.
 */
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "curf_plugin_build.hpp"

namespace {
  using namespace curf;

  constexpr ParamSchema kString{.type = ParamType::string};
  constexpr ParamField kFields[] = {
      {.name = {"output_dir", 10}, .schema = &kString, .required = true}};
  constexpr ParamSchema kSchema{.type = ParamType::object,
                                .description = {"Array output probe", 18},
                                .fields = kFields,
                                .field_count = 1};
  constexpr PortInfo kInputs[] = {{"array", kPulseArrayBlockId, false, {}}};
  constexpr StageInfo kMetadata{"test.array_probe",
                                kInputs,
                                1,
                                nullptr,
                                0,
                                nullptr,
                                0,
                                0,
                                {},
                                ReusePolicy::gpu_complete};

  Status refuse(const char* message) noexcept {
    return failure(StatusCode::invalid_argument, message);
  }

  std::string output_dir(const Params& params) {
    if (params.kind != ParamKind::object) return {};
    for (std::size_t i = 0; i < params.value.object.size; ++i) {
      const ParamEntry& entry = params.value.object.data[i];
      if (std::string_view(entry.name.data, entry.name.size) == "output_dir" &&
          entry.value.kind == ParamKind::string)
        return {entry.value.value.string.data, entry.value.value.string.size};
    }
    return {};
  }

  bool write_file(const std::string& path, const void* data, std::size_t bytes) noexcept {
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    const bool written = std::fwrite(data, 1, bytes, file) == bytes;
    return std::fclose(file) == 0 && written;
  }

  class ArrayProbe final : public IStage, public IStageCapacity {
    std::string directory_;
    bool has_axes_ = false;
    MapAxes axes_{};
    std::int64_t shape_[3] = {0, 0, 0};
    std::vector<unsigned char> host_;

   public:
    StageInfo info() const noexcept override { return kMetadata; }

    // Record the input port's axes and tensor shape; the probe has no outputs.
    Status output_capacities(const CapacityQuery& query,
                             PortCapacity*,
                             std::size_t count) noexcept override {
      if (count != 0) return refuse("array probe has no outputs");
      const PortCapacity* input = query.input(0);
      const TensorSpec* data = input ? input->field(offsetof(PulseArrayBlock, data)) : nullptr;
      if (!data || data->dtype != DType::c64 || data->rank != 3)
        return refuse("array probe input must be a c64 rank-3 array");
      for (int axis = 0; axis < 3; ++axis) shape_[axis] = data->shape[axis];
      has_axes_ = input->axes != nullptr;
      if (has_axes_) axes_ = *input->axes;
      return success();
    }

    Status configure(const Params& params, const ModelBindings& models) noexcept override {
      if (models.count) return refuse("array probe has no models");
      try {
        directory_ = output_dir(params);
        if (directory_.empty()) return refuse("array probe needs output_dir");
        std::filesystem::create_directories(directory_);
      } catch (...) {
        return refuse("array probe cannot create output_dir");
      }
      return success();
    }

    Status prepare(const RunContext&) noexcept override { return success(); }

    // Copy the block's array to the host on the block's stream and write it.
    Status execute(BlockContext& context, const Inputs& inputs, Outputs&) noexcept override {
      const MessageView* message = inputs.at(0);
      if (!context.header || !message || !message->data ||
          message->contract != kPulseArrayBlockId || message->bytes != sizeof(PulseArrayBlock))
        return refuse("array probe input differs");
      PulseArrayBlock block;
      std::memcpy(&block, message->data, sizeof(block));
      Status status = validate(block);
      if (!is_ok(status)) return status;
      if (block.data.dtype != DType::c64 || block.data.rank != 3)
        return refuse("array probe input must be a c64 rank-3 array");
      const auto bytes = static_cast<std::size_t>(block.data.shape[0] * block.data.shape[1] *
                                                  block.data.shape[2]) *
                         8;
      try {
        host_.resize(bytes);
      } catch (...) {
        return failure(StatusCode::out_of_memory, "array probe host allocation failed");
      }
      status = cuda_status(cudaMemcpyAsync(host_.data(),
                                           block.data.data,
                                           bytes,
                                           cudaMemcpyDefault,
                                           context.stream()));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(context.stream()));
      if (!is_ok(status)) return status;
      const std::string path =
          directory_ + "/block-" + std::to_string(context.header->block_index) + "-array.c64";
      return write_file(path, host_.data(), bytes) ? success()
                                                   : refuse("array probe cannot write a block");
    }

    // Write the port's axes and the array shape.
    Status finish(const RunContext&) noexcept override {
      if (directory_.empty()) return success();
      char text[512];
      const int length =
          has_axes_ ? std::snprintf(text,
                                    sizeof(text),
                                    "{\"shape\": [%lld, %lld, %lld], \"axes\": {\"range_m\": "
                                    "{\"start\": %.17g, \"step\": %.17g}}}\n",
                                    static_cast<long long>(shape_[0]),
                                    static_cast<long long>(shape_[1]),
                                    static_cast<long long>(shape_[2]),
                                    axes_.range_origin_m,
                                    axes_.range_bin_spacing_m)
                    : std::snprintf(text,
                                    sizeof(text),
                                    "{\"shape\": [%lld, %lld, %lld], \"axes\": {}}\n",
                                    static_cast<long long>(shape_[0]),
                                    static_cast<long long>(shape_[1]),
                                    static_cast<long long>(shape_[2]));
      if (length < 0 || std::size_t(length) >= sizeof(text)) return refuse("array probe axes");
      return write_file(directory_ + "/axes.json", text, std::size_t(length))
                 ? success()
                 : refuse("array probe cannot write its axes");
    }
  };

  Status register_types(Registry& registry) noexcept {
    return registry.add_stage(
        {kMetadata,
         &kSchema,
         {nullptr,
          [](void*, const Params&, IStage*& out) noexcept { return create_stage<ArrayProbe>(out); },
          delete_stage},
         {},
         true});
  }
}  // namespace

CURF_DEFINE_PLUGIN(register_types)
