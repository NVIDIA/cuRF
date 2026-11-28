// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief test.sparse_map: a test-only range-Doppler map source that publishes
 * only on odd block indices.
 *
 * Each odd block publishes one input-only DetectionMapBlock: a [1, 16, 32] c64
 * map of unit noise with one bright cell, plus fixed MapAxes on its port, so
 * curf.dsp_cfar.cfar and curf.signal_io.detection_writer can consume it. Even blocks
 * publish nothing. With `geometry: bistatic` the port carries bistatic axes
 * (range sum and range-rate sum) with other spacings, for the map axes tests.
 */
#include <cstddef>
#include <cstdint>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <string_view>

#include "curf_plugin_build.hpp"

namespace {
  using namespace curf;

  constexpr std::int64_t kDopplerBins = 16, kRangeBins = 32;

  // Unit magnitude everywhere except one bright cell at range bin 16 and
  // Doppler bin 6 + block_index % 4, clear of the CFAR window edges.
  __global__ void fill_map(float2* map, std::int64_t block_index) {
    const std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x;
    if (i >= kDopplerBins * kRangeBins) return;
    const std::int64_t bright = (6 + block_index % 4) * kRangeBins + kRangeBins / 2;
    map[i] = i == bright ? float2{1000.0f, 0.0f} : float2{1.0f, 0.0f};
  }

  constexpr Params kGeometryValues[] = {{ParamKind::string, {.string = {"monostatic", 10}}},
                                        {ParamKind::string, {.string = {"bistatic", 8}}}};
  constexpr ParamSchema kGeometrySchema{.type = ParamType::string,
                                        .enum_values = kGeometryValues,
                                        .enum_count = 2};
  constexpr ParamField kFields[] = {{.name = {"geometry", 8}, .schema = &kGeometrySchema}};
  constexpr ParamSchema kSchema{.type = ParamType::object,
                                .description = {"Odd-block test map source", 25},
                                .fields = kFields,
                                .field_count = 1};

  // The port's axes: monostatic axes, or bistatic axes the map axes
  // tests check bit for bit (tests/map_axes/cluster_axes.cpp).
  constexpr MapAxes
      kMonostaticAxes{0.0, 1.5, 100.0, 0.5, kDopplerBins / 2, LinkGeometry::monostatic, {}};
  constexpr MapAxes
      kBistaticAxes{3.0, 3.0, 100.0, -1.0, kDopplerBins / 2, LinkGeometry::bistatic, {}};

  bool bistatic(const Params& params) noexcept {
    if (params.kind != ParamKind::object) return false;
    for (std::size_t i = 0; i < params.value.object.size; ++i) {
      const ParamEntry& entry = params.value.object.data[i];
      if (std::string_view(entry.name.data, entry.name.size) == "geometry" &&
          entry.value.kind == ParamKind::string)
        return std::string_view(entry.value.value.string.data, entry.value.value.string.size) ==
               "bistatic";
    }
    return false;
  }
  constexpr PortInfo kOutputs[] = {{"frame_out", kDetectionMapBlockId, false, {}}};
  constexpr StageInfo kMetadata{"test.sparse_map",
                                nullptr,
                                0,
                                kOutputs,
                                1,
                                nullptr,
                                0,
                                0,
                                {},
                                ReusePolicy::gpu_complete};

  class SparseMap final : public IStage, public IStageCapacity {
    FieldCapacity field_{offsetof(DetectionMapBlock, rdmap),
                         {DType::c64, Device::cuda, 3, {1, kDopplerBins, kRangeBins}}};
    MapAxes axes_ = kMonostaticAxes;

   public:
    explicit SparseMap(const Params& params) noexcept
        : axes_(bistatic(params) ? kBistaticAxes : kMonostaticAxes) {}
    StageInfo info() const noexcept override { return kMetadata; }
    Status output_capacities(const CapacityQuery&,
                             PortCapacity* ports,
                             std::size_t count) noexcept override {
      if (count != 1) return failure(StatusCode::invalid_argument, "sparse map has one output");
      ports[0] = {true, &field_, 1, nullptr, &axes_};
      return success();
    }
    Status configure(const Params&, const ModelBindings& models) noexcept override {
      return models.count ? failure(StatusCode::invalid_argument, "sparse map has no models")
                          : success();
    }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status execute(BlockContext& context, const Inputs&, Outputs& result) noexcept override {
      if (!context.header) return failure(StatusCode::invalid_argument, "no block header");
      if (context.header->block_index % 2 == 0) return success();
      DetectionMapBlock map{};
      map.header = *context.header;
      map.header.contract = kDetectionMapBlockId;
      map.header.presence = 0;
      map.policy = DetectionMapPolicy::inclusive;
      map.tnow = double(context.header->block_index);
      Status status = context.output_tensor(0, 0, map.rdmap);
      if (!is_ok(status)) return status;
      status = validate(map);
      if (!is_ok(status)) return status;
      constexpr int threads = 256;
      fill_map<<<(kDopplerBins * kRangeBins + threads - 1) / threads,
                 threads,
                 0,
                 context.stream()>>>(static_cast<float2*>(map.rdmap.data),
                                     context.header->block_index);
      status = cuda_status(cudaGetLastError());
      if (!is_ok(status)) return status;
      return result.publish(0, kDetectionMapBlockId, &map, sizeof(map));
    }
    Status finish(const RunContext&) noexcept override { return success(); }
  };

  Status register_types(Registry& registry) noexcept {
    return registry.add_stage({kMetadata,
                               &kSchema,
                               {nullptr,
                                [](void*, const Params& params, IStage*& out) noexcept {
                                  return create_stage<SparseMap>(out, params);
                                },
                                delete_stage},
                               {},
                               true});
  }
}  // namespace

CURF_DEFINE_PLUGIN(register_types)
