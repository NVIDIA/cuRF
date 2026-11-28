// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <numeric>
#include <string>
#include <vector>

#include "support/dsp_stage_fixture.hpp"

namespace curf::dsp {
  Status register_detection_cluster_types(Registry&) noexcept;
}

namespace {
  using namespace dsp_stage_test;
  using Index = std::int64_t;
  using Cell = std::array<Index, 3>;

  constexpr MapAxes axes{10., .25, 4., -2., 1, LinkGeometry::monostatic, {}};

  Cell bins(Index index, Index width) {
    return {index / (2 * width), index / width % 2, index % width};
  }

  struct Reference {
    std::vector<Index> labels, core;
    Index clusters = 0;
  };

  Reference cluster_reference(const std::vector<Index>& hits,
                              Index width,
                              bool manhattan,
                              bool all_ignored,
                              double batch_extent) {
    Reference result;
    result.labels.assign(hits.size(), -1);
    if (all_ignored) {
      if (hits.size() < 4) return result;
      result.core.resize(hits.size());
      std::iota(result.core.begin(), result.core.end(), 0);
      std::fill(result.labels.begin(), result.labels.end(), 0);
      result.clusters = 1;
      return result;
    }
    const auto near = [&](Index a, Index b) {
      const Cell left = bins(hits[a], width), right = bins(hits[b], width);
      // The simulator scales each coordinate to binary64 before measuring its distance.
      const double dr = std::abs(left[2] / 3. - right[2] / 3.);
      const double dv = std::abs(left[1] / 2. - right[1] / 2.);
      const double db =
          batch_extent > 0 ? std::abs(left[0] / batch_extent - right[0] / batch_extent) : 0.;
      return manhattan ? dr + dv + db <= 1. : db * db + dv * dv + dr * dr <= 1.;
    };
    for (Index row = 0; row < static_cast<Index>(hits.size()); ++row) {
      int count = 0;
      for (Index other = 0; other < static_cast<Index>(hits.size()); ++other)
        count += near(row, other);
      if (count >= 4) result.core.push_back(row);
    }
    // Walk only the core graph. Scan order assigns components by their first
    // core and makes the border rule independent of the traversal order.
    for (Index seed : result.core) {
      if (result.labels[seed] >= 0) continue;
      std::vector<Index> queue{seed};
      result.labels[seed] = result.clusters;
      for (std::size_t i = 0; i < queue.size(); ++i)
        for (Index row : result.core)
          if (result.labels[row] < 0 && near(queue[i], row)) {
            result.labels[row] = result.clusters;
            queue.push_back(row);
          }
      ++result.clusters;
    }
    for (Index row = 0; row < static_cast<Index>(hits.size()); ++row) {
      if (result.labels[row] >= 0) continue;
      for (Index core : result.core)
        if (near(row, core) && (result.labels[row] < 0 || result.labels[core] < result.labels[row]))
          result.labels[row] = result.labels[core];
    }
    return result;
  }

  void verify(const OutputLease& lease,
              const BlockHeader& header,
              const std::vector<Index>& hits,
              Index width,
              bool manhattan,
              bool all_ignored,
              double batch_extent) {
    const auto block = read<DetectionClustersBlock>(lease);
    const auto reference = cluster_reference(hits, width, manhattan, all_ignored, batch_extent);
    expect(same_acquisition(header, block.header) && block.cluster_count == reference.clusters,
           "Cluster count or block identity differs");
    const Index rows = static_cast<Index>(hits.size());
    for (const TensorView* view : {&block.samples,
                                   &block.labels,
                                   &block.weights,
                                   &block.noise_estimate,
                                   &block.phase,
                                   &block.physical_coordinates})
      expect(view->shape[0] == rows, "Cluster row count differs");
    expect(block.core_indices.shape[0] == static_cast<Index>(reference.core.size()),
           "Cluster core count differs");
    const auto* samples = static_cast<const Index*>(block.samples.data);
    const auto* labels = static_cast<const Index*>(block.labels.data);
    const auto* weights = static_cast<const float*>(block.weights.data);
    const auto* noise = static_cast<const float*>(block.noise_estimate.data);
    const auto* phase = static_cast<const float*>(block.phase.data);
    const auto* core = static_cast<const Index*>(block.core_indices.data);
    const auto* physical = static_cast<const double*>(block.physical_coordinates.data);
    for (std::size_t i = 0; i < reference.core.size(); ++i)
      expect(core[i] == reference.core[i], "Cluster core row differs");
    for (Index i = 0; i < rows; ++i) {
      const Cell cell = bins(hits[i], width);
      if (!std::equal(cell.begin(), cell.end(), samples + 3 * i) ||
          labels[i] != reference.labels[i]) {
        throw std::runtime_error("Cluster frame " + std::to_string(header.block_index) + " row " +
                                 std::to_string(i) + " hit " + std::to_string(hits[i]) + " label " +
                                 std::to_string(labels[i]) + " expected " +
                                 std::to_string(reference.labels[i]) +
                                 (manhattan ? " (Manhattan)" : " (Euclidean)"));
      }
      expect(weights[i] == float(1 + hits[i] % 8) && noise[i] == 2.f &&
                 std::abs(phase[i] - std::atan2(4.f, 3.f)) < 2e-7f,
             "Cluster gathered attributes differ");
      expect(physical[3 * i] == axes.range_origin_m + .25 * cell[2] &&
                 physical[3 * i + 1] == 4. * (cell[1] - 1) &&
                 physical[3 * i + 2] == -2. * (cell[1] - 1),
             "Cluster physical coordinates differ");
    }
  }

  void exercise(bool manhattan, bool dense, bool extra = false) {
    const Index width = dense ? 8193 : 20;
    const Index batches = extra ? 2 : 1;
    const double batch_extent = extra ? 2. : -1.;
    const Index count = width * 2 * batches;
    const Index capacity = dense ? 16384 : (extra ? 80 : 16);
    std::vector<std::vector<Index>> frames;
    if (dense) {
      frames.resize(2);
      frames[0].resize(capacity);
      frames[1].resize(capacity + 1);
      for (auto& frame : frames) std::iota(frame.begin(), frame.end(), 0);
    } else {
      frames = {{}, {0, 1, 2, 3, 6, 9, 10, 11, 12, 19}, {1, 2, 4, 7, 22, 23, 24, 27, 39}, {}};
      if (extra) {
        // A dense active-extent frame traverses the full independent neighborhood oracle.
        frames = {{}, std::vector<Index>(count), {}, {0}};
        std::iota(frames[1].begin(), frames[1].end(), 0);
      }
    }
    std::vector<std::vector<float>> masks(frames.size(), std::vector<float>(count));
    for (std::size_t i = 0; i < frames.size(); ++i)
      for (Index hit : frames[i]) masks[i][hit] = 10.f;
    std::vector<std::complex<float>> samples(count, {3.f, 4.f});
    std::vector<float> power(count), noise(count, 2.f);
    for (Index i = 0; i < count; ++i) power[i] = 2.f * (1 + i % 8);

    Registry registry;
    check(dsp::register_detection_cluster_types(registry));
    constexpr const char* name = "curf.dsp_cluster.detection_cluster";
    RegisteredType type{};
    check(registry.find(name, type));
    std::vector<float> invalid_noise = noise;
    invalid_noise[0] = 0.;
    const std::string spec = "{max_detections: " + std::to_string(capacity) +
                             ", min_samples: 4, cluster_extents: " +
                             (dense ? "[-1,-1,-1]" : (extra ? "[2,2,3]" : "[-1,2,3]")) +
                             ", metric: " + (manhattan ? "manhattan}" : "euclidean}");
    config::Document* document = nullptr;
    config::Error error{};
    if (extra) {
      constexpr auto oversized = param_string("{max_detections: 16385, cluster_extents: [2,2,3]}");
      expect(!is_ok(config::parse_yaml(*type.schema, oversized, document, error)),
             "Schema must reject capacities above 16384");
    }
    check(config::parse_yaml(*type.schema, {spec.data(), spec.size()}, document, error));
    const std::unique_ptr<config::Document, decltype(&config::destroy_document)> owner(
        document,
        config::destroy_document);
    const Params& params = config::params(*document);
    StageObject stage{};
    check(registry.create_stage(name, params, stage));

    const TensorSpec map{DType::c64, Device::cuda, 3, {batches, 2, width}};
    const TensorSpec real{DType::f32, Device::cuda, 3, {batches, 2, width}};
    const TensorSpec input_specs[]{map, real, real, real};
    const FieldCapacity field{offsetof(DetectionMapBlock, rdmap), map};
    const PortCapacity input{true, &field, 1, nullptr, &axes};
    const CapacityQuery query{&params, {}, 1, &input, 1};
    PortCapacity derived{};
    auto* deriving = dynamic_cast<IStageCapacity*>(stage.object);
    expect(deriving != nullptr, "Cluster stage needs capacity discovery");
    check(deriving->output_capacities(query, &derived, 1));
    expect(derived.field_count == 7, "Cluster derives seven fields");
    std::array<TensorSpec, 7> output_specs;
    for (std::size_t i = 0; i < output_specs.size(); ++i)
      output_specs[i] = derived.fields[i].tensor;

    auto producer = source<DetectionMapBlock>(
        kDetectionMapBlockId,
        [&](BlockContext& ctx, DetectionMapBlock& record) {
          record.header.presence = kDetectionMapsPresent;
          record.policy = DetectionMapPolicy::strict;
          TensorView* fields[]{&record.rdmap,
                               &record.power,
                               &record.noise_estimate,
                               &record.rdmap_detects};
          const void* payloads[]{
              samples.data(),
              power.data(),
              extra && record.header.block_index == 3 ? invalid_noise.data() : noise.data(),
              masks[record.header.block_index].data()};
          for (std::size_t i = 0; i < 4; ++i) {
            Status status = ctx.output_tensor(0, i, *fields[i]);
            if (is_ok(status))
              status = cuda_status(cudaMemcpyAsync(fields[i]->data,
                                                   payloads[i],
                                                   count * (i ? sizeof(float) : sizeof(samples[0])),
                                                   cudaMemcpyHostToDevice,
                                                   ctx.stream()));
            if (!is_ok(status)) return status;
          }
          return success();
        });
    Run run;
    connect(run,
            producer,
            {sizeof(DetectionMapBlock), input_specs, 4},
            stage,
            params,
            {sizeof(DetectionClustersBlock), output_specs.data(), output_specs.size()});
    run.prepare();
    for (std::size_t i = 0; i < frames.size(); ++i) {
      const auto header = run.header(i, i, 1);
      const Status status = run.execute(header);
      if (extra && i == 3) {
        expect(status.code == StatusCode::not_supported && !run.executor.published(1, 0),
               "Nonfinite weight must fail without publication");
      } else if (frames[i].size() > static_cast<std::size_t>(capacity)) {
        expect(status.code == StatusCode::work_limit && !run.executor.published(1, 0),
               "Cluster capacity overflow must fail without publication");
      } else {
        check(status);
        OutputLease lease;
        check(run.executor.output(1, 0, lease));
        verify(lease, header, frames[i], width, manhattan, dense, batch_extent);
      }
    }
  }
}  // namespace

int main() {
  try {
    exercise(false, false);
    exercise(true, false);
    exercise(false, true);
    exercise(false, false, true);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
