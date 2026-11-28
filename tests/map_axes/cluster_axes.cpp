// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Bistatic map axes through CFAR into clustering.
 *
 * test.sparse_map with `geometry: bistatic` publishes, on its odd blocks, a map with one
 * bright cell and bistatic axes on its port; the run is block 1 alone. Through
 * curf.dsp_cfar.cfar and curf.dsp_cluster.detection_cluster, the published
 * DetectionClustersBlock must carry those axes bit for bit (geometry included) and give the bright
 * cell's physical coordinates on them: [range sum, Doppler, range-rate sum] = [origin + r *
 * spacing, (d - zero) * Doppler step, (d - zero) * range-rate step].
 *
 * Usage: cluster_axes --plugin LIB ... (the installed CFAR and cluster plugins and the
 * sparse map test plug-in). Runs from lib/curf/test-bin of the installed SDK.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curf/simulator/runtime/session.hpp>
#include <string>
#include <vector>

namespace {
  using namespace curf;

  int failures = 0;

  void check(bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }

  [[noreturn]] void die(const std::string& what, Status status = {}) {
    std::fprintf(stderr, "FAIL: %s (%s)\n", what.c_str(), status.message ? status.message : "");
    std::exit(1);
  }

  // The sparse map's bistatic axes (tests/absent_outputs/sparse_map.cu) and bright cell of
  // block 1: Doppler bin 6 + 1, range bin 16.
  constexpr MapAxes kAxes{3.0, 3.0, 100.0, -1.0, 8, LinkGeometry::bistatic, {}};
  constexpr std::int64_t kDopplerBin = 7, kRangeBin = 16;

  constexpr const char* kPipeline = R"(curf: {schema: 1}
stages:
  map:
    type: test.sparse_map
    params: {geometry: bistatic}
  cfar:
    type: curf.dsp_cfar.cfar
    params: {doppler_train: 2, doppler_guard: 1, range_train: 4, range_guard: 1,
      fa_prob: 0.0001}
  cluster:
    type: curf.dsp_cluster.detection_cluster
    params: {max_detections: 16, cluster_extents: [1, 2, 2]}
flows:
- [map.frame_out, cfar.array_in]
- [cfar.frame_out, cluster.frame]
execution:
  run_id: 101
  devices: [0]
  stream_capacity: 8
  device_budget_bytes: 16777216
  pinned_budget_bytes: 8388608
  host_budget_bytes: 8388608
  host_memory_budget: 8388608
  outputs: [cluster.clusters]
  blocks:
  - {block_index: 1, window_begin: 8, window_count: 8, epoch_gps_ns: 1400000001000000000}
)";

  // Check one published cluster block.
  void check_clusters(const DetectionClustersBlock& block) {
    check(std::memcmp(&block.axes, &kAxes, sizeof(MapAxes)) == 0,
          "the cluster block carries the input's bistatic axes bit for bit");
    check(block.axes.geometry == LinkGeometry::bistatic, "the axes record bistatic geometry");
    check(block.samples.shape[0] == 1, "one detection (the bright cell)");
    if (block.samples.shape[0] != 1) return;
    const auto* bins = static_cast<const std::int64_t*>(block.samples.data);
    check(bins[1] == kDopplerBin && bins[2] == kRangeBin, "the detection is the bright cell");
    const auto* physical = static_cast<const double*>(block.physical_coordinates.data);
    const double range_sum = kAxes.range_origin_m + double(kRangeBin) * kAxes.range_bin_spacing_m;
    const double offset = double(kDopplerBin - kAxes.doppler_zero_bin);
    check(physical[0] == range_sum, "range sum " + std::to_string(physical[0]));
    check(physical[1] == offset * kAxes.doppler_bin_spacing_hz,
          "Doppler " + std::to_string(physical[1]));
    check(physical[2] == offset * kAxes.velocity_bin_spacing_mps,
          "range-rate sum " + std::to_string(physical[2]));
  }
}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> plugins;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) != "--plugin" || i + 1 >= argc)
      die("usage: cluster_axes --plugin LIB ...");
    plugins.emplace_back(argv[++i]);
  }

  int published = 0;
  {
    Session session;
    config::Error error{};
    for (const std::string& plugin : plugins) {
      const Status status = session.load_plugin({plugin.c_str(), nullptr, false}, error);
      if (!is_ok(status)) die("load_plugin " + plugin + ": " + error.message, status);
    }
    Status status = session.configure_yaml({kPipeline, std::strlen(kPipeline)}, nullptr, 0, error);
    if (!is_ok(status))
      die(std::string("configure at ") + error.path + ": " + error.message, status);
    status = session.prepare(error);
    if (!is_ok(status)) die(std::string("prepare at ") + error.path + ": " + error.message, status);
    std::size_t node = 0, port = 0;
    status = session.output_endpoint({"cluster", 7}, {"clusters", 8}, node, port);
    if (!is_ok(status)) die("output_endpoint", status);

    std::size_t pushed = 0, pulled = 0;
    for (std::size_t spins = 0; pulled < session.block_count(); ++spins) {
      if (spins > 100000000) die("blocks never completed");
      if (pushed < session.block_count()) {
        BlockHeader header{};
        status = session.block_at(pushed, header);
        if (!is_ok(status)) die("block_at", status);
        const StepResult result = session.push(header);
        if (result.state == StepState::failed) die("push", result.status);
        if (result.state == StepState::accepted) ++pushed;
      }
      const StepResult result = session.step();
      if (result.state == StepState::failed) die("step", result.status);
      for (;;) {
        CompletedBlock frame;
        status = session.pull(frame);
        if (status.code == StatusCode::work_limit) break;
        if (!is_ok(status)) die("pull", status);
        ++pulled;
        if (!frame.published(node, port)) continue;
        OutputLease lease;
        status = frame.output(node, port, lease);
        if (!is_ok(status)) die("output", status);
        const MessageView view = lease.view();
        check(view.bytes == sizeof(DetectionClustersBlock), "cluster message size");
        check(frame.header().block_index == 1, "only block 1 publishes clusters");
        check_clusters(*static_cast<const DetectionClustersBlock*>(view.data));
        ++published;
      }
    }
    status = session.close();
    if (!is_ok(status)) die("close", status);
  }
  check(published == 1, "one cluster block is published");
  if (failures) return 1;
  std::printf("bistatic axes through CFAR and clustering: PASS\n");
  return 0;
}
