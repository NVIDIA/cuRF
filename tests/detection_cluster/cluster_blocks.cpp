// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.dsp_cluster.detection_cluster on a PD CPI cut into two blocks and under a memory
 * plan.
 *
 * Runs examples/simulation/plugins/custom-cfar/config/baseline.yaml (32 pulses, CFAR and
 * clustering) once as one block of 32 windows, once as two blocks of 16 and once with
 * `execution.memory_plan: {}`. The range-Doppler map, and so the clusters, exist only on the
 * CPI's last block: the split run must publish no clusters on block 0 and, on block 1, the
 * same clusters as the single-block run (counts, shapes, axes and every row of all seven
 * tensors, bit for bit). The planned run must publish clusters once, equal to the
 * single-block run's.
 *
 * Usage: cluster_blocks CONFIG RUN_CONTEXT OUTPUT_DIR --plugin LIB ... (the example's run
 * context and the installed simulation, PC/RD, CFAR, cluster and signal I/O plug-ins).
 * OUTPUT_DIR receives the writers' files and is removed afterwards.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <filesystem>
#include <fstream>
#include <sstream>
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

  // Replace every occurrence of `from` in `text`.
  std::string replace_all(std::string text, const std::string& from, const std::string& to) {
    for (std::size_t at = text.find(from); at != std::string::npos;
         at = text.find(from, at + to.size()))
      text.replace(at, from.size(), to);
    return text;
  }

  // One published cluster block with copies of its seven host tensors.
  struct Clusters {
    std::int64_t block_index = -1;
    DetectionClustersBlock block{};
    std::vector<std::vector<unsigned char>> tensors;
  };

  std::size_t view_bytes(const TensorView& view) {
    std::size_t elements = view.rank ? 1 : 0;
    for (std::size_t i = 0; i < view.rank; ++i) elements *= static_cast<std::size_t>(view.shape[i]);
    const std::size_t width = view.dtype == DType::f32 ? 4 : 8;  // f32 or i64/f64
    return elements * width;
  }

  // The config with its writers' output under `output`, the clusters as a Session output and
  // `blocks` as its execution blocks.
  std::string variant(const std::string& source,
                      const std::filesystem::path& output,
                      const std::string& blocks) {
    std::string text = replace_all(source, "/REPLACE_WITH_FRESH_PD_OUTPUT_PATH", output.string());
    const std::size_t at = text.find("  blocks:\n");
    if (at == std::string::npos) die("the config has no execution blocks");
    text.resize(at);
    return text + "  host_memory_budget: 8388608\n  outputs: [clusters.clusters]\n" + blocks;
  }

  std::string read(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) die("cannot read " + path.string());
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
  }

  // Run one config through the Session; every published cluster block, in block order.
  std::vector<Clusters> run(const std::vector<std::string>& plugins,
                            const std::string& context_yaml,
                            const std::string& yaml) {
    std::vector<Clusters> published;
    // The run context outlives the Session and is drained after it closes.
    RunContextOwner context;
    Session session;
    config::Error error{};
    for (const std::string& plugin : plugins) {
      const Status status = session.load_plugin({plugin.c_str(), nullptr, false}, error);
      if (!is_ok(status)) die("load_plugin " + plugin + ": " + error.message, status);
    }
    Status status = session.configure_yaml({yaml.data(), yaml.size()}, nullptr, 0, error);
    if (!is_ok(status))
      die(std::string("configure at ") + error.path + ": " + error.message, status);
    status = RunContextOwner::from_yaml({context_yaml.data(), context_yaml.size()}, context, error);
    if (!is_ok(status)) die("run context", status);
    RunContext run_context{};
    status = context.context(run_context);
    if (!is_ok(status)) die("run context view", status);
    status = session.prepare(run_context, context.owner(), error);
    if (!is_ok(status)) die(std::string("prepare at ") + error.path + ": " + error.message, status);
    std::size_t node = 0, port = 0;
    status = session.output_endpoint({"clusters", 8}, {"clusters", 8}, node, port);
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
        if (view.bytes != sizeof(DetectionClustersBlock)) die("cluster message size");
        Clusters clusters;
        clusters.block_index = static_cast<std::int64_t>(frame.header().block_index);
        std::memcpy(&clusters.block, view.data, sizeof(DetectionClustersBlock));
        const DetectionClustersBlock& block = clusters.block;
        for (const TensorView* tensor : {&block.samples,
                                         &block.labels,
                                         &block.weights,
                                         &block.noise_estimate,
                                         &block.phase,
                                         &block.core_indices,
                                         &block.physical_coordinates}) {
          const auto* bytes = static_cast<const unsigned char*>(tensor->data);
          const std::size_t size = view_bytes(*tensor);
          clusters.tensors.emplace_back(bytes, bytes + (bytes ? size : 0));
        }
        published.push_back(std::move(clusters));
      }
    }
    status = session.close();
    if (!is_ok(status)) die("close", status);
    status = context.drain();
    if (!is_ok(status)) die("drain", status);
    return published;
  }
}  // namespace

int main(int argc, char** argv) {
  constexpr const char* usage =
      "usage: cluster_blocks CONFIG RUN_CONTEXT OUTPUT_DIR --plugin LIB ...";
  if (argc < 4) die(usage);
  const std::filesystem::path config = argv[1], context = argv[2], output = argv[3];
  std::vector<std::string> plugins;
  for (int i = 4; i < argc; ++i) {
    if (std::string(argv[i]) != "--plugin" || i + 1 >= argc) die(usage);
    plugins.emplace_back(argv[++i]);
  }
  const std::string source = read(config), context_yaml = read(context);

  const std::string block_fields =
      "epoch_gps_ns: 1400000000000000000, scenario_id: 202, receiver_id: 7, presence: 0, "
      "scene_version: 3, provenance_hash: 4660}\n";
  const std::string single =
      "  blocks:\n  - {block_index: 0, window_begin: 0, window_count: 32, " + block_fields;
  const std::string split =
      "  blocks:\n  - {block_index: 0, window_begin: 0, window_count: 16, " + block_fields +
      "  - {block_index: 1, window_begin: 16, window_count: 16, " + block_fields;

  std::error_code ignored;
  std::filesystem::remove_all(output, ignored);
  const std::vector<Clusters> one =
      run(plugins, context_yaml, variant(source, output / "single", single));
  const std::vector<Clusters> two =
      run(plugins, context_yaml, variant(source, output / "split", split));
  const std::vector<Clusters> planned =
      run(plugins,
          context_yaml,
          variant(source, output / "planned", single + "  memory_plan: {}\n"));

  check(one.size() == 1 && one[0].block_index == 0, "the single block publishes clusters");
  check(two.size() == 1 && two[0].block_index == 1,
        "the split CPI publishes clusters on its last block only");
  check(planned.size() == 1, "the planned run publishes clusters once");
  if (one.size() != 1 || two.size() != 1 || planned.size() != 1) return 1;
  const DetectionClustersBlock &a = one[0].block, &b = two[0].block;
  std::printf("single block: %lld clusters over %lld rows; split: %lld clusters over %lld rows\n",
              static_cast<long long>(a.cluster_count),
              static_cast<long long>(a.samples.shape[0]),
              static_cast<long long>(b.cluster_count),
              static_cast<long long>(b.samples.shape[0]));
  check(a.samples.shape[0] > 0 && a.cluster_count > 0, "the scene gives clusters (test design)");
  check(a.cluster_count == b.cluster_count, "cluster counts are equal");
  check(std::memcmp(a.source_shape, b.source_shape, sizeof(a.source_shape)) == 0,
        "source map shapes are equal");
  check(std::memcmp(&a.axes, &b.axes, sizeof(MapAxes)) == 0, "map axes are equal");
  const char* names[] = {"samples",
                         "labels",
                         "weights",
                         "noise_estimate",
                         "phase",
                         "core_indices",
                         "physical_coordinates"};
  for (std::size_t i = 0; i < 7; ++i)
    check(one[0].tensors[i] == two[0].tensors[i], std::string(names[i]) + " rows are equal");

  // Under a memory plan the clusters equal the unplanned single-block run's.
  const DetectionClustersBlock& p = planned[0].block;
  std::printf("planned: %lld clusters over %lld rows\n",
              static_cast<long long>(p.cluster_count),
              static_cast<long long>(p.samples.shape[0]));
  check(a.cluster_count == p.cluster_count, "planned cluster counts are equal");
  check(std::memcmp(a.source_shape, p.source_shape, sizeof(a.source_shape)) == 0,
        "planned source map shapes are equal");
  check(std::memcmp(&a.axes, &p.axes, sizeof(MapAxes)) == 0, "planned map axes are equal");
  for (std::size_t i = 0; i < 7; ++i)
    check(one[0].tensors[i] == planned[0].tensors[i],
          std::string("planned ") + names[i] + " rows are equal");

  std::filesystem::remove_all(output, ignored);
  if (failures) return 1;
  std::printf(
      "clusters of a CPI in two blocks and under a memory plan equal the single-block "
      "clusters: PASS\n");
  return 0;
}
