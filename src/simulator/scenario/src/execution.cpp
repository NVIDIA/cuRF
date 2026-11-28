// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Execution section: budgets, RNG key and the blocks that split the pulses.
 */
#include <algorithm>

#include "spec.hpp"

namespace curf::scenario_detail {
  void add_execution(const Scenario& scenario,
                     const std::vector<std::string>& outputs,
                     Pipeline& pipeline) {
    const Radar& radar = scenario.radar;
    const Execution& settings = scenario.execution;
    const RunIdentity& identity = scenario.identity;

    // Consecutive blocks of pulses_per_block receive windows; the last one
    // takes the remainder. Stepped-FD pulses carry the SAR group (presence 1).
    Node blocks = Node::list();
    for (std::int64_t first = 0, index = 0; first < radar.pulses;
         first += settings.pulses_per_block, ++index) {
      const std::int64_t count = std::min(settings.pulses_per_block, radar.pulses - first);
      Node& block = blocks.push(Node::map());
      block.set("block_index", index);
      block.set("window_begin", radar.first_window + first);
      block.set("window_count", count);
      // The runtime takes each block's transmit rows (its windows plus any
      // earlier ones they hear) from the timeline.
      block.set("epoch_gps_ns", scenario.epoch_gps_ns);
      block.set("scenario_id", identity.scenario_id);
      block.set("receiver_id", radar.radar_id);
      block.set("presence", scenario.domain == Domain::fd ? 1 : 0);
      block.set("scene_version", identity.scene_version);
      block.set("provenance_hash", settings.provenance_hash);
    }

    Node plan = Node::map();
    plan.set("pulses_per_block",
             authored(settings.pulses_per_block, "$.execution.pulses_per_block"));
    plan.set("maximum_windows", settings.pulses_per_block);
    plan.merge(settings.memory_plan);

    Node& execution = pipeline.execution;
    execution.set("run_id", identity.run_id);
    execution.set("devices", Node::list({0}));
    execution.set("stream_capacity", settings.stream_capacity);
    execution.set("device_budget_bytes", settings.device_budget_bytes);
    execution.set("pinned_budget_bytes", settings.pinned_budget_bytes);
    execution.set("host_budget_bytes", settings.host_budget_bytes);
    execution.set("work_limits", derived_work_limits(scenario));
    execution.set("rng", settings.rng);
    execution.set("truth_enabled", false);
    execution.set("blocks", blocks);
    execution.set("blocks_in_flight", 1);
    execution.set("cuda_graphs", false);
    // Authored pipeline options; blocks_in_flight and cuda_graphs replace the values above.
    execution.merge(settings.options);
    if (!outputs.empty()) {
      Node reported = Node::list();
      for (const std::string& output : outputs) reported.push(output);
      execution.set("outputs", reported);
    }
    execution.set("memory_plan", plan);
  }
}  // namespace curf::scenario_detail
