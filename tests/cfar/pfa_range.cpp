// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.dsp_cfar.cfar accepts a false-alarm probability only in (0, 1).
 *
 * fa_prob outside the open interval is refused by the stage schema at the key
 * path; fa_prob_bits that encode a value outside it (including 0, 1, Inf and
 * NaN) are refused when the stage derives its output capacity. Values just
 * inside the interval are accepted. Host-only composition calls.
 */
#include <cstdio>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/planning.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <string>

#include "cfar_stage.hpp"

namespace {
  using namespace curf;

  int failures = 0;

  void check(bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }

  enum class Outcome { accepted, schema_refused, capacity_refused, error };

  // Parse `probability` (a YAML mapping entry) into the CFAR params and ask
  // the stage for its output capacity on a c64 [1, 8, 64] map.
  Outcome evaluate(const Registry& registry, const std::string& probability, std::string& path) {
    RegisteredType entry{};
    if (!is_ok(registry.find("curf.dsp_cfar.cfar", entry)) || !entry.stage) return Outcome::error;
    const std::string source =
        "{doppler_train: 1, doppler_guard: 0, range_train: 2, range_guard: 1, " + probability + "}";
    config::Document* document = nullptr;
    config::Error error{};
    if (!is_ok(
            config::parse_yaml(*entry.schema, {source.data(), source.size()}, document, error))) {
      path = error.path;
      return Outcome::schema_refused;
    }
    const Params& params = config::params(*document);
    StageObject stage{};
    if (!is_ok(registry.create_stage("curf.dsp_cfar.cfar", params, stage))) {
      config::destroy_document(document);
      return Outcome::error;
    }
    FieldCapacity input_field{offsetof(DetectionMapBlock, rdmap),
                              {DType::c64, Device::cuda, 3, {1, 8, 64}}};
    const PortCapacity input{true, &input_field, 1, nullptr, nullptr};
    const CapacityQuery query{&params, {}, 8, &input, 1};
    PortCapacity output{};
    auto* deriving = dynamic_cast<IStageCapacity*>(stage.object);
    const Outcome outcome = !deriving ? Outcome::error
                            : is_ok(deriving->output_capacities(query, &output, 1))
                                ? Outcome::accepted
                                : Outcome::capacity_refused;
    destroy_stage(stage);
    config::destroy_document(document);
    return outcome;
  }
  void verify_planning(const Registry& registry,
                       std::int64_t rows,
                       std::int64_t columns,
                       std::size_t expected_bytes) {
    constexpr const char* name = "curf.dsp_cfar.cfar";
    RegisteredType entry{};
    if (!is_ok(registry.find(name, entry))) {
      check(false, "CFAR planner registration");
      return;
    }
    constexpr auto source = param_string(
        "{doppler_train: 1, doppler_guard: 0, range_train: 1, range_guard: 0, fa_prob: 0.01}");
    config::Document* document = nullptr;
    config::Error error{};
    if (!is_ok(config::parse_yaml(*entry.schema, source, document, error))) {
      check(false, "CFAR planner params");
      return;
    }
    const Params& params = config::params(*document);
    StageObject stage{};
    const bool made = is_ok(registry.create_stage(name, params, stage));
    if (made) {
      const FieldCapacity field{offsetof(DetectionMapBlock, rdmap),
                                {DType::c64, Device::cuda, 3, {1, rows, columns}}};
      const PortCapacity input{true, &field, 1};
      const CapacityQuery query{&params, {}, static_cast<std::int32_t>(rows), &input, 1};
      PortCapacity output{};
      auto* capacity = dynamic_cast<IStageCapacity*>(stage.object);
      auto* planning = dynamic_cast<IStagePlanning*>(stage.object);
      PlanningStageInfo info{};
      const bool configured =
          capacity && planning && is_ok(capacity->output_capacities(query, &output, 1)) &&
          is_ok(stage.object->configure(params, {})) && is_ok(planning->planning_info(info));
      check(configured && info.private_count == (expected_bytes ? 1u : 0u) &&
                (expected_bytes ? info.private_allocations[0].fixed_bytes == expected_bytes
                                : !info.private_allocations),
            "CFAR planner charges only the compact coefficient table");
      destroy_stage(stage);
    } else {
      check(false, "CFAR planner stage creation");
    }
    config::destroy_document(document);
  }
}  // namespace

int main() {
  Registry registry;
  check(is_ok(dsp::register_cfar_types(registry)), "CFAR registers");

  for (const char* value : {"7", "1", "1.0", "0", "0.0", "-0.25", "1.0000001"}) {
    std::string path;
    const Outcome outcome = evaluate(registry, std::string("fa_prob: ") + value, path);
    check(outcome == Outcome::schema_refused,
          std::string("fa_prob ") + value + " is refused by the schema");
    check(path.find("fa_prob") != std::string::npos,
          std::string("fa_prob ") + value + " is refused at its key path (" + path + ")");
  }
  for (const char* value : {"1.0e-4", "0.5", "0.9999999999999999", "1.0e-300"}) {
    std::string path;
    check(evaluate(registry, std::string("fa_prob: ") + value, path) == Outcome::accepted,
          std::string("fa_prob ") + value + " is accepted");
  }

  // binary64 words: 1, 0, -0, -0.5, +Inf, NaN, 2.
  for (const char* bits : {"3ff0000000000000",
                           "0000000000000000",
                           "8000000000000000",
                           "bfe0000000000000",
                           "7ff0000000000000",
                           "7ff8000000000000",
                           "4000000000000000"}) {
    std::string path;
    check(evaluate(registry, std::string("fa_prob_bits: '") + bits + "'", path) ==
              Outcome::capacity_refused,
          std::string("fa_prob_bits ") + bits + " is refused");
  }
  // 0.5, the largest double below 1 and the smallest positive double.
  for (const char* bits : {"3fe0000000000000", "3fefffffffffffff", "0000000000000001"}) {
    std::string path;
    check(
        evaluate(registry, std::string("fa_prob_bits: '") + bits + "'", path) == Outcome::accepted,
        std::string("fa_prob_bits ") + bits + " is accepted");
  }

  verify_planning(registry, 8, 64, 9 * sizeof(double));
  verify_planning(registry, 3, 3, 0);
  if (failures) return 1;
  std::printf("CFAR false-alarm probability range checks passed\n");
  return 0;
}
