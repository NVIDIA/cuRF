// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Scenario files: a short point-target radar description expanded into pipeline YAML.
 *
 * A scenario (root `curf: {scenario: 1}`) names a mode (pd, fmcw, sar), a
 * domain (td, or fd for sar) and the scene, platform, radar, processing and
 * output. expand() turns it into the schema-one pipeline YAML (models,
 * stages, flows, execution) that Composition::configure_yaml runs.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulator/config/schema.hpp>

#if defined(_WIN32)
#if defined(CURF_SCENARIO_BUILD)
#define CURF_SCENARIO_EXPORT __declspec(dllexport)
#else
#define CURF_SCENARIO_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_SCENARIO_EXPORT __attribute__((visibility("default")))
#endif

namespace curf::scenario {
  /**
   * One authored override applied to the scenario before expansion: a dot
   * path and the YAML value to put there (config::override_yaml rules). Both
   * strings are borrowed for the call.
   */
  struct ScenarioOverride {
    ParamString path;
    ParamString value;
  };

  /**
   * Run identity written into every block header. It belongs to the run, not
   * the scenario, and must match the run context the pipeline runs with.
   */
  struct RunIdentity {
    std::uint64_t run_id = 1;
    std::uint64_t scenario_id = 1;
    std::uint64_t scene_version = 1;
  };

  /** Owned pipeline YAML; read it with text() and free it with destroy_text(). */
  class ScenarioText;
  /** The YAML bytes; the view stays valid until the text is destroyed. */
  CURF_SCENARIO_EXPORT ParamString text(const ScenarioText& value) noexcept;
  /** Releases a ScenarioText from expand(); null is allowed. */
  CURF_SCENARIO_EXPORT void destroy_text(ScenarioText* value) noexcept;

  /**
   * Points an error from configuring, checking or preparing `expansion` at the
   * scenario key it came from. When `error.path` lies in a model, stage or the
   * execution the scenario generated, the path becomes the scenario key that
   * fed it and the message gains "(pipeline path <old path>)". Other errors
   * are left as they are. Returns whether the error was rewritten.
   */
  CURF_SCENARIO_EXPORT bool locate(const ScenarioText& expansion, config::Error& error) noexcept;

  /**
   * True when `source` parses as YAML whose `curf` mapping has a
   * `scenario` key. Anything else (including a pipeline config or YAML that
   * fails to parse within `limits`) is false.
   */
  CURF_SCENARIO_EXPORT bool is_scenario(ParamString source,
                                        const config::Limits& limits = {}) noexcept;

  /**
   * Expands scenario YAML into pipeline YAML, applying `overrides` in order
   * first. On success the caller owns `output`. On failure `output` is
   * unchanged and `error` holds the scenario `$.path` and message: invalid
   * YAML, a bad override or an invalid scenario is invalid_argument, a
   * Limits overrun work_limit, an allocation failure out_of_memory.
   */
  CURF_SCENARIO_EXPORT Status expand(ParamString source,
                                     const ScenarioOverride* overrides,
                                     std::size_t override_count,
                                     const RunIdentity& identity,
                                     ScenarioText*& output,
                                     config::Error& error,
                                     const config::Limits& limits = {}) noexcept;
}  // namespace curf::scenario
