// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The first dwell from targets and a beam in the configuration
 * (SimulatorConfig::targets, SimulatorConfig::beam) against the same dwell from the update calls
 * made before it, for the <unit>.initial checks of the Simulator tests.
 *
 * - config_start: setup() with the configuration as given, then execute(); the dwell must run
 *   the pipeline setup() prepared (Route::prepared).
 * - update_start: setup() with the configuration's targets and beam taken out, then
 *   update_targets() and update_beam(side, ...) with them (for each side the configuration
 *   steers), then execute(); when anything was updated the dwell is a restage of the prepared
 *   pipeline (in place) or a rebuild (a pipeline that cannot restage, or capacities the updates
 *   raise), and it runs as prepared otherwise.
 * - initial_agrees: both, byte for byte (samples, start, pulse times, noise power).
 */
#pragma once

#include <chrono>
#include <cstdio>
#include <string>

#include "internal.hpp"
#include "support.hpp"

namespace simtest {
  /** Wall time of setup() and of the first execute(), s. */
  struct StartTimes {
    double setup_s = 0, first_s = 0;
  };

  inline const char* initial_route_name(curf::simulator_detail::Route route) {
    switch (route) {
      case curf::simulator_detail::Route::prepared:
        return "prepared";
      case curf::simulator_detail::Route::in_place:
        return "in place";
      case curf::simulator_detail::Route::rebuilt:
        return "rebuilt";
    }
    return "?";
  }

  /** The last dwell's route and reason (test hooks). */
  inline curf::simulator_detail::DwellRecord initial_record(const Simulator& simulator) {
    curf::simulator_detail::DwellRecord record;
    require(curf::simulator_detail::dwell_record(simulator, record), "dwell_record");
    return record;
  }

  /** The last dwell ran on `route` (and, rebuilt, for `reason`). */
  inline void expect_route(const Simulator& simulator,
                           curf::simulator_detail::Route route,
                           const std::string& reason,
                           const std::string& label) {
    const curf::simulator_detail::DwellRecord record = initial_record(simulator);
    require(record.route == route &&
                (route != curf::simulator_detail::Route::rebuilt || record.reason == reason),
            label + ": ran " + initial_route_name(record.route) + " (" + record.reason +
                "), expected " + initial_route_name(route) + " " + reason);
  }

  inline double initial_seconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  /** Dwell 0 of `config` with its own targets and beam: setup() prepares it, execute() runs it. */
  inline Dwell config_start(const sim::SimulatorConfig& config,
                            const std::string& label,
                            StartTimes* times = nullptr) {
    Simulator simulator;
    auto start = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, label + ": setup with the targets and beam");
    if (times) times->setup_s = initial_seconds(start);
    start = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, label + ": the first dwell");
    if (times) times->first_s = initial_seconds(start);
    expect_route(simulator, curf::simulator_detail::Route::prepared, "", label);
    return typed_dwell(simulator);
  }

  /** Whether `beam` steers its side. */
  inline bool steers(const sim::Beam& beam) {
    return beam.azimuth_rad != 0.0 || beam.elevation_rad != 0.0;
  }

  /**
   * Dwell 0 of `config` the way a program gave it before the configuration carried targets and a
   * beam: setup() without them, then the update calls, then execute().
   */
  inline Dwell update_start(const sim::SimulatorConfig& config,
                            const std::string& label,
                            StartTimes* times = nullptr) {
    sim::SimulatorConfig bare = config;
    bare.targets.reset();
    bare.beam = {};
    Simulator simulator;
    auto start = std::chrono::steady_clock::now();
    ok(simulator.setup(bare), simulator, label + ": setup without the targets and beam");
    if (times) times->setup_s = initial_seconds(start);
    bool updated = false;
    if (config.targets) {
      ok(simulator.update_targets(*config.targets), simulator, label + ": update_targets");
      updated = true;
    }
    if (steers(config.beam.transmit)) {
      ok(simulator.update_beam(sim::AntennaSide::transmit, config.beam.transmit),
         simulator,
         label + ": update_beam(transmit)");
      updated = true;
    }
    if (steers(config.beam.receive)) {
      ok(simulator.update_beam(sim::AntennaSide::receive, config.beam.receive),
         simulator,
         label + ": update_beam(receive)");
      updated = true;
    }
    start = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, label + ": the first dwell after the updates");
    if (times) times->first_s = initial_seconds(start);
    // Updates pending at the first dwell go in with a restage of the prepared pipeline (in
    // place), or rebuild it (a pipeline that cannot restage, or capacities the updates raise).
    const curf::simulator_detail::DwellRecord record = initial_record(simulator);
    require(
        updated ? record.route != curf::simulator_detail::Route::prepared
                : record.route == curf::simulator_detail::Route::prepared,
        label + " (updates): ran " + initial_route_name(record.route) + " (" + record.reason + ")");
    return typed_dwell(simulator);
  }

  /** config_start against update_start, byte for byte; returns the configuration's dwell. */
  inline Dwell initial_agrees(const sim::SimulatorConfig& config, const std::string& label) {
    const Dwell given = config_start(config, label);
    same(given, update_start(config, label), label + ": the configuration against the updates");
    return given;
  }
}  // namespace simtest
