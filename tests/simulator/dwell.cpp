// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator dwells against the YAML path (tests/simulator/reference_pd.yaml run
 * through Session::configure_yaml), byte for byte.
 *
 * Each check is one CTest (simulator.<unit>.<check>), selected by its name on the command line:
 * - dwell.first: the first dwell of a single-channel phase-coded radar with three sampled
 *   targets and a sampled platform; samples, pulse times, noise power, dwell start and the
 *   reference's block identity.
 * - dwell.blocks: 1024 pulses (two planned blocks of 512) and a forced 16-pulse partition, each
 *   against the reference with the same partition; the IQ does not depend on the partition
 *   (512 against 16 pulses per block, and one 64-pulse block against four of 16, byte for
 *   byte).
 * - dwell.channels: a four-element receive array, [channels, pulses, samples].
 * - dwell.second: dwell 1 after new trajectories and a new phase code equals a fresh reference
 *   configured with dwell 1's epoch, collection ID and transmission IDs, and carries the
 *   targets' signal (mean power above kSignalFactor times the noise power).
 * - dwell.rearm: dwell 1 after a new phase code equals the reference's own Session::rearm with
 *   those chips, and a fresh reference for dwell 1; dwell 2 at an explicit start likewise.
 * - dwell.slow: a PRF and pulse-count change between dwells equals a fresh reference and
 *   carries the targets' signal.
 * - dwell.zero_targets: before any target update and after an update with no target the dwell
 *   is noise only and equals the reference with an empty target list.
 * - dwell.jitter: jittered pulse times; a staggered PRI with transmit loss (against the
 *   reference, and the next dwell's start); history pulses and their pulse times.
 * - dwell.equivalence: thirteen scripted dwells (no change, targets up, down, to zero and back,
 *   targets, platform knots and chips in one dwell, a start after a gap, the pulse count down
 *   and up, a receiver and a beam change) each take the expected route (prepared, in place or
 *   rebuilt) and equal the same dwells with every dwell rebuilt (test probe), with the same
 *   identity; collection ID 1 + k; the dwells with targets carry their signal.
 * - dwell.noise: across timing changes, with and without fill pulses, no transmission ID is
 *   used by two dwells and no noise window repeats; the offsets are the running sum of max(T).
 * - dwell.identity: dwells 1 and 2 re-armed in place with history pulses, with jitter and with a
 *   staggered PRI each equal the reference re-armed alike and a fresh reference for that dwell.
 * - dwell.updates: update_platform in place and update_receiver rebuilt, against references; a
 *   static platform that gains a trajectory rebuilds; targets with an unchanged forward-scatter
 *   lobe stay in place (equal to a forced rebuild) and a changed lobe area rebuilds.
 * - dwell.gather: first_window 5, a three-element array and 1024 pulses, in planned and in
 *   16-pulse blocks: the dwell equals the reference, each block at its window offset in every
 *   channel.
 * - dwell.phase_error: a receiver phase error (polynomial, table, and polynomial with jitter)
 *   on dwells 0 and 1, each against a reference whose effect lists that dwell's offset
 *   transmission IDs; then custom, non-contiguous and unsorted transmission IDs in table and
 *   polynomial mode, and history pulses in polynomial mode, likewise.
 * - dwell.paths: the first dwell with targets pending (rebuilt), a collection_id change after
 *   the first dwell (ignored, in place), in-place platform updates without and then with
 *   velocities and attitudes, the platform losing its trajectory, chips changed with the
 *   carrier, and a refused re-arm (test probe) falling back to a rebuild; every dwell against a
 *   YAML reference configured for it.
 * - dwell.rebuild_route: the sequence of dwell.equivalence with the pipeline marked as unable to
 *   re-arm (test probe): the first dwell runs as prepared, every later one is rebuilt for that
 *   reason, and each equals the normal route's dwell byte for byte (noise included) with the
 *   same collection ID, ID offset and transmission IDs. Then the same route with an execute()
 *   refused for uncovered target knots and one refused at the rebuild's prepare (windows
 *   of 2^31-1 samples) before dwell 2: every dwell and its identity are unchanged.
 * - dwell.initial: the three trajectory targets in SimulatorConfig::targets: the first dwell
 *   runs the pipeline setup() prepared and equals, byte for byte, setup() without them followed
 *   by update_targets() (rebuilt for the first dwell) and reference_pd.yaml; with capacities too
 *   small for them (grown at setup()) it equals the updates' path with the same capacities.
 *   Dwell 1 with new targets by update_targets() runs in place and equals the updates' path and
 *   its reference; an update_targets() before the first dwell replaces the configuration's list
 *   (rebuilt). A configuration without targets runs as prepared and equals one with an empty
 *   target list given and setup() followed by an empty update_targets().
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>

#include "initial.hpp"
#include "internal.hpp"
#include "support.hpp"

namespace {
  using namespace simtest;

  std::string chips_text(const std::vector<std::array<double, 2>>& chips) {
    std::string text = "[";
    for (std::size_t i = 0; i < chips.size(); ++i)
      text += (i ? ", [" : "[") + real(chips[i][0]) + ", " + real(chips[i][1]) + "]";
    return text + "]";
  }

  // The authored blocks of `pulses` pulses in blocks of `size`.
  std::string blocks_text(std::int64_t pulses, std::int64_t size, std::int64_t epoch) {
    std::string text = "[";
    for (std::int64_t first = 0, index = 0; first < pulses; first += size, ++index) {
      const std::int64_t count = std::min(size, pulses - first);
      text += std::string(index ? ", " : "") + "{block_index: " + std::to_string(index) +
              ", window_begin: " + std::to_string(first) +
              ", window_count: " + std::to_string(count) +
              ", epoch_gps_ns: " + std::to_string(epoch) +
              ", scenario_id: 1, receiver_id: 7, presence: 0, scene_version: 1, "
              "provenance_hash: 4660}";
    }
    return text + "]";
  }

  void first() {
    Base base;
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "execute");
    const Dwell typed = typed_dwell(simulator);
    const Dwell reference = run_reference({}, 64, 1, 256).front();
    same(typed, reference, "first dwell");
    for (const BlockHeader& header : reference.headers)
      require(header.run_id == 1 && header.scenario_id == 1 && header.scene_version == 1 &&
                  header.receiver_id == 7 && header.epoch.gps_ns == kEpoch &&
                  header.presence == 0 && header.provenance_hash == 0x1234,
              "the reference block identity differs from the Simulator's run identity");
    require(typed.start.gps_ns == kEpoch, "the first dwell does not start at the epoch");
    // A negative control: another target RCS changes the bytes.
    const Dwell other =
        run_reference({{"models.scene.params.trajectory.targets.0.rcs_sqm", "11.0"}}, 64, 1, 256)
            .front();
    require(other.iq != reference.iq, "the comparison does not see a changed target");
  }

  void blocks() {
    Base base;
    const std::int64_t pulses = 1024;
    const auto run = [&](std::int64_t per_block) {
      Simulator simulator;
      sim::SimulatorConfig config = base.config();
      config.timing.pulses = pulses;
      // 1024 pulses at 100 kHz stay within the knots (10.24 ms).
      config.timing.prf_hz = 100000.0;
      config.advanced.pulses_per_block = per_block;
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      ok(simulator.execute(), simulator, "execute");
      return typed_dwell(simulator);
    };
    const auto reference = [&](std::int64_t per_block) {
      return run_reference({{"models.timeline.params.timing.pulse_count", std::to_string(pulses)},
                            {"models.timeline.params.timing.prf_hz", "100000.0"},
                            {"execution.blocks", blocks_text(pulses, pulses, kEpoch)},
                            {"execution.memory_plan.pulses_per_block", std::to_string(per_block)}},
                           pulses,
                           1,
                           256)
          .front();
    };
    const Dwell automatic = run(0);
    const Dwell automatic_reference = reference(0);
    require(automatic_reference.headers.size() == 2, "1024 pulses did not plan two blocks");
    same(automatic, automatic_reference, "two planned blocks");
    const Dwell forced = run(16);
    const Dwell forced_reference = reference(16);
    require(forced_reference.headers.size() == 64, "16 pulses per block did not give 64 blocks");
    same(forced, forced_reference, "64 forced blocks");
    // One block of all pulses is impossible above 512; compare the two partitions instead.
    std::size_t differing = 0;
    double largest = 0;
    const auto* a = reinterpret_cast<const float*>(automatic.iq.data());
    const auto* b = reinterpret_cast<const float*>(forced.iq.data());
    for (std::size_t i = 0; i < automatic.iq.size() / 4; ++i)
      if (a[i] != b[i]) {
        ++differing;
        largest = std::max(largest, static_cast<double>(std::abs(a[i] - b[i])));
      }
    std::printf(
        "partition invariance (512 vs 16 pulses per block): %zu of %zu floats differ, "
        "largest difference %.3g\n",
        differing,
        automatic.iq.size() / 4,
        largest);
    require(differing == 0, "the IQ depends on the block partition (512 vs 16 pulses)");
    // 64 pulses in one block against blocks of 16, through the Simulator.
    const auto short_dwell = [&](std::int64_t per_block) {
      Simulator simulator;
      sim::SimulatorConfig config = base.config();
      config.advanced.pulses_per_block = per_block;
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      ok(simulator.execute(), simulator, "execute");
      return typed_dwell(simulator);
    };
    const Dwell one = short_dwell(0), four = short_dwell(16);
    std::printf("partition invariance (one 64-pulse block vs four of 16): %s\n",
                one.iq == four.iq ? "byte-identical" : "differs");
    require(one.iq == four.iq, "the IQ depends on the block partition (64 vs 16 pulses)");
  }

  void channels() {
    Base base;
    const std::vector<std::array<double, 3>> offsets{{0.0, -0.0225, 0.0},
                                                     {0.0, -0.0075, 0.0},
                                                     {0.0, 0.0075, 0.0},
                                                     {0.0, 0.0225, 0.0}};
    sim::SimulatorConfig config = base.config();
    config.antenna.array = sim::ReceiveArray{offsets, std::nullopt};
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "execute");
    const Dwell typed = typed_dwell(simulator);
    require(typed.channels == 4, "the array did not give four channels");
    const Dwell reference =
        run_reference({{"models.array",
                        "{type: curf.simulation.scene.array, params: {rx_offsets_body_m: " +
                            list3(offsets) + "}}"},
                       {"stages.schedule.models.array", "array"}},
                      64,
                      4,
                      256)
            .front();
    same(typed, reference, "four channels");
    // The channels differ from each other (the layout is not a repeated channel).
    const std::size_t channel_bytes = typed.iq.size() / 4;
    require(!std::equal(typed.iq.begin(),
                        typed.iq.begin() + static_cast<std::ptrdiff_t>(channel_bytes),
                        typed.iq.begin() + static_cast<std::ptrdiff_t>(channel_bytes)),
            "channels 0 and 1 are equal");
  }

  // New trajectories for dwell 1: the targets move along new knots.
  struct Moved {
    std::vector<double> times{0.0, 0.005, 0.01, 0.015, 0.02};
    std::vector<std::array<double, 3>> a{{800.0, 10.0, 5.0},
                                         {800.25, 10.5, 5.0},
                                         {800.5, 11.0, 5.0},
                                         {800.75, 11.5, 5.0},
                                         {801.0, 12.0, 5.0}};
    std::vector<std::array<double, 3>> b{{1400.0, -50.0, 0.0},
                                         {1399.5, -50.0, 0.0},
                                         {1399.0, -50.0, 0.0},
                                         {1398.5, -50.0, 0.0},
                                         {1398.0, -50.0, 0.0}};
    std::vector<sim::TargetTrajectory> targets;
    Moved() {
      sim::TargetTrajectory t;
      t.id = 5;
      t.rcs_sqm = 8.0;
      t.fluctuation = sim::Fluctuation::swerling_3;
      t.position_m = a;
      targets.push_back(t);
      t.id = 6;
      t.rcs_sqm = 3.0;
      t.fluctuation = sim::Fluctuation::swerling_0;
      t.position_m = b;
      targets.push_back(t);
    }
    sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, targets}; }
    Overrides overrides() const {
      return {{"models.scene.params.trajectory", trajectory_yaml(update())}};
    }
  };

  // A 13-chip P4 code at round-trip precision.
  std::vector<std::array<double, 2>> p4_chips() {
    std::vector<std::array<double, 2>> chips;
    const double n = 13;
    for (int i = 0; i < 13; ++i) {
      const double phase = 3.14159265358979323846 * i * i / n - 3.14159265358979323846 * i;
      chips.push_back({std::cos(phase), std::sin(phase)});
    }
    return chips;
  }

  void second() {
    Base base;
    Moved moved;
    const std::vector<std::array<double, 2>> code = p4_chips();
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    ok(simulator.update_targets(moved.update()), simulator, "update_targets 1");
    sim::Waveform waveform = base.waveform();
    waveform.chips = code;
    ok(simulator.update_waveform(waveform), simulator, "update_waveform");
    Epoch start{};
    double duration_s = 0;
    ok(simulator.next_dwell(start, duration_s), simulator, "next_dwell");
    require(start.gps_ns == kEpoch + 6400000 && std::abs(duration_s - 0.0064) < 1e-15,
            "next_dwell differs");
    ok(simulator.execute(), simulator, "dwell 1");
    const Dwell typed = typed_dwell(simulator);
    signal_present(typed, "dwell 1 after new targets and code");
    // Dwell 1: E1 = E0 + 6.4 ms, collection 2, IDs 1 + 64.
    Overrides edits = dwell_overrides(1, kEpoch + 6400000, 64);
    for (const auto& edit : moved.overrides()) edits.push_back(edit);
    edits.push_back({"models.waveform.params.chips", chips_text(code)});
    const Dwell reference = run_reference(edits, 64, 1, 256).front();
    same(typed, reference, "dwell 1 after new targets and code");
  }

  void rearm() {
    Base base;
    const std::vector<std::array<double, 2>> code = p4_chips();
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    sim::Waveform waveform = base.waveform();
    waveform.chips = code;
    ok(simulator.update_waveform(waveform), simulator, "update_waveform");
    ok(simulator.execute(), simulator, "dwell 1");
    const Dwell typed1 = typed_dwell(simulator);
    const Epoch explicit_start{kEpoch + 6400000 + 6400000 + 1234567};
    ok(simulator.execute(explicit_start), simulator, "dwell 2");
    const Dwell typed2 = typed_dwell(simulator);

    std::vector<c128> chips;
    for (const auto& chip : code) chips.push_back({chip[0], chip[1]});
    const std::vector<Dwell> rearmed =
        run_reference({},
                      64,
                      1,
                      256,
                      {Rearm{std::nullopt, chips, {}, {}}, Rearm{explicit_start, {}, {}, {}}});
    same(typed1, rearmed[1], "dwell 1 against the reference's re-arm");
    same(typed2, rearmed[2], "dwell 2 against the reference's re-arm");
    Overrides fresh = dwell_overrides(1, kEpoch + 6400000, 64);
    fresh.push_back({"models.waveform.params.chips", chips_text(code)});
    same(typed1, run_reference(fresh, 64, 1, 256).front(), "dwell 1 against a fresh reference");
    Overrides fresh2 = dwell_overrides(2, explicit_start.gps_ns, 64);
    fresh2.push_back({"models.waveform.params.chips", chips_text(code)});
    same(typed2, run_reference(fresh2, 64, 1, 256).front(), "dwell 2 against a fresh reference");
    // An overlapping start is refused and changes nothing.
    require(
        simulator.execute(Epoch{explicit_start.gps_ns + 1}).code == StatusCode::invalid_argument,
        "an overlapping start was accepted");
    ok(simulator.execute(), simulator, "dwell 3 after the refusal");
  }

  void slow() {
    Base base;
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    sim::Timing timing = base.timing();
    timing.prf_hz = 8000.0;
    timing.pulses = 48;
    ok(simulator.update_timing(timing), simulator, "update_timing");
    Epoch start{};
    double duration_s = 0;
    ok(simulator.next_dwell(start, duration_s), simulator, "next_dwell");
    require(start.gps_ns == kEpoch + 6400000 && std::abs(duration_s - 0.006) < 1e-15,
            "next_dwell differs");
    ok(simulator.execute(), simulator, "dwell 1");
    const Dwell typed = typed_dwell(simulator);
    signal_present(typed, "dwell 1 after a PRF and pulse change");
    // Dwell 1 of the new timing: collection 2, base IDs 1 to 48 offset by dwell 0's max(T) = 64.
    Overrides edits = identity_overrides(2, 64, kEpoch + 6400000);
    edits.push_back({"models.timeline.params.timing.prf_hz", "8000.0"});
    edits.push_back({"models.timeline.params.timing.pulse_count", "48"});
    edits.push_back({"execution.blocks", blocks_text(48, 48, kEpoch + 6400000)});
    same(typed, run_reference(edits, 48, 1, 256).front(), "dwell 1 after a PRF and pulse change");
  }

  void zero_targets() {
    Base base;
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    ok(simulator.execute(), simulator, "dwell 0 without targets");
    const Dwell empty0 = typed_dwell(simulator);
    // The reference keeps its bodies bound to the scene, with no target on them.
    const Overrides no_targets{{"models.scene.params.trajectory", trajectory_yaml({})}};
    Overrides edits = no_targets;
    const Dwell reference0 = run_reference(edits, 64, 1, 256).front();
    same(empty0, reference0, "a dwell before any target update");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 1 with targets");
    ok(simulator.update_targets({}), simulator, "update_targets with none");
    ok(simulator.execute(), simulator, "dwell 2 without targets");
    const Dwell empty2 = typed_dwell(simulator);
    edits = dwell_overrides(2, kEpoch + 2 * 6400000, 64);
    for (const auto& edit : no_targets) edits.push_back(edit);
    same(empty2, run_reference(edits, 64, 1, 256).front(), "a dwell after an empty update");
    // Without receiver noise a target-free dwell is exactly zero: nothing else is synthesized.
    sim::SimulatorConfig quiet = base.config();
    quiet.receiver = {};
    Simulator silent;
    ok(silent.setup(quiet), silent, "setup without noise");
    ok(silent.execute(), silent, "a quiet dwell without targets");
    require(!nontrivial(typed_dwell(silent)), "a target-free dwell without noise is not zero");
  }

  void jitter() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.timing.jitter_bound_s = 2.0e-6;
    config.timing.jitter_seed = 9;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    const Dwell typed = typed_dwell(simulator);
    const Dwell reference =
        run_reference({{"models.timeline.params.timing.jitter_bound_s", "2.0e-06"},
                       {"models.timeline.params.timing.jitter_seed", "9"}},
                      64,
                      1,
                      256)
            .front();
    same(typed, reference, "jittered dwell");
    bool jittered = false;
    for (std::size_t i = 0; i < typed.pulse_times_s.size(); ++i)
      jittered = jittered || typed.pulse_times_s[i] != static_cast<double>(i) * 1e-4;
    require(jittered, "the pulse times show no jitter");
    // A staggered PRI with transmit loss: pulse times follow the pattern, and the next dwell
    // starts after the pattern's sum over the pulses.
    const std::vector<double> pattern{1.0e-4, 1.25e-4};
    sim::SimulatorConfig staggered = base.config();
    staggered.timing.prf_hz = 0;
    staggered.timing.pri_pattern_s = pattern;
    staggered.waveform.tx_loss = 1.5;
    Simulator stagger;
    ok(stagger.setup(staggered), stagger, "setup staggered");
    ok(stagger.update_targets(base.targets()), stagger, "update_targets");
    ok(stagger.execute(), stagger, "staggered dwell");
    const Dwell staggered_dwell = typed_dwell(stagger);
    same(staggered_dwell,
         run_reference({{"models.timeline.params.timing",
                         "{mode: staggered_pri, pulse_count: 64, start_time_s: 0.0, pri_pattern_s: "
                         "[1.0e-4, 1.25e-4], first_transmission_id: 1}"},
                        {"models.timeline.params.tx_loss", "1.5"}},
                       64,
                       1,
                       256)
             .front(),
         "staggered dwell");
    require(staggered_dwell.pulse_times_s[2] == 1.0e-4 + 1.25e-4,
            "the staggered pulse times do not follow the pattern");
    Epoch next{};
    double duration_s = 0;
    ok(stagger.next_dwell(next, duration_s), stagger, "next_dwell staggered");
    require(next.gps_ns == kEpoch + 7200000, "the staggered dwell does not last 32 patterns");
    // History pulses: 2 history pulses, planned blocks of 32.
    sim::SimulatorConfig history = base.config();
    history.timing.history_pulses = 2;
    history.advanced.pulses_per_block = 32;
    Simulator with_history;
    ok(with_history.setup(history), with_history, "setup with history");
    ok(with_history.update_targets(base.targets()), with_history, "update_targets");
    ok(with_history.execute(), with_history, "dwell with history");
    const Dwell fills = typed_dwell(with_history);
    require(nontrivial(fills) && fills.pulse_times_s.front() == 0.0 &&
                fills.pulse_times_s.back() == 63 * 1e-4,
            "the history dwell's pulse times differ");
    // The same dwell with a receive table: the memory plan reserves the table once and the
    // earlier pulses' transmit rows of each block.
    const std::vector<double> axis{-1.5, 1.5};
    const std::vector<std::array<double, 2>> unit(4, {1.0, 0.0}), none(4, {0.0, 0.0});
    sim::SimulatorConfig table = history;
    table.antenna.receive.type = sim::AntennaType::table;
    table.antenna.receive.table = {1.0e10, axis, axis, unit, none, {1.0, 0.0}, {0.0, 0.0}};
    table.antenna.nominal_rx_jones = {{{1.0, 0.0}, {0.0, 0.0}}};
    Simulator with_table;
    ok(with_table.setup(table), with_table, "setup with history and a receive table");
    ok(with_table.update_targets(base.targets()), with_table, "update_targets");
    ok(with_table.execute(), with_table, "dwell with history and a receive table");
    require(nontrivial(typed_dwell(with_table)), "the history dwell with a receive table is empty");
  }

  std::int64_t step_of(std::int64_t history);
  std::string history_blocks(std::int64_t size, std::int64_t history, std::int64_t epoch);

  // A receiver phase error on dwells 0 and 1, in polynomial and table mode and with jitter:
  // each dwell equals a reference that authors the effect for that dwell's transmission IDs
  // (1 to 64 at dwell 0, 65 to 128 at dwell 1, after the offset max(T) = 64).
  void phase_error() {
    Base base;
    std::vector<double> table;
    for (int i = 0; i < 64; ++i) table.push_back(0.05 * i - 0.002 * i * i);
    const auto ids = [](std::int64_t first) {
      std::string text = "[";
      for (std::int64_t i = 0; i < 64; ++i) text += (i ? ", " : "") + std::to_string(first + i);
      return text + "]";
    };
    struct Case {
      const char* name;
      sim::PhaseError error;
      bool jitter;
    };
    const Case cases[] = {
        {"polynomial", sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.3}, false},
        {"table",
         sim::PhaseError{.mode = sim::PhaseErrorMode::table,
                         .phase_rad = table,
                         .source_id = "residual"},
         false},
        {"polynomial, jittered", sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.3}, true}};
    for (const Case& c : cases) {
      sim::SimulatorConfig config = base.config();
      config.receiver.phase_error = c.error;
      if (c.jitter) {
        config.timing.jitter_bound_s = 2.0e-6;
        config.timing.jitter_seed = 9;
      }
      Simulator simulator;
      ok(simulator.setup(config), simulator, std::string(c.name) + ": setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      std::vector<Dwell> typed;
      for (int k = 0; k < 2; ++k) {
        ok(simulator.execute(), simulator, std::string(c.name) + ": dwell " + std::to_string(k));
        typed.push_back(typed_dwell(simulator));
      }
      for (int k = 0; k < 2; ++k) {
        const std::int64_t first = 1 + 64 * k;
        const std::string params =
            c.error.mode == sim::PhaseErrorMode::table
                ? "{mode: table, transmission_ids: " + ids(first) +
                      ", phase_rad: " + reals_text(table) + ", source_id: residual}"
                : "{mode: polynomial, first_transmission_id: " + std::to_string(first) +
                      ", transmission_count: 64, quadratic_rad: 0.4, cubic_rad: -0.3}";
        Overrides edits = dwell_overrides(k, kEpoch + k * 6400000, 64);
        edits.push_back({"models.receiver_phase",
                         "{type: curf.simulation.receiver.phase_error, params: " + params + "}"});
        edits.push_back({"stages.receive.models.effects", "[receiver_noise, receiver_phase]"});
        if (c.jitter) {
          edits.push_back({"models.timeline.params.timing.jitter_bound_s", "2.0e-06"});
          edits.push_back({"models.timeline.params.timing.jitter_seed", "9"});
        }
        same(typed[std::size_t(k)],
             run_reference(edits, 64, 1, 256).front(),
             std::string(c.name) + ": dwell " + std::to_string(k));
      }
      require(typed[0].iq != typed[1].iq, std::string(c.name) + ": the dwells are equal");
      std::printf(
          "phase error %s: dwells 0 and 1 equal references authored for IDs 1-64 and "
          "65-128\n",
          c.name);
    }

    // Custom base IDs, not contiguous and not sorted (2 + 3 ((37 i) mod 64), max(T) = 191), in
    // table and polynomial mode; and history pulses (two, three fills, max(T) = 67) with the
    // default IDs. Dwell k's effect lists the IDs T + k max(T) in pulse order.
    std::vector<std::int64_t> custom;
    for (std::int64_t i = 0; i < 64; ++i) custom.push_back(2 + (i * 37) % 64 * 3);
    const auto listed = [](const std::vector<std::int64_t>& base, std::int64_t offset) {
      std::string text = "[";
      for (std::size_t i = 0; i < base.size(); ++i)
        text += (i ? ", " : "") + std::to_string(base[i] + offset);
      return text + "]";
    };
    struct IdCase {
      const char* name;
      sim::PhaseError error;
      bool custom_ids;
      bool history;
    };
    const IdCase id_cases[] = {{"table, custom IDs",
                                sim::PhaseError{.mode = sim::PhaseErrorMode::table,
                                                .phase_rad = table,
                                                .source_id = "residual"},
                                true,
                                false},
                               {"polynomial, custom IDs",
                                sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.3},
                                true,
                                false},
                               {"polynomial, history pulses",
                                sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.3},
                                false,
                                true}};
    const double lookback = (2.0 + 1.0 - 1.0e-6) / 10000.0;
    for (const IdCase& c : id_cases) {
      sim::SimulatorConfig config = base.config();
      config.receiver.phase_error = c.error;
      if (c.custom_ids) config.timing.transmission_ids = custom;
      if (c.history) {
        config.timing.history_pulses = 2;
        config.advanced.pulses_per_block = 32;
      }
      Simulator simulator;
      ok(simulator.setup(config), simulator, std::string(c.name) + ": setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      std::vector<Dwell> typed;
      for (int k = 0; k < 2; ++k) {
        ok(simulator.execute(), simulator, std::string(c.name) + ": dwell " + std::to_string(k));
        typed.push_back(typed_dwell(simulator));
      }
      const std::int64_t step = c.custom_ids ? 191 : c.history ? step_of(2) : 64;
      for (int k = 0; k < 2; ++k) {
        const std::int64_t offset = k * step, epoch = kEpoch + k * 6400000;
        Overrides edits = identity_overrides(1 + k, offset, epoch, c.history ? 0 : 1);
        if (c.custom_ids) {
          edits.push_back({"models.timeline.params.timing",
                           "{mode: fixed_prf, pulse_count: 64, start_time_s: 0.0, prf_hz: "
                           "10000.0}"});
          edits.push_back({"models.timeline.params.transmission_ids", listed(custom, 0)});
        }
        if (c.history) {
          edits.push_back({"models.timeline.params.timing",
                           "{mode: fixed_prf, pulse_count: 64, start_time_s: 0.0, prf_hz: "
                           "10000.0, fill_count: 3, lookback_s: " +
                               real(lookback) + ", first_transmission_id: 1}"});
          edits.push_back({"execution.work_limits.max_carriers", "4480"});
          edits.push_back({"execution.blocks", history_blocks(32, 2, epoch)});
        }
        const std::string params =
            c.error.mode == sim::PhaseErrorMode::table
                ? "{mode: table, transmission_ids: " + listed(custom, offset) +
                      ", phase_rad: " + reals_text(table) + ", source_id: residual}"
            : c.custom_ids
                ? "{mode: polynomial, transmission_ids: " + listed(custom, offset) +
                      ", quadratic_rad: 0.4, cubic_rad: -0.3}"
                : "{mode: polynomial, first_transmission_id: " + std::to_string(1 + offset) +
                      ", transmission_count: 64, quadratic_rad: 0.4, cubic_rad: -0.3}";
        edits.push_back({"models.receiver_phase",
                         "{type: curf.simulation.receiver.phase_error, params: " + params + "}"});
        edits.push_back({"stages.receive.models.effects", "[receiver_noise, receiver_phase]"});
        const std::string text = c.history ? reference_without_plan() : reference_yaml();
        same(typed[std::size_t(k)],
             run_reference_text(text, edits, 64, 1, 256, {}, kEpoch, 0).front(),
             std::string(c.name) + ": dwell " + std::to_string(k));
      }
      require(typed[0].iq != typed[1].iq, std::string(c.name) + ": the dwells are equal");
      std::printf("phase error %s: dwells 0 and 1 equal references authored for their IDs\n",
                  c.name);
    }
  }

  namespace detail = curf::simulator_detail;

  const char* route_name(detail::Route route) {
    switch (route) {
      case detail::Route::prepared:
        return "prepared";
      case detail::Route::in_place:
        return "in place";
      case detail::Route::rebuilt:
        return "rebuilt";
    }
    return "?";
  }

  detail::DwellRecord record_of(const Simulator& simulator) {
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record), "dwell_record");
    return record;
  }

  void probe(Simulator& simulator, const detail::Probe& value) {
    require(detail::set_probe(simulator, value), "set_probe");
  }

  // Targets and a platform on one long knot grid (8 knots over 350 ms around the epoch):
  // straight tracks with a slow curve, half of the targets with velocities and half derived.
  struct Tracks {
    std::vector<double> times{-0.01, 0.04, 0.09, 0.14, 0.19, 0.24, 0.29, 0.34};
    std::vector<std::vector<std::array<double, 3>>> positions, velocities;
    std::vector<sim::TargetTrajectory> list;
    std::vector<std::array<double, 3>> platform_position, platform_velocity;
    std::vector<std::array<double, 4>> platform_attitude;

    // `count` targets from index `first`; `drift` changes the tracks and the platform.
    Tracks(std::size_t count, std::size_t first = 0, double drift = 0) {
      positions.resize(count);
      velocities.resize(count);
      for (std::size_t n = 0; n < count; ++n) {
        const double i = static_cast<double>(n + first);
        const std::array<double, 3> v{20.0 - 7.0 * i + drift, -50.0 + 11.0 * i, 0.5 * i};
        for (const double t : times) {
          positions[n].push_back({500.0 + 140.0 * i + v[0] * t + 30.0 * t * t,
                                  25.0 * i - 300.0 + v[1] * t,
                                  10.0 + v[2] * t});
          velocities[n].push_back({v[0] + 60.0 * t, v[1], v[2]});
        }
        sim::TargetTrajectory target;
        target.id = static_cast<std::int64_t>(n + first) + 1;
        target.rcs_sqm = 4.0 + i;
        target.fluctuation = static_cast<sim::Fluctuation>((n + first) % 5);
        target.coefficient = {std::cos(0.3 * i), std::sin(0.3 * i)};
        target.position_m = positions[n];
        if ((n + first) % 2 == 0) target.velocity_m_s = velocities[n];
        list.push_back(target);
      }
      const double yaw = 0.01 + 0.02 * drift;
      for (const double t : times) {
        platform_position.push_back({5.0 * t + drift * t, -drift * t, 0.0});
        platform_velocity.push_back({5.0 + drift, -drift, 0.0});
        platform_attitude.push_back({std::cos(yaw / 2), 0.0, 0.0, std::sin(yaw / 2)});
      }
    }
    Tracks(const Tracks&) = delete;
    Tracks& operator=(const Tracks&) = delete;
    sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, list}; }
    sim::PlatformTrajectory platform() const {
      return {{Epoch{kEpoch}, times}, platform_position, platform_velocity, platform_attitude};
    }
  };

  // One scripted sequence of dwells: no-change dwells, targets up, down, to zero and back, a
  // platform update, same-length chips, an explicit start after a gap, the pulse count
  // shrinking and growing, a receiver change and a beam change.
  struct Sequence {
    std::vector<Dwell> dwells;
    std::vector<detail::DwellRecord> records;
  };

  // The sequence with the test probe `setting` (and the IDs recorded) from the first dwell on.
  // With `refusals`, two refused execute() calls precede dwell 2: one refused by the knot
  // coverage check (target knots that end 1 ms into the dwell), one refused by the pipeline at
  // the prepare of its rebuild (windows of 2^31-1 samples, which no block plan fits). Neither
  // dwell counts: the sequence's dwells are the same.
  Sequence run_sequence(detail::Probe setting, bool refusals = false) {
    Base base;
    const Tracks three(3), two(2, 3), four(4, 1, 2.0), moved(3, 0, 1.0);
    const std::vector<std::array<double, 2>> code = p4_chips();
    sim::SimulatorConfig config = base.config();
    const Tracks start_tracks(1);
    std::vector<sim::Platform> platforms{base.platforms.front()};
    platforms.front().trajectory = start_tracks.platform();
    config.platforms = platforms;
    config.antenna.transmit = {.type = sim::AntennaType::analytic,
                               .family = sim::PatternFamily::gaussian,
                               .az_beamwidth_rad = 0.9,
                               .el_beamwidth_rad = 0.9,
                               .power_gain = 1000.0};
    config.antenna.receive = config.antenna.transmit;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    setting.record_ids = true;
    probe(simulator, setting);
    Sequence sequence;
    const auto run = [&](const std::string& label, std::optional<Epoch> start = std::nullopt) {
      ok(start ? simulator.execute(*start) : simulator.execute(), simulator, label);
      sequence.dwells.push_back(typed_dwell(simulator));
      sequence.records.push_back(record_of(simulator));
    };
    run("dwell 0, nothing pending");
    run("dwell 1, no change");
    if (refusals) {
      const std::vector<double> short_times{0.0, 0.001};
      const std::vector<std::array<double, 3>> rows{{1000.0, 0.0, 0.0}, {1000.0, 0.0, 0.0}};
      sim::TargetTrajectory target;
      target.id = 1;
      target.position_m = rows;
      const std::vector<sim::TargetTrajectory> list{target};
      ok(simulator.update_targets({{Epoch{kEpoch}, short_times}, list}),
         simulator,
         "targets that do not cover dwell 2");
      const Status uncovered = simulator.execute();
      require(uncovered.code == StatusCode::invalid_argument &&
                  std::string(simulator.last_error().path) == "targets.times",
              "execute() with uncovered knots was not refused at targets.times: " +
                  describe(uncovered, simulator.last_error()));
      const std::string first_refusal = describe(uncovered, simulator.last_error());
      sim::Timing large = base.timing();
      large.samples = std::numeric_limits<std::int32_t>::max();
      ok(simulator.update_timing(large), simulator, "windows of 2^31-1 samples");
      ok(simulator.update_targets(three.update()), simulator, "three targets");
      // The rebuild's prepare refuses it: the executor's work limit at "$.execution".
      const Status beyond = simulator.execute();
      require(beyond.code == StatusCode::work_limit &&
                  std::string(simulator.last_error().path) == "$.execution" &&
                  std::string(beyond.message) == "the pipeline does not fit its budgets or plan",
              "a rebuild with windows of 2^31-1 samples was not refused by its prepare: " +
                  describe(beyond, simulator.last_error()));
      std::printf("refused before dwell 2: %s; then %s\n",
                  first_refusal.c_str(),
                  describe(beyond, simulator.last_error()).c_str());
      ok(simulator.update_timing(base.timing()), simulator, "the timing back");
    }
    ok(simulator.update_targets(three.update()), simulator, "three targets");
    run("dwell 2, three targets");
    ok(simulator.update_targets(four.update()), simulator, "four targets");
    ok(simulator.update_platform(moved.platform()), simulator, "platform");
    sim::Waveform waveform = base.waveform();
    waveform.chips = code;
    ok(simulator.update_waveform(waveform), simulator, "chips");
    run("dwell 3, four targets, platform and chips");
    ok(simulator.update_targets(two.update()), simulator, "two targets");
    run("dwell 4, two targets");
    ok(simulator.update_targets({}), simulator, "no targets");
    Epoch next{};
    double duration_s = 0;
    ok(simulator.next_dwell(next, duration_s), simulator, "next_dwell");
    run("dwell 5, no targets after a gap", Epoch{next.gps_ns + 777777});
    ok(simulator.update_targets(moved.update()), simulator, "three targets again");
    run("dwell 6, three targets again");
    sim::Timing timing = base.timing();
    timing.pulses = 48;
    ok(simulator.update_timing(timing), simulator, "48 pulses");
    run("dwell 7, 48 pulses");
    timing.pulses = 80;
    ok(simulator.update_timing(timing), simulator, "80 pulses");
    run("dwell 8, 80 pulses");
    run("dwell 9, no change");
    sim::Receiver receiver;
    receiver.noise = sim::Noise{.mode = sim::NoiseMode::rms, .rms_sqrt_w = 2e-6};
    receiver.gain = 2.0;
    ok(simulator.update_receiver(receiver), simulator, "receiver");
    run("dwell 10, receiver");
    ok(simulator.update_beam({0.05, 0.0}), simulator, "beam");
    run("dwell 11, beam");
    run("dwell 12, no change");
    return sequence;
  }

  void equivalence() {
    const Sequence in_place = run_sequence({});
    const Sequence rebuilt = run_sequence({.force_rebuild = true});
    using detail::Route;
    const std::vector<Route> expected{Route::prepared,
                                      Route::in_place,
                                      Route::in_place,
                                      Route::in_place,
                                      Route::in_place,
                                      Route::in_place,
                                      Route::in_place,
                                      Route::rebuilt,
                                      Route::rebuilt,
                                      Route::in_place,
                                      Route::rebuilt,
                                      Route::rebuilt,
                                      Route::in_place};
    require(in_place.dwells.size() == expected.size(), "the sequence length differs");
    for (std::size_t k = 0; k < expected.size(); ++k) {
      const std::string label = "dwell " + std::to_string(k);
      std::printf("%s: %s%s%s\n",
                  label.c_str(),
                  route_name(in_place.records[k].route),
                  in_place.records[k].reason.empty() ? "" : " - ",
                  in_place.records[k].reason.c_str());
      require(in_place.records[k].route == expected[k],
              label + " ran " + route_name(in_place.records[k].route) + ", expected " +
                  route_name(expected[k]) + " (" + in_place.records[k].reason + ")");
      require(rebuilt.records[k].route == Route::rebuilt, label + " was not rebuilt when forced");
      same(in_place.dwells[k], rebuilt.dwells[k], label + " in place against rebuilt");
      // Dwells 0, 1 and 5 have no target; every other one carries the targets' signal.
      if (k != 0 && k != 1 && k != 5) signal_present(in_place.dwells[k], label);
      require(in_place.records[k].collection_id == rebuilt.records[k].collection_id &&
                  in_place.records[k].id_offset == rebuilt.records[k].id_offset &&
                  in_place.records[k].transmission_ids == rebuilt.records[k].transmission_ids,
              label + ": the identity differs");
      require(in_place.records[k].collection_id == 1 + static_cast<std::int64_t>(k),
              label + ": collection ID is not 1 + k");
    }
    // The dwells differ from each other (the comparison sees the updates).
    require(in_place.dwells[2].iq != in_place.dwells[3].iq, "dwells 2 and 3 are equal");
  }

  // The route of a pipeline that cannot be re-armed: the sequence of dwell.equivalence with the
  // prepared pipeline marked as unable to re-arm (test probe, as rearm_blocker reports it for a
  // configuration). The first dwell runs the prepared pipeline; every later one is rebuilt for
  // that reason alone, whatever else changed, with the same identity (collection ID, ID offset
  // and every listed transmission ID) as the normal route and the same bytes, noise included.
  void rebuild_route() {
    const Sequence normal = run_sequence({});
    const Sequence rebuilt = run_sequence({.cannot_rearm = true});
    const std::string reason = "the test probe marked the pipeline as unable to re-arm";
    require(normal.dwells.size() == rebuilt.dwells.size(), "the sequence length differs");
    for (std::size_t k = 0; k < normal.dwells.size(); ++k) {
      const std::string label = "dwell " + std::to_string(k);
      const detail::DwellRecord& record = rebuilt.records[k];
      const detail::Route expected = k == 0 ? detail::Route::prepared : detail::Route::rebuilt;
      require(record.route == expected && (k == 0 || record.reason == reason),
              label + " ran " + route_name(record.route) + " (" + record.reason + "), expected " +
                  route_name(expected));
      same(rebuilt.dwells[k], normal.dwells[k], label + " rebuilt every dwell against normal");
      require(record.collection_id == normal.records[k].collection_id &&
                  record.id_offset == normal.records[k].id_offset &&
                  record.window_ids == normal.records[k].window_ids &&
                  record.transmission_ids == normal.records[k].transmission_ids,
              label + ": the identity differs");
      require(normal.dwells[k].noise_power > 0, label + ": the dwell has no noise");
    }
    std::printf("%zu dwells rebuilt for every dwell after the first equal the normal route\n",
                normal.dwells.size());
    // The same route with a refused execute() and a refused rebuild before dwell 2: every
    // dwell, its identity included, is what it is without the refusals.
    const Sequence refused = run_sequence({.cannot_rearm = true}, true);
    require(refused.dwells.size() == normal.dwells.size(), "the sequence length differs");
    for (std::size_t k = 0; k < normal.dwells.size(); ++k) {
      const std::string label = "dwell " + std::to_string(k) + " after refusals";
      const detail::DwellRecord& record = refused.records[k];
      require(record.route == (k == 0 ? detail::Route::prepared : detail::Route::rebuilt),
              label + " ran " + route_name(record.route) + " (" + record.reason + ")");
      same(refused.dwells[k], normal.dwells[k], label + " against normal");
      require(record.collection_id == normal.records[k].collection_id &&
                  record.id_offset == normal.records[k].id_offset &&
                  record.window_ids == normal.records[k].window_ids &&
                  record.transmission_ids == normal.records[k].transmission_ids,
              label + ": the identity differs");
    }
    std::printf(
        "with a refused execute() and a refused rebuild before dwell 2, the %zu dwells "
        "and their identities are unchanged\n",
        refused.dwells.size());
  }

  // Bytes of windows [first, first + count) of a single-channel dwell.
  std::vector<unsigned char> windows(const Dwell& dwell, std::int64_t first, std::int64_t count) {
    const std::size_t row = static_cast<std::size_t>(dwell.samples) * 8;
    return {dwell.iq.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(first) * row),
            dwell.iq.begin() +
                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(first + count) * row)};
  }

  void noise() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.platforms = {};
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    probe(simulator, {.record_ids = true});
    ok(simulator.execute(), simulator, "dwell 0");
    const Dwell first = typed_dwell(simulator);
    std::vector<detail::DwellRecord> records{record_of(simulator)};
    sim::Timing timing = base.timing();
    timing.pulses = 48;
    ok(simulator.update_timing(timing), simulator, "48 pulses");
    ok(simulator.execute(), simulator, "dwell 1");
    const Dwell second = typed_dwell(simulator);
    records.push_back(record_of(simulator));
    // Transmission IDs T + k max(T of the current timing) would give dwell 1 the IDs 49 to 96,
    // so its first 16 windows would repeat the noise of dwell 0's last 16.
    for (std::int64_t w = 0; w < 16; ++w)
      require(windows(second, w, 1) != windows(first, 48 + w, 1),
              "dwell 1 window " + std::to_string(w) + " repeats dwell 0's noise");
    require(records[1].window_ids.front() == 65 && records[1].window_ids.back() == 112,
            "dwell 1 does not continue the IDs after dwell 0's 64");
    // More timing changes, with fill pulses: no ID is ever listed by two dwells.
    timing.pulses = 80;
    ok(simulator.update_timing(timing), simulator, "80 pulses");
    ok(simulator.execute(), simulator, "dwell 2");
    records.push_back(record_of(simulator));
    timing.pulses = 64;
    timing.history_pulses = 2;
    ok(simulator.update_timing(timing), simulator, "history pulses");
    ok(simulator.execute(), simulator, "dwell 3");
    records.push_back(record_of(simulator));
    timing.history_pulses = 0;
    timing.transmission_ids = {};
    timing.pulses = 32;
    ok(simulator.update_timing(timing), simulator, "32 pulses");
    ok(simulator.execute(), simulator, "dwell 4");
    records.push_back(record_of(simulator));
    ok(simulator.execute(), simulator, "dwell 5");
    records.push_back(record_of(simulator));
    std::vector<std::int64_t> all;
    for (const detail::DwellRecord& record : records) {
      require(!record.transmission_ids.empty(), "a dwell recorded no transmission ID");
      all.insert(all.end(), record.transmission_ids.begin(), record.transmission_ids.end());
    }
    const std::size_t listed = all.size();
    std::sort(all.begin(), all.end());
    require(std::adjacent_find(all.begin(), all.end()) == all.end(),
            "a transmission ID was used by two dwells");
    // Dwell 3 lists its 64 pulses and the two fills its look-back reaches (the third fill
    // precedes it); the offsets follow max(T) of each timing, all three fills included.
    require(records[3].transmission_ids.size() == 66, "dwell 3 does not list 66 IDs");
    require(records[2].id_offset == 64 + 48 && records[3].id_offset == 64 + 48 + 80 &&
                records[4].id_offset == 64 + 48 + 80 + 67 &&
                records[5].id_offset == 64 + 48 + 80 + 67 + 32,
            "the running offsets differ from the sum of max(T)");
    std::printf("%zu transmission IDs over %zu dwells, none repeated\n", listed, records.size());
  }

  // max(T) of the base timing with `history` history pulses: 64 pulses plus the fills.
  std::int64_t step_of(std::int64_t history) { return 64 + (history ? history + 1 : 0); }

  // The authored blocks of 64 pulses in blocks of `size`; the timeline gives each its history
  // rows.
  std::string history_blocks(std::int64_t size, std::int64_t /*history*/, std::int64_t epoch) {
    std::string text = "[";
    for (std::int64_t first = 0, index = 0; first < 64; first += size, ++index)
      text += std::string(index ? ", " : "") + "{block_index: " + std::to_string(index) +
              ", window_begin: " + std::to_string(first) +
              ", window_count: " + std::to_string(size) +
              ", epoch_gps_ns: " + std::to_string(epoch) +
              ", scenario_id: 1, receiver_id: 7, presence: 0, scene_version: 1, "
              "provenance_hash: 4660}";
    return text + "]";
  }

  // Dwells 1 and 2 of three variants run in place (re-armed twice), each against the
  // reference re-armed alike and against a fresh reference configured for that dwell.
  void identity() {
    Base base;
    struct Variant {
      std::string name;
      std::function<void(sim::SimulatorConfig&)> typed;
      std::string text;
      Overrides overrides;
      std::int64_t step = 64;
      double duration_s = 0.0064;
    };
    const std::vector<double> pattern{1.0e-4, 1.25e-4};
    const double lookback = (2.0 + 1.0 - 1.0e-6) / 10000.0;
    std::vector<Variant> variants;
    variants.push_back({"history pulses",
                        [](sim::SimulatorConfig& c) {
                          c.timing.history_pulses = 2;
                          c.advanced.pulses_per_block = 32;
                        },
                        reference_without_plan(),
                        {{"models.timeline.params.timing",
                          "{mode: fixed_prf, pulse_count: 64, start_time_s: 0.0, prf_hz: 10000.0, "
                          "fill_count: 3, lookback_s: " +
                              real(lookback) + ", first_transmission_id: 1}"},
                         {"execution.work_limits.max_carriers", "4480"}},
                        step_of(2)});
    variants.push_back({"jitter",
                        [](sim::SimulatorConfig& c) {
                          c.timing.jitter_bound_s = 2.0e-6;
                          c.timing.jitter_seed = 9;
                        },
                        reference_yaml(),
                        {{"models.timeline.params.timing.jitter_bound_s", "2.0e-06"},
                         {"models.timeline.params.timing.jitter_seed", "9"}}});
    variants.push_back({"staggered PRI",
                        [&pattern](sim::SimulatorConfig& c) {
                          c.timing.prf_hz = 0;
                          c.timing.pri_pattern_s = pattern;
                        },
                        reference_yaml(),
                        {{"models.timeline.params.timing",
                          "{mode: staggered_pri, pulse_count: 64, start_time_s: 0.0, "
                          "pri_pattern_s: [1.0e-4, 1.25e-4], first_transmission_id: 1}"}},
                        64,
                        0.0072});
    for (const Variant& variant : variants) {
      sim::SimulatorConfig config = base.config();
      variant.typed(config);
      Simulator simulator;
      ok(simulator.setup(config), simulator, variant.name + " setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      std::vector<Dwell> typed;
      for (int k = 0; k < 3; ++k) {
        ok(simulator.execute(), simulator, variant.name + " dwell " + std::to_string(k));
        typed.push_back(typed_dwell(simulator));
        if (k > 0)
          require(record_of(simulator).route == detail::Route::in_place,
                  variant.name + ": dwell " + std::to_string(k) + " was not re-armed in place");
      }
      const std::size_t blocks = variant.text == reference_yaml() ? 1 : 2;
      Overrides base_edits = variant.overrides;
      if (blocks == 2) base_edits.push_back({"execution.blocks", history_blocks(32, 2, kEpoch)});
      const std::vector<Dwell> rearmed =
          run_reference_text(variant.text, base_edits, 64, 1, 256, {Rearm{}, Rearm{}}, kEpoch, 0);
      for (int k = 1; k < 3; ++k) {
        const std::string label = variant.name + " dwell " + std::to_string(k);
        same(typed[static_cast<std::size_t>(k)],
             rearmed[static_cast<std::size_t>(k)],
             label + " against the reference's re-arm");
        const std::int64_t epoch = kEpoch + k * std::llround(variant.duration_s * 1e9);
        Overrides fresh = variant.overrides;
        for (const auto& edit :
             identity_overrides(1 + k, k * variant.step, epoch, blocks == 2 ? 0 : 1))
          fresh.push_back(edit);
        if (blocks == 2) fresh.push_back({"execution.blocks", history_blocks(32, 2, epoch)});
        same(typed[static_cast<std::size_t>(k)],
             run_reference_text(variant.text, fresh, 64, 1, 256, {}, kEpoch, 0).front(),
             label + " against a fresh reference");
      }
      std::printf("%s: dwells 1 and 2 equal the re-armed and the fresh reference\n",
                  variant.name.c_str());
    }
  }

  // update_platform (in place) and update_receiver (rebuilt) on later dwells, and targets with
  // a forward-scatter lobe, against references.
  void updates() {
    Base base;
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    const std::vector<double> times{0.0, 0.005, 0.01, 0.015};
    const std::vector<std::array<double, 3>> position{{1.0, 2.0, 0.5},
                                                      {1.1, 2.05, 0.5},
                                                      {1.2, 2.1, 0.5},
                                                      {1.3, 2.2, 0.5}};
    const std::vector<std::array<double, 4>> attitude{{0.9998, 0.0, 0.0, 0.019998666},
                                                      {0.9996, 0.0, 0.01, 0.026},
                                                      {0.9994, 0.0, 0.02, 0.03},
                                                      {0.9990, 0.0, 0.03, 0.035}};
    const Epoch e1{kEpoch + 6400000};
    const sim::PlatformTrajectory moved{{e1, times}, position, {}, attitude};
    ok(simulator.update_platform(moved), simulator, "update_platform");
    ok(simulator.execute(), simulator, "dwell 1");
    const Dwell dwell1 = typed_dwell(simulator);
    require(record_of(simulator).route == detail::Route::in_place,
            "the platform update was not applied in place");
    Overrides fresh = dwell_overrides(1, e1.gps_ns, 64);
    fresh.push_back({"models.platform", platform_yaml(moved)});
    same(dwell1, run_reference(fresh, 64, 1, 256).front(), "dwell 1 after update_platform");
    const std::vector<Dwell> rearmed =
        run_reference({}, 64, 1, 256, {Rearm{std::nullopt, {}, std::nullopt, moved}});
    same(dwell1, rearmed[1], "dwell 1 against the reference's re-arm with the knots");

    sim::Receiver receiver;
    receiver.noise = sim::Noise{.temperature_k = 400.0};
    receiver.gain = 3.0;
    ok(simulator.update_receiver(receiver), simulator, "update_receiver");
    ok(simulator.execute(), simulator, "dwell 2");
    const Dwell dwell2 = typed_dwell(simulator);
    require(record_of(simulator).route == detail::Route::rebuilt, "the receiver did not rebuild");
    fresh = dwell_overrides(2, kEpoch + 2 * 6400000, 64);
    fresh.push_back({"models.platform", platform_yaml(moved)});
    fresh.push_back({"models.receiver_noise.params.noise.temperature_k", "400.0"});
    fresh.push_back(
        {"models.receiver_gain", "{type: curf.simulation.receiver.gain, params: {gain: 3.0}}"});
    fresh.push_back({"stages.receive.models.effects", "[receiver_noise, receiver_gain]"});
    same(dwell2, run_reference(fresh, 64, 1, 256).front(), "dwell 2 after update_receiver");

    // A static platform that gains a trajectory needs the sampled model: a rebuild.
    sim::SimulatorConfig still = base.config();
    still.platforms = {};
    Simulator gaining;
    ok(gaining.setup(still), gaining, "setup with a static platform");
    ok(gaining.update_targets(base.targets()), gaining, "update_targets");
    ok(gaining.execute(), gaining, "dwell 0");
    ok(gaining.update_platform(moved), gaining, "a trajectory for the static platform");
    ok(gaining.execute(), gaining, "dwell 1");
    require(record_of(gaining).route == detail::Route::rebuilt,
            "the static platform gained a trajectory in place");
    same(typed_dwell(gaining), dwell1, "dwell 1 after the static platform gained a trajectory");

    // Forward scatter: the same lobes keep the update in place; other lobes rebuild.
    const auto lobes = [&](bool force, double area) {
      Simulator s;
      ok(s.setup(base.config()), s, "setup");
      probe(s, {.force_rebuild = force});
      std::vector<sim::TargetTrajectory> list = base.target_list;
      list[1].silhouette_area_m2 = 2.0;
      ok(s.update_targets({{Epoch{kEpoch}, base.times}, list}), s, "lobed targets");
      ok(s.execute(), s, "dwell 0");
      list[0].rcs_sqm = 3.0;
      list[1].silhouette_area_m2 = area;
      ok(s.update_targets({{Epoch{kEpoch}, base.times}, list}), s, "lobed targets again");
      ok(s.execute(), s, "dwell 1");
      return std::pair{typed_dwell(s), record_of(s).route};
    };
    const auto [kept, kept_route] = lobes(false, 2.0);
    const auto [kept_rebuilt, ignored] = lobes(true, 2.0);
    require(kept_route == detail::Route::in_place, "unchanged lobes were not kept in place");
    same(kept, kept_rebuilt, "lobed targets in place against rebuilt");
    const auto [changed, changed_route] = lobes(false, 5.0);
    require(changed_route == detail::Route::rebuilt, "changed lobes did not rebuild");
    require(changed.iq != kept.iq, "the lobe area changed nothing");
  }

  // first_window 5, a three-element array and 1024 pulses (two planned blocks, then blocks of
  // 16): the dwell equals the reference, each block at its window offset in every channel.
  void gather() {
    Base base;
    const std::vector<std::array<double, 3>> offsets{{0.0, -0.01, 0.0},
                                                     {0.0, 0.0, 0.0},
                                                     {0.0, 0.01, 0.0}};
    for (const std::int64_t per_block : {std::int64_t{0}, std::int64_t{16}}) {
      sim::SimulatorConfig config = base.config();
      config.timing.pulses = 1024;
      config.timing.prf_hz = 100000.0;
      config.timing.first_window = 5;
      config.advanced.pulses_per_block = per_block;
      config.antenna.array = sim::ReceiveArray{offsets, std::nullopt};
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      ok(simulator.execute(), simulator, "execute");
      const Dwell typed = typed_dwell(simulator);
      std::string blocks =
          "[{block_index: 0, window_begin: 5, window_count: 1024, "
          "epoch_gps_ns: " +
          std::to_string(kEpoch) +
          ", scenario_id: 1, receiver_id: 7, presence: 0, scene_version: 1, "
          "provenance_hash: 4660}]";
      const Dwell reference =
          run_reference(
              {{"models.timeline.params.timing.pulse_count", "1024"},
               {"models.timeline.params.timing.prf_hz", "100000.0"},
               {"models.timeline.params.first_window", "5"},
               {"execution.blocks", blocks},
               {"execution.memory_plan.pulses_per_block", std::to_string(per_block)},
               {"models.array",
                "{type: curf.simulation.scene.array, params: {rx_offsets_body_m: " +
                    list3(offsets) + "}}"},
               {"stages.schedule.models.array", "array"},
               // The Simulator's work limits: every target slot in every window of a
               // block, per channel.
               {"execution.work_limits.max_carriers",
                std::to_string(
                    std::max<std::int64_t>(4096, 4 * (per_block ? per_block : 512) * 3))}},
              1024,
              3,
              256,
              {},
              kEpoch,
              5)
              .front();
      require(reference.headers.size() == (per_block ? 64u : 2u),
              "the reference ran another partition");
      same(typed, reference, "first_window 5, three channels, " + std::to_string(per_block));
    }
  }

  // Update paths, each dwell against a YAML reference configured for it: a collection_id change
  // after the first dwell (ignored, in place); in-place platform updates that drop and then
  // restore the velocities and attitudes; the platform losing its trajectory (rebuilt); chips
  // changed together with the carrier (rebuilt); and an in-place update whose re-arm is
  // refused (test probe), which falls back to one rebuild with the same dwell.
  void paths() {
    Base base;
    const Tracks tracks(3), later(2, 3);
    sim::SimulatorConfig config = base.config();
    std::vector<sim::Platform> platforms{base.platforms.front()};
    platforms.front().trajectory = tracks.platform();
    config.platforms = platforms;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(tracks.update()), simulator, "update_targets");

    const std::string scene = trajectory_yaml(tracks.update());
    const std::string moving = platform_yaml(tracks.platform());
    const sim::PlatformTrajectory bare{{Epoch{kEpoch}, tracks.times},
                                       tracks.platform_position,
                                       {},
                                       {}};
    const std::string static_platform =
        "{type: curf.simulation.platform.linear, params: {entity_id: 1, "
        "reference_epoch_gps_ns: " +
        std::to_string(kEpoch) +
        ", position_m: [0.0, 0.0, 0.0], velocity_m_s: [0.0, 0.0, 0.0], attitude: [1.0, 0.0, "
        "0.0, 0.0]}}";
    const std::vector<std::array<double, 2>> code = p4_chips();
    struct Step {
      const char* label;
      std::function<void()> update;
      detail::Route route;
      std::string scene, platform;
      Overrides extra;
    };
    sim::Timing renumbered = base.timing();
    renumbered.collection_id = 99;
    sim::Waveform recoded = base.waveform();
    recoded.chips = code;
    recoded.carrier_hz = 9.6e9;
    const std::vector<Step> steps{
        // The targets given after setup() are pending at the first dwell, which rebuilds.
        {"dwell 0", [] {}, detail::Route::rebuilt, scene, moving, {}},
        {"dwell 1, collection_id 99 after the first dwell",
         [&] { ok(simulator.update_timing(renumbered), simulator, "collection_id"); },
         detail::Route::in_place,
         scene,
         moving,
         {}},
        {"dwell 2, platform positions only",
         [&] { ok(simulator.update_platform(bare), simulator, "bare platform"); },
         detail::Route::in_place,
         scene,
         platform_yaml(bare),
         {}},
        {"dwell 3, platform velocities and attitudes again",
         [&] { ok(simulator.update_platform(tracks.platform()), simulator, "full platform"); },
         detail::Route::in_place,
         scene,
         moving,
         {}},
        {"dwell 4, platform loses its trajectory",
         [&] { ok(simulator.update_platform({}), simulator, "static platform"); },
         detail::Route::rebuilt,
         scene,
         static_platform,
         {}},
        {"dwell 5, chips and carrier",
         [&] { ok(simulator.update_waveform(recoded), simulator, "chips and carrier"); },
         detail::Route::rebuilt,
         scene,
         static_platform,
         {{"models.waveform.params.chips", chips_text(code)},
          {"models.timeline.params.carrier_hz", "9600000000.0"}}},
        {"dwell 6, a refused re-arm falls back to a rebuild",
         [&] {
           probe(simulator, {.refuse_rearm = true});
           ok(simulator.update_targets(later.update()), simulator, "later targets");
         },
         detail::Route::rebuilt,
         trajectory_yaml(later.update()),
         static_platform,
         {{"models.waveform.params.chips", chips_text(code)},
          {"models.timeline.params.carrier_hz", "9600000000.0"}}}};
    for (std::size_t k = 0; k < steps.size(); ++k) {
      const Step& step = steps[k];
      step.update();
      ok(simulator.execute(), simulator, step.label);
      const detail::DwellRecord record = record_of(simulator);
      require(record.route == step.route,
              std::string(step.label) + " ran " + route_name(record.route) + " (" + record.reason +
                  ")");
      require(record.collection_id == 1 + static_cast<std::int64_t>(k),
              std::string(step.label) + ": collection ID " + std::to_string(record.collection_id));
      if (k == 6)
        require(record.reason == "the re-arm was refused: the test probe refused the re-arm",
                "the fallback rebuild gives another reason: " + record.reason);
      Overrides edits = dwell_overrides(static_cast<std::int64_t>(k),
                                        kEpoch + static_cast<std::int64_t>(k) * 6400000,
                                        64);
      edits.push_back({"models.scene.params.trajectory", step.scene});
      edits.push_back({"models.platform", step.platform});
      for (const auto& edit : step.extra) edits.push_back(edit);
      same(typed_dwell(simulator), run_reference(edits, 64, 1, 256).front(), step.label);
      std::printf("%s: %s, equals its reference\n", step.label, route_name(record.route));
    }
  }

  // ------------------------------------------------------------------------------------------
  // dwell.initial

  void initial() {
    Base base;
    Moved moved;
    sim::SimulatorConfig config = base.config();
    config.targets = base.targets();
    const Dwell given = initial_agrees(config, "trajectory targets in the configuration");
    signal_present(given, "trajectory targets in the configuration");
    same(given,
         run_reference({}, 64, 1, 256).front(),
         "trajectory targets in the configuration against reference_pd.yaml");
    // Capacities below the targets' needs grow at setup(), as before the first dwell's update.
    sim::SimulatorConfig small = config;
    small.scene.max_targets = 1;
    small.scene.max_knots = 2;
    same(config_start(small, "small capacities"),
         update_start(small, "small capacities"),
         "capacities grown at setup() against the updates' path");

    // Dwell 1 with new targets: in place after a configuration start, as after the updates.
    Simulator from_config;
    ok(from_config.setup(config), from_config, "setup with targets");
    ok(from_config.execute(), from_config, "dwell 0");
    ok(from_config.update_targets(moved.update()), from_config, "update_targets 1");
    ok(from_config.execute(), from_config, "dwell 1");
    expect_route(from_config, detail::Route::in_place, "", "dwell 1 after a configuration start");
    const Dwell later = typed_dwell(from_config);
    Simulator from_updates;
    ok(from_updates.setup(base.config()), from_updates, "setup");
    ok(from_updates.update_targets(base.targets()), from_updates, "update_targets 0");
    ok(from_updates.execute(), from_updates, "dwell 0");
    ok(from_updates.update_targets(moved.update()), from_updates, "update_targets 1");
    ok(from_updates.execute(), from_updates, "dwell 1");
    same(later, typed_dwell(from_updates), "dwell 1 against the updates' path");
    Overrides edits = dwell_overrides(1, kEpoch + 6400000, 64);
    for (const auto& edit : moved.overrides()) edits.push_back(edit);
    same(later, run_reference(edits, 64, 1, 256).front(), "dwell 1 against its reference");

    // An update_targets() before the first dwell replaces the configuration's list.
    Simulator replaced;
    ok(replaced.setup(config), replaced, "setup with targets");
    ok(replaced.update_targets(moved.update()), replaced, "update_targets before dwell 0");
    ok(replaced.execute(), replaced, "dwell 0 with the update");
    expect_route(replaced, detail::Route::rebuilt, kFirstDwellReason, "an update before dwell 0");
    sim::SimulatorConfig moved_config = base.config();
    moved_config.targets = moved.update();
    same(typed_dwell(replaced),
         config_start(moved_config, "the updated targets"),
         "an update before the first dwell replaces the configuration's targets");

    // No targets: absent, an empty list given, and an empty update are the same dwell.
    sim::SimulatorConfig none = base.config();
    const Dwell absent = config_start(none, "no targets");
    none.targets = sim::TargetUpdate{};
    same(config_start(none, "an empty target list"), absent, "an empty list against none");
    same(update_start(none, "an empty update"), absent, "an empty update against none");
    std::printf(
        "initial: targets in the configuration run the prepared pipeline, byte for byte "
        "the updates' dwells\n");
  }

  const std::map<std::string, std::function<void()>> kChecks{
      {"dwell.first", first},
      {"dwell.initial", initial},
      {"dwell.blocks", blocks},
      {"dwell.channels", channels},
      {"dwell.second", second},
      {"dwell.rearm", rearm},
      {"dwell.slow", slow},
      {"dwell.zero_targets", zero_targets},
      {"dwell.jitter", jitter},
      {"dwell.equivalence", equivalence},
      {"dwell.noise", noise},
      {"dwell.identity", identity},
      {"dwell.updates", updates},
      {"dwell.gather", gather},
      {"dwell.phase_error", phase_error},
      {"dwell.paths", paths},
      {"dwell.rebuild_route", rebuild_route}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }
