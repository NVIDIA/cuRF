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
 *   reference, and the next dwell's start); history pulses and their pulse times. Each first
 *   dwell has its targets pending, so it is a restage of the pipeline setup() built
 *   (last_dwell() reports it in place).
 * - dwell.equivalence: forty-two scripted dwells (no change, targets up, down, to zero and
 *   back, targets, platform knots and chips in one dwell, a start after a gap, the pulse count
 *   down (in place) and up beyond capacity.max_pulses, a receiver change, a beam in azimuth, a
 *   receiver gain with targets, a beam in elevation with targets and platform knots, the beam
 *   back to zero with another gain, a gain with another receiver field, the carrier, the peak
 *   power with targets, the transmit loss with chips and a beam, a receiver phase error, then a
 *   carrier, gain and targets with it, a PRF with it, a pulse count with it, the phase error
 *   removed, a staggered PRI with a range gate start and targets, jitter with a pulse count
 *   within the raised capacity, listed IDs of another count with a beam, a count beyond the
 *   capacity, then a PRF and a count within the raised one, then a chip duration and support
 *   origin, codes of other lengths within and beyond capacity.max_chips, a polyphase family and
 *   another polyphase code, polarized antennas with a four-element array and targets, a beam
 *   with them, and the analytic antennas again) each take the expected route
 *   (prepared, in place or rebuilt) and equal the same dwells with every dwell rebuilt (test
 *   probe), with the same identity (transmission IDs included); collection ID 1 + k; the
 *   dwells with targets carry their signal.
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
 * - dwell.paths: the first dwell with targets pending (in place), a collection_id change after
 *   the first dwell (ignored, in place), in-place platform updates without and then with
 *   velocities and attitudes, the platform losing its trajectory, chips changed with the
 *   carrier (in place), and a refused re-arm (test probe) falling back to a rebuild; every dwell
 *   against a YAML reference configured for it.
 * - dwell.rebuild_route: the sequence of dwell.equivalence with the pipeline marked as unable to
 *   re-arm (test probe): the first dwell runs as prepared, every later one is rebuilt for that
 *   reason, and each equals the normal route's dwell byte for byte (noise included) with the
 *   same collection ID, ID offset and transmission IDs. Then the same route with an execute()
 *   refused for uncovered target knots and one refused at the rebuild's prepare (windows
 *   of 2^31-1 samples) before dwell 2: every dwell and its identity are unchanged.
 * - dwell.initial: the three trajectory targets in SimulatorConfig::targets: the first dwell
 *   runs the pipeline setup() prepared and equals, byte for byte, setup() without them followed
 *   by update_targets() (a restage of the first dwell) and reference_pd.yaml; with capacities too
 *   small for them (grown at setup()) it equals the updates' path with the same capacities.
 *   Dwell 1 with new targets by update_targets() runs in place and equals the updates' path and
 *   its reference; an update_targets() before the first dwell replaces the configuration's list
 *   (a restage). A configuration without targets runs as prepared and equals one with an empty
 *   target list given and setup() followed by an empty update_targets().
 * - dwell.routes: last_dwell() before setup, before the first dwell, as prepared, in place (a
 *   beam, a range gate start, a receiver gain, a chip duration and a shorter code among them)
 *   and for each rebuild reason a test can reach (the timing rebuild reasons other than the
 *   samples are in simulator.timing.routes, the stepped-FM step count in
 *   simulator.waveform.codes), each
 *   against the test record; a refused execute() leaves the report, a failure is returned,
 *   setup() clears it.
 * - dwell.unread: for every waveform family, noise mode and phase-error mode, a change to the
 *   fields it does not read gives the dwell without the change (in place); a change to a
 *   waveform field it reads is in place, one to a noise or phase-error field rebuilds (and
 *   changes the phase-error dwell); likewise the jitter seed without jitter,
 * a -0.0 jitter bound, a -0.0 beam and the beam with isotropic antennas; a jitter bound, and the
 * seed under one, are read (in place, and they move the pulse times); a turned beam with
 * analytic antennas is in place and changes the dwell; a filter's ripple_db outside chebyshev1 is
 * still refused.
 * - dwell.transmit: a carrier, a peak power, a transmit loss and all three in place, each
 *   against a reference configured for that dwell (noise power included) and changing the
 *   dwell; pending before the first dwell (a restage); with a receive array, history pulses,
 *   jitter, the direct path and polarized antennas, and combined with targets, knots, a beam
 *   and a gain, against the same dwells rebuilt; a moving target's pulse-to-pulse phase is
 *   -4 pi f v PRI / c and scales with the carrier.
 * - dwell.phase_changes: with a receiver phase error, targets, a beam, a gain and a carrier
 *   changed in place against the same dwells rebuilt; a phase-error parameter change rebuilds.
 * - dwell.route_bistatic, dwell.route_sar, dwell.route_clutter: in the bistatic pulse-Doppler
 *   geometry, SAR in the time domain and pulse-Doppler with land clutter, parameter changes
 *   applied in place (a beam of each side, a carrier, a PRF, a gain; with clutter a peak power,
 *   a PRF and a beam) equal, byte for byte, the same dwells rebuilt (test probe); with land
 *   clutter a carrier, a range gate start and a waveform change rebuild with their reasons.
 */
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numbers>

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

  // The last dwell was applied in place: for a first dwell with updates pending, a restage of
  // the pipeline setup() built.
  void applied_in_place(const Simulator& simulator, const std::string& label) {
    sim::DwellReport report;
    ok(simulator.last_dwell(report), simulator, label + ": last_dwell");
    require(report.route == sim::DwellRoute::in_place,
            label + " was not applied in place (" + report.reason + ")");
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
    // The targets were pending at the first execute(): a restage of the jittered pipeline.
    applied_in_place(simulator, "the jittered first dwell");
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
    applied_in_place(stagger, "the staggered first dwell");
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
    applied_in_place(with_history, "the first dwell with history pulses");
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
  // (1 to 64 at dwell 0, 65 to 128 at dwell 1, after the offset max(T) = 64). Dwell 0 (targets
  // pending) is a restage and dwell 1 a re-arm: both in place.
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
        applied_in_place(simulator, std::string(c.name) + ": dwell " + std::to_string(k));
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
        applied_in_place(simulator, std::string(c.name) + ": dwell " + std::to_string(k));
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
  // shrinking and growing, a receiver change, beam changes (in azimuth; in elevation, which
  // tilts the patterns, with targets and knots; back to zero), receiver gains (alone with
  // targets, with the beam, and with another receiver field), the carrier, the peak power (with
  // targets) and the transmit loss (with chips and a beam), a receiver phase error (a
  // rebuild, then in place, with a carrier, a gain and targets), and timing changes (a PRF,
  // a staggered PRI, a range gate start, jitter, pulse counts within and beyond
  // capacity.max_pulses, listed IDs), and waveform changes (a chip duration and support
  // origin, codes of other lengths within and beyond capacity.max_chips, a family switch and
  // another polyphase code), and antenna updates (polarized patterns with a receive array, a
  // beam with them, and the analytic patterns again).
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
    receiver.gain = 3.5;
    ok(simulator.update_receiver(receiver), simulator, "gain");
    ok(simulator.update_targets(four.update()), simulator, "targets with the gain");
    run("dwell 13, gain and targets");
    // A beam steered in elevation tilts the patterns (they become polarized), with new
    // targets and platform knots in the same dwell.
    ok(simulator.update_beam({-0.1, 0.08}), simulator, "tilting beam");
    ok(simulator.update_targets(three.update()), simulator, "targets with the beam");
    ok(simulator.update_platform(start_tracks.platform()), simulator, "platform with the beam");
    run("dwell 14, beam in elevation, targets and platform");
    // Back to zero, with another gain.
    ok(simulator.update_beam({0.0, 0.0}), simulator, "beam back to zero");
    receiver.gain = 0.5;
    ok(simulator.update_receiver(receiver), simulator, "gain with the beam");
    run("dwell 15, beam back to zero and gain");
    // A gain together with another receiver field rebuilds.
    receiver.gain = 2.0;
    receiver.noise->rms_sqrt_w = 3e-6;
    ok(simulator.update_receiver(receiver), simulator, "gain and noise");
    run("dwell 16, gain and noise");
    run("dwell 17, no change");
    // The carrier, then the peak power with targets, then the transmit loss with chips and a
    // beam: the timeline's values, in place.
    sim::Waveform transmit = waveform;
    transmit.carrier_hz = 9.6e9;
    ok(simulator.update_waveform(transmit), simulator, "carrier");
    run("dwell 18, carrier");
    transmit.peak_power_w = 150.0;
    ok(simulator.update_waveform(transmit), simulator, "peak power");
    ok(simulator.update_targets(two.update()), simulator, "targets with the power");
    run("dwell 19, peak power and targets");
    transmit.tx_loss = 1.5;
    transmit.chips = base.waveform().chips;
    ok(simulator.update_waveform(transmit), simulator, "loss and chips");
    ok(simulator.update_beam({0.02, 0.0}), simulator, "beam with the loss");
    run("dwell 20, transmit loss, chips and beam");
    // A receiver phase error rebuilds once; then it stays in place.
    receiver.phase_error = sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.3};
    ok(simulator.update_receiver(receiver), simulator, "phase error");
    run("dwell 21, phase error");
    run("dwell 22, no change with a phase error");
    transmit.carrier_hz = 9.5e9;
    ok(simulator.update_waveform(transmit), simulator, "carrier with a phase error");
    receiver.gain = 1.0;
    ok(simulator.update_receiver(receiver), simulator, "gain with a phase error");
    ok(simulator.update_targets(moved.update()), simulator, "targets with a phase error");
    run("dwell 23, carrier, gain and targets with a phase error");
    // Timing in place: a PRF with the phase error (a pulse count with it rebuilds); then,
    // without it, a staggered PRI with a range gate start and targets, jitter with a pulse
    // count within the capacity raised at dwell 8 (128), listed IDs of another count with a
    // beam, a count beyond the capacity (rebuilt, raised to 256) and a PRF with a count within
    // it.
    timing.prf_hz = 8000.0;
    ok(simulator.update_timing(timing), simulator, "a PRF with a phase error");
    run("dwell 24, a PRF with a phase error");
    timing.pulses = 72;
    ok(simulator.update_timing(timing), simulator, "72 pulses with a phase error");
    run("dwell 25, 72 pulses with a phase error");
    receiver.phase_error.reset();
    ok(simulator.update_receiver(receiver), simulator, "no phase error");
    run("dwell 26, no phase error");
    const std::vector<double> pattern{1.0e-4, 1.25e-4};
    timing.prf_hz = 0;
    timing.pri_pattern_s = pattern;
    timing.sample_delay_s = 3.0e-6;
    ok(simulator.update_timing(timing), simulator, "a staggered PRI and range gate");
    ok(simulator.update_targets(three.update()), simulator, "targets with the staggered PRI");
    run("dwell 27, staggered PRI, range gate and targets");
    timing.jitter_bound_s = 2.0e-6;
    timing.jitter_seed = 5;
    timing.pulses = 100;
    ok(simulator.update_timing(timing), simulator, "jitter and 100 pulses");
    run("dwell 28, jitter and 100 pulses");
    std::vector<std::int64_t> listed;
    for (std::int64_t i = 0; i < 40; ++i) listed.push_back(300 - (i * 7) % 40 * 5);
    timing.pulses = 40;
    timing.transmission_ids = listed;
    ok(simulator.update_timing(timing), simulator, "40 listed IDs");
    ok(simulator.update_beam({0.03, 0.01}), simulator, "a beam with the listed IDs");
    run("dwell 29, 40 listed IDs and a beam");
    run("dwell 30, no change");
    timing.transmission_ids = {};
    timing.pulses = 200;
    ok(simulator.update_timing(timing), simulator, "200 pulses");
    run("dwell 31, 200 pulses beyond the capacity");
    timing.pri_pattern_s = {};
    timing.prf_hz = 12000.0;
    timing.pulses = 150;
    ok(simulator.update_timing(timing), simulator, "a PRF and 150 pulses");
    run("dwell 32, a PRF and 150 pulses");
    // The waveform's parameters in place: a chip duration and support origin with targets and
    // 64 pulses at 10 kHz; a code of 20 chips beyond capacity.max_chips (13, rebuilt, raised
    // to 26); 7 chips with a gain and a beam; 26 chips with a PRF and a carrier; a polyphase
    // code (a family switch, rebuilt); another polyphase code and length with a beam.
    timing.prf_hz = 10000.0;
    timing.pulses = 64;
    timing.jitter_bound_s = 0;
    ok(simulator.update_timing(timing), simulator, "64 pulses at 10 kHz");
    transmit.chip_duration_s = 1.2e-7;
    transmit.support_origin_s = 5.0e-8;
    ok(simulator.update_waveform(transmit), simulator, "chip duration and origin");
    ok(simulator.update_targets(four.update()), simulator, "targets with the chip duration");
    run("dwell 33, chip duration, support origin, targets and timing");
    const auto unit_chips = [](std::size_t count, double rate) {
      std::vector<std::array<double, 2>> chips;
      for (std::size_t j = 0; j < count; ++j) {
        const double phase = rate * static_cast<double>(j * j);
        chips.push_back({std::cos(phase), std::sin(phase)});
      }
      return chips;
    };
    const std::vector<std::array<double, 2>> twenty = unit_chips(20, 0.3),
                                             seven = unit_chips(7, 0.9),
                                             twenty_six = unit_chips(26, 0.11);
    transmit.chips = twenty;
    ok(simulator.update_waveform(transmit), simulator, "20 chips");
    run("dwell 34, 20 chips beyond capacity.max_chips");
    transmit.chips = seven;
    ok(simulator.update_waveform(transmit), simulator, "7 chips");
    receiver.gain = 1.5;
    ok(simulator.update_receiver(receiver), simulator, "gain with 7 chips");
    ok(simulator.update_beam({0.01, 0.0}), simulator, "beam with 7 chips");
    run("dwell 35, 7 chips, gain and beam");
    transmit.chips = twenty_six;
    transmit.carrier_hz = 9.55e9;
    ok(simulator.update_waveform(transmit), simulator, "26 chips and a carrier");
    timing.prf_hz = 9000.0;
    ok(simulator.update_timing(timing), simulator, "a PRF with 26 chips");
    run("dwell 36, 26 chips, a carrier and a PRF");
    sim::Waveform polyphase = transmit;
    polyphase.family = sim::WaveformFamily::polyphase;
    polyphase.code = sim::PolyphaseCode::frank;
    polyphase.chip_count = 16;
    ok(simulator.update_waveform(polyphase), simulator, "a Frank code");
    run("dwell 37, a polyphase family");
    polyphase.code = sim::PolyphaseCode::p4;
    polyphase.chip_count = 25;
    ok(simulator.update_waveform(polyphase), simulator, "a P4 code of 25 chips");
    ok(simulator.update_beam({0.0, 0.0}), simulator, "beam with the P4 code");
    run("dwell 38, a P4 code of 25 chips and a beam");
    // The antennas: polarized patterns with a four-element receive array and new targets (a
    // rebuild), a beam with them (in place), and the analytic patterns again (a rebuild).
    static const std::vector<std::array<double, 3>> kFour{{0.0, -0.0225, 0.0},
                                                          {0.0, -0.0075, 0.0},
                                                          {0.0, 0.0075, 0.0},
                                                          {0.0, 0.0225, 0.0}};
    sim::Antenna polarized{};
    polarized.transmit = config.antenna.transmit;
    polarized.transmit.type = sim::AntennaType::polarized;
    polarized.receive = polarized.transmit;
    polarized.array = sim::ReceiveArray{kFour, std::nullopt};
    ok(simulator.update_antenna(polarized), simulator, "polarized antennas and an array");
    ok(simulator.update_targets(four.update()), simulator, "targets with the antennas");
    run("dwell 39, polarized antennas, a receive array and targets");
    ok(simulator.update_beam({0.02, 0.01}), simulator, "a beam with the array");
    run("dwell 40, a beam with the array");
    ok(simulator.update_antenna(config.antenna), simulator, "analytic antennas again");
    run("dwell 41, analytic antennas again");
    return sequence;
  }

  void equivalence() {
    const Sequence in_place = run_sequence({});
    const Sequence rebuilt = run_sequence({.force_rebuild = true});
    using detail::Route;
    const std::vector<Route> expected{
        Route::prepared, Route::in_place, Route::in_place, Route::in_place, Route::in_place,
        Route::in_place, Route::in_place, Route::in_place, Route::rebuilt,  Route::in_place,
        Route::rebuilt,  Route::in_place, Route::in_place, Route::in_place, Route::in_place,
        Route::in_place, Route::rebuilt,  Route::in_place, Route::in_place, Route::in_place,
        Route::in_place, Route::rebuilt,  Route::in_place, Route::in_place, Route::in_place,
        Route::rebuilt,  Route::rebuilt,  Route::in_place, Route::in_place, Route::in_place,
        Route::in_place, Route::rebuilt,  Route::in_place, Route::in_place, Route::rebuilt,
        Route::in_place, Route::in_place, Route::rebuilt,  Route::in_place, Route::rebuilt,
        Route::in_place, Route::rebuilt};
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
      // Dwells 0, 1 and 5 have no target; every other one carries the targets' signal (from
      // dwell 18 on the targets leave the beam and the gate, and their power is checked
      // against the noise without the margin of kSignalFactor).
      if (k != 0 && k != 1 && k != 5) {
        if (k < 18)
          signal_present(in_place.dwells[k], label);
        else
          require(mean_power(in_place.dwells[k]) > 2 * in_place.dwells[k].noise_power,
                  label + ": no target signal");
      }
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

  // Update paths, each dwell against a YAML reference configured for it: the first targets
  // (in place, a restage); a collection_id change after the first dwell (ignored, in place);
  // in-place platform updates that drop and then restore the velocities and attitudes; the platform
  // losing its trajectory (rebuilt); chips changed together with the carrier (in place); and an
  // in-place update whose re-arm is refused (test probe), which falls back to one rebuild with the
  // same dwell.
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
        // The targets given after setup() are pending at the first dwell: a restage of the
        // pipeline setup() built takes them in place.
        {"dwell 0", [] {}, detail::Route::in_place, scene, moving, {}},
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
         detail::Route::in_place,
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
        require(record.reason ==
                    "the pipeline refused the in-place update: the test probe refused the re-arm",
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

  // The route, collection ID and transmission-ID offset of the last dwell.
  void ran(const Simulator& simulator,
           detail::Route route,
           std::int64_t collection_id,
           std::int64_t id_offset,
           const std::string& label) {
    const detail::DwellRecord record = record_of(simulator);
    require(record.route == route,
            label + " ran " + route_name(record.route) + ", expected " + route_name(route) + " (" +
                record.reason + ")");
    require(record.collection_id == collection_id && record.id_offset == id_offset,
            label + ": collection ID " + std::to_string(record.collection_id) + ", offset " +
                std::to_string(record.id_offset));
  }

  // A static platform for a dwell around the epoch: four knots that cover -10 ms to +30 ms.
  sim::PlatformTrajectory early_platform(const std::vector<double>& times,
                                         const std::vector<std::array<double, 3>>& positions) {
    return {{Epoch{kEpoch}, times}, positions, {}, {}};
  }

  // Updates pending at the first execute() after setup(): targets, platform knots, same-count
  // chips, no target and execute(start) at another start (before or after config.epoch) are
  // applied in place, by a restage of the pipeline setup() built, which keeps collection ID 1
  // and offset 0; a refused restage (test probe) falls back to one rebuild; a pending
  // collection_id rebuilds with that collection ID, and the next dwell continues from it in
  // place. Every dwell against a YAML reference configured for it.
  void first_updates() {
    Base base;
    const std::vector<std::array<double, 2>> code = p4_chips();
    sim::Waveform recoded = base.waveform();
    recoded.chips = code;
    const std::vector<double> times{-0.01, 0.0, 0.005, 0.01, 0.03};
    const std::vector<std::array<double, 3>> positions{{-0.1, 0.2, 0.0},
                                                       {0.0, 0.2, 0.0},
                                                       {0.05, 0.25, 0.0},
                                                       {0.1, 0.3, 0.0},
                                                       {0.3, 0.5, 0.0}};
    const sim::PlatformTrajectory path = early_platform(times, positions);
    const Overrides no_targets{{"models.scene.params.trajectory", trajectory_yaml({})}};
    const auto with = [](Overrides edits, const Overrides& more) {
      edits.insert(edits.end(), more.begin(), more.end());
      return edits;
    };

    // Targets, platform knots and chips together.
    {
      Simulator s;
      ok(s.setup(base.config()), s, "setup");
      ok(s.update_targets(base.targets()), s, "targets");
      ok(s.update_platform(path), s, "platform");
      ok(s.update_waveform(recoded), s, "chips");
      ok(s.execute(), s, "targets, platform and chips");
      ran(s, detail::Route::in_place, 1, 0, "targets, platform and chips");
      const Dwell typed = typed_dwell(s);
      signal_present(typed, "targets, platform and chips");
      same(typed,
           run_reference({{"models.platform", platform_yaml(path)},
                          {"models.waveform.params.chips", chips_text(code)}},
                         64,
                         1,
                         256)
               .front(),
           "targets, platform and chips");
    }
    // Each alone: targets (the reference of dwell.first), platform knots, chips, no target.
    const auto alone = [&](const std::string& label,
                           const std::function<void(Simulator&)>& update,
                           const Overrides& edits) {
      Simulator s;
      ok(s.setup(base.config()), s, "setup");
      update(s);
      ok(s.execute(), s, label);
      ran(s, detail::Route::in_place, 1, 0, label);
      same(typed_dwell(s), run_reference(edits, 64, 1, 256).front(), label);
      std::printf("%s before the first dwell: in place, equals its reference\n", label.c_str());
    };
    alone("targets", [&](Simulator& s) { ok(s.update_targets(base.targets()), s, "targets"); }, {});
    alone(
        "platform knots",
        [&](Simulator& s) { ok(s.update_platform(path), s, "platform"); },
        with(no_targets, {{"models.platform", platform_yaml(path)}}));
    alone(
        "chips",
        [&](Simulator& s) { ok(s.update_waveform(recoded), s, "chips"); },
        with(no_targets, {{"models.waveform.params.chips", chips_text(code)}}));
    alone("no target", [&](Simulator& s) { ok(s.update_targets({}), s, "no target"); }, no_targets);

    // Another start: 3 ms before config.epoch with nothing pending, and 1.234567 ms after it
    // with the targets, then the next dwell in place (collection 2, offset 64).
    {
      Simulator s;
      ok(s.setup(base.config()), s, "setup");
      const Epoch early{kEpoch - 3000000};
      ok(s.execute(early), s, "an earlier start");
      ran(s, detail::Route::in_place, 1, 0, "an earlier start");
      same(typed_dwell(s),
           run_reference(with(identity_overrides(1, 0, early.gps_ns), no_targets), 64, 1, 256)
               .front(),
           "an earlier start");
    }
    {
      Simulator s;
      ok(s.setup(base.config()), s, "setup");
      ok(s.update_targets(base.targets()), s, "targets");
      const Epoch later{kEpoch + 1234567};
      ok(s.execute(later), s, "a later start with targets");
      ran(s, detail::Route::in_place, 1, 0, "a later start with targets");
      const Dwell typed = typed_dwell(s);
      signal_present(typed, "a later start with targets");
      same(typed,
           run_reference(identity_overrides(1, 0, later.gps_ns), 64, 1, 256).front(),
           "a later start with targets");
      ok(s.execute(), s, "the dwell after it");
      ran(s, detail::Route::in_place, 2, 64, "the dwell after it");
      same(typed_dwell(s),
           run_reference(identity_overrides(2, 64, later.gps_ns + 6400000), 64, 1, 256).front(),
           "the dwell after it");
    }

    // A refused restage falls back to one rebuild with the same dwell.
    {
      Simulator s;
      ok(s.setup(base.config()), s, "setup");
      probe(s, {.refuse_rearm = true});
      ok(s.update_targets(base.targets()), s, "targets");
      ok(s.execute(), s, "a refused restage");
      ran(s, detail::Route::rebuilt, 1, 0, "a refused restage");
      const std::string reason = record_of(s).reason;
      require(
          reason == "the pipeline refused the in-place update: the test probe refused the re-arm",
          "a refused restage gives another reason: " + reason);
      same(typed_dwell(s), run_reference({}, 64, 1, 256).front(), "a refused restage");
    }

    // A pending collection_id rebuilds: the restage would keep collection 1.
    for (const bool targets : {false, true}) {
      const std::string label =
          targets ? "collection_id 7 with targets" : "collection_id 7 before the first dwell";
      Simulator s;
      ok(s.setup(base.config()), s, "setup");
      sim::Timing renumbered = base.timing();
      renumbered.collection_id = 7;
      ok(s.update_timing(renumbered), s, "collection_id");
      if (targets) ok(s.update_targets(base.targets()), s, "targets");
      ok(s.execute(), s, label);
      ran(s, detail::Route::rebuilt, 7, 0, label);
      const std::string reason = record_of(s).reason;
      require(reason == "timing.collection_id changed before the first dwell",
              label + ": rebuilt for another reason: " + reason);
      const Overrides edits = identity_overrides(7, 0, kEpoch);
      same(typed_dwell(s),
           run_reference(targets ? edits : with(edits, no_targets), 64, 1, 256).front(),
           label);
      ok(s.execute(), s, label + ", next dwell");
      ran(s, detail::Route::in_place, 8, 64, label + ", next dwell");
      same(typed_dwell(s),
           run_reference(with(identity_overrides(8, 64, kEpoch + 6400000),
                              targets ? Overrides{} : no_targets),
                         64,
                         1,
                         256)
               .front(),
           label + ", next dwell");
      std::printf("%s: rebuilt, then in place with collection 8\n", label.c_str());
    }
  }

  // Rebuilt dwells take their targets as arrays after prepare (a restage of the new
  // pipeline's dwell): rebuilt dwells with targets, without targets and with forward-scatter
  // targets equal the same dwells in place and their YAML references; a refused target load
  // releases the new pipeline, leaves the last dwell, and the next execute() rebuilds.
  void rebuilt_targets() {
    Base base;
    Moved moved;
    const auto sequence = [&](bool force) {
      Simulator s;
      ok(s.setup(base.config()), s, "setup");
      probe(s, {.force_rebuild = force});
      std::vector<Dwell> dwells;
      std::vector<detail::DwellRecord> records;
      ok(s.update_targets(base.targets()), s, "targets");
      ok(s.execute(), s, "dwell 0");
      dwells.push_back(typed_dwell(s));
      records.push_back(record_of(s));
      ok(s.update_targets(moved.update()), s, "moved targets");
      ok(s.execute(), s, "dwell 1");
      dwells.push_back(typed_dwell(s));
      records.push_back(record_of(s));
      ok(s.update_targets({}), s, "no target");
      ok(s.execute(), s, "dwell 2");
      dwells.push_back(typed_dwell(s));
      records.push_back(record_of(s));
      return std::pair{dwells, records};
    };
    const auto [rebuilt, rebuilt_records] = sequence(true);
    const auto [in_place, in_place_records] = sequence(false);
    const std::vector<Overrides> references{
        {},
        [&] {
          Overrides edits = dwell_overrides(1, kEpoch + 6400000, 64);
          for (const auto& edit : moved.overrides()) edits.push_back(edit);
          return edits;
        }(),
        [&] {
          Overrides edits = dwell_overrides(2, kEpoch + 2 * 6400000, 64);
          edits.push_back({"models.scene.params.trajectory", trajectory_yaml({})});
          return edits;
        }()};
    for (std::size_t k = 0; k < references.size(); ++k) {
      const std::string label = "dwell " + std::to_string(k);
      require(rebuilt_records[k].route == detail::Route::rebuilt, label + " was not rebuilt");
      require(in_place_records[k].route == detail::Route::in_place, label + " was not in place");
      same(rebuilt[k], in_place[k], label + " rebuilt against in place");
      same(rebuilt[k], run_reference(references[k], 64, 1, 256).front(), label + " rebuilt");
    }
    signal_present(rebuilt[1], "dwell 1 rebuilt with moved targets");

    // Forward scatter: the first targets add a lobe (a rebuild with the lobed target listed in
    // the scenario and every target loaded as arrays); the next targets keep it (in place).
    std::vector<sim::TargetTrajectory> lobed = base.target_list;
    lobed[1].silhouette_area_m2 = 2.0;
    const Overrides lobe_models{
        {"models.rcs",
         "{type: curf.simulation.rcs.forward_scatter, params: {targets: [{id: 2, "
         "silhouette_area_m2: 2.0}]}, models: {base: rcs_swerling}}"},
        {"models.rcs_swerling", "{type: curf.simulation.rcs.swerling, params: {seed: 42}}"}};
    const auto lobed_dwells = [&](bool force) {
      Simulator s;
      ok(s.setup(base.config()), s, "setup");
      probe(s, {.force_rebuild = force});
      ok(s.update_targets({{Epoch{kEpoch}, base.times}, lobed}), s, "lobed targets");
      ok(s.execute(), s, "lobed dwell 0");
      require(record_of(s).route == detail::Route::rebuilt, "the first lobe did not rebuild");
      std::vector<Dwell> dwells{typed_dwell(s)};
      std::vector<sim::TargetTrajectory> next = lobed;
      next[0].rcs_sqm = 3.0;
      ok(s.update_targets({{Epoch{kEpoch}, base.times}, next}), s, "lobed targets again");
      ok(s.execute(), s, "lobed dwell 1");
      require(record_of(s).route == (force ? detail::Route::rebuilt : detail::Route::in_place),
              "the kept lobe took another route");
      dwells.push_back(typed_dwell(s));
      return dwells;
    };
    const std::vector<Dwell> lobes = lobed_dwells(false), lobes_rebuilt = lobed_dwells(true);
    Overrides lobe0 = lobe_models;
    lobe0.push_back(
        {"models.scene.params.trajectory", trajectory_yaml({{Epoch{kEpoch}, base.times}, lobed})});
    same(lobes[0], run_reference(lobe0, 64, 1, 256).front(), "lobed dwell 0");
    Overrides lobe1 = dwell_overrides(1, kEpoch + 6400000, 64);
    lobe1.insert(lobe1.end(), lobe_models.begin(), lobe_models.end());
    lobe1.push_back(
        {"models.scene.params.trajectory", trajectory_yaml({{Epoch{kEpoch}, base.times}, lobed})});
    lobe1.push_back({"models.scene.params.trajectory.targets.0.rcs_sqm", "3.0"});
    same(lobes[1], run_reference(lobe1, 64, 1, 256).front(), "lobed dwell 1");
    same(lobes_rebuilt[1], lobes[1], "lobed dwell 1 rebuilt against in place");
    // The lobe changes the dwell: the same targets without it differ.
    require(lobes[0].iq != run_reference({}, 64, 1, 256).front().iq, "the lobe changed nothing");

    // A refused target load: the new pipeline is released, the refusal is returned with the
    // last dwell kept, and it repeats while the update is pending; the next execute() without
    // the probe rebuilds (no prepared pipeline) and equals its reference.
    Simulator s;
    ok(s.setup(base.config()), s, "setup");
    ok(s.update_targets(base.targets()), s, "targets");
    ok(s.execute(), s, "dwell 0");
    const Dwell dwell0 = typed_dwell(s);
    probe(s, {.force_rebuild = true, .refuse_load = true});
    ok(s.update_targets(moved.update()), s, "moved targets");
    for (int attempt = 0; attempt < 2; ++attempt) {
      const Status refused = s.execute();
      require(refused.code == StatusCode::invalid_argument &&
                  std::string(refused.message) == "the pipeline refused the targets",
              std::string("a refused target load returned: ") +
                  (refused.message ? refused.message : ""));
      require(std::string(s.last_error().message).find("re-arm targets name no model 'no_scene'") !=
                  std::string::npos,
              std::string("the refused load's detail: ") + s.last_error().message);
      same(typed_dwell(s), dwell0, "the last dwell after a refused target load");
    }
    probe(s, {});
    ok(s.execute(), s, "dwell 1 after the refused load");
    const detail::DwellRecord record = record_of(s);
    require(record.route == detail::Route::rebuilt &&
                record.reason == "no prepared pipeline (a refusal released it)",
            "after a refused load the dwell was not rebuilt for no pipeline: " + record.reason);
    same(typed_dwell(s),
         run_reference(references[1], 64, 1, 256).front(),
         "dwell 1 after the refused load");
  }

  sim::DwellRoute public_route(detail::Route route) {
    switch (route) {
      case detail::Route::prepared:
        return sim::DwellRoute::as_prepared;
      case detail::Route::in_place:
        return sim::DwellRoute::in_place;
      case detail::Route::rebuilt:
        break;
    }
    return sim::DwellRoute::rebuilt;
  }

  const char* public_name(sim::DwellRoute route) {
    switch (route) {
      case sim::DwellRoute::as_prepared:
        return "as prepared";
      case sim::DwellRoute::in_place:
        return "in place";
      case sim::DwellRoute::rebuilt:
        break;
    }
    return "rebuilt";
  }

  // last_dwell() reports `route` and `reason`, and agrees with the test record: the same route,
  // and the record's reason is the report's (followed by ": " and the Session's detail when the
  // pipeline refused the in-place update).
  void reported(const Simulator& simulator,
                sim::DwellRoute route,
                const std::string& reason,
                const std::string& label) {
    sim::DwellReport report;
    ok(simulator.last_dwell(report), simulator, label + ": last_dwell");
    require(report.reason != nullptr, label + ": the reason is null");
    const std::string text = report.reason;
    require(report.route == route && text == reason,
            label + ": last_dwell reports " + public_name(report.route) + " (\"" + text +
                "\"), expected " + public_name(route) + " (\"" + reason + "\")");
    const detail::DwellRecord record = record_of(simulator);
    require(public_route(record.route) == report.route &&
                (record.reason == text || record.reason.rfind(text + ": ", 0) == 0),
            label + ": the test record (" + route_name(record.route) + ", \"" + record.reason +
                "\") differs from last_dwell");
    std::printf("%s: %s%s%s\n",
                label.c_str(),
                public_name(report.route),
                text.empty() ? "" : " - ",
                text.c_str());
  }

  // last_dwell() returns `code` and leaves `report` as it was.
  void unreported(const Simulator& simulator, StatusCode code, const std::string& label) {
    sim::DwellReport report{sim::DwellRoute::rebuilt, "untouched"};
    const Status status = simulator.last_dwell(report);
    require(status.code == code && report.route == sim::DwellRoute::rebuilt &&
                std::string(report.reason) == "untouched",
            label + ": last_dwell returned code " + std::to_string(static_cast<int>(status.code)) +
                " or changed the report");
  }

  // last_dwell() over every route and each rebuild reason a test can reach (all but "out of
  // memory comparing the forward-scatter targets"), against the test record; refused calls
  // leave the report, a failure is returned, and setup() clears it.
  void routes() {
    Base base;
    Tracks three(3), five(5), lobed(3, 0, 1.0);
    lobed.list[0].silhouette_area_m2 = 2.0;
    sim::SimulatorConfig config = base.config();
    std::vector<sim::Platform> platforms{base.platforms.front()};
    platforms.front().trajectory = three.platform();
    config.platforms = platforms;
    config.antenna.transmit = {.type = sim::AntennaType::analytic,
                               .family = sim::PatternFamily::gaussian,
                               .az_beamwidth_rad = 0.9,
                               .el_beamwidth_rad = 0.9,
                               .power_gain = 1000.0};
    config.antenna.receive = config.antenna.transmit;
    const auto rebuilt = sim::DwellRoute::rebuilt;

    Simulator simulator;
    unreported(simulator, StatusCode::invalid_argument, "before setup");
    ok(simulator.setup(config), simulator, "setup");
    unreported(simulator, StatusCode::invalid_argument, "before the first dwell");
    require(std::string(simulator.last_error().message) == "no dwell has run",
            std::string("before the first dwell: ") + simulator.last_error().message);
    ok(simulator.execute(), simulator, "dwell 0");
    reported(simulator, sim::DwellRoute::as_prepared, "", "dwell 0, nothing pending");
    require(simulator.execute(Epoch{kEpoch}).code == StatusCode::invalid_argument,
            "an overlapping start was not refused");
    reported(simulator, sim::DwellRoute::as_prepared, "", "after a refused execute()");
    ok(simulator.update_targets(three.update()), simulator, "targets");
    ok(simulator.execute(), simulator, "dwell 1");
    reported(simulator, sim::DwellRoute::in_place, "", "dwell 1, targets");

    const auto step = [&](const std::string& label,
                          const std::function<void()>& change,
                          const std::string& reason) {
      change();
      ok(simulator.execute(), simulator, label);
      reported(simulator, rebuilt, reason, label);
    };
    step(
        "forced",
        [&] { probe(simulator, {.force_rebuild = true}); },
        "rebuilds forced by the test probe");
    probe(simulator, {});
    step(
        "timing",
        [&] {
          sim::Timing timing = base.timing();
          timing.samples = 200;
          ok(simulator.update_timing(timing), simulator, "update_timing");
        },
        "the samples or sample rate changed");
    // The range gate start alone is applied in place (the timeline's); the samples stay 200.
    {
      sim::Timing timing = base.timing();
      timing.samples = 200;
      timing.sample_delay_s = 3.0e-6;
      ok(simulator.update_timing(timing), simulator, "a range gate start");
      ok(simulator.execute(), simulator, "range gate");
      reported(simulator, sim::DwellRoute::in_place, "", "range gate");
    }
    sim::Receiver receiver;
    receiver.noise = sim::Noise{};
    receiver.gain = 2.0;
    step(
        "receiver",
        [&] { ok(simulator.update_receiver(receiver), simulator, "update_receiver"); },
        "the receiver changed");
    // The beam and the receiver gain alone are applied in place.
    ok(simulator.update_beam({0.05, 0.02}), simulator, "update_beam");
    ok(simulator.execute(), simulator, "beam");
    reported(simulator, sim::DwellRoute::in_place, "", "beam");
    receiver.gain = 3.0;
    ok(simulator.update_receiver(receiver), simulator, "a receiver gain");
    ok(simulator.execute(), simulator, "gain");
    reported(simulator, sim::DwellRoute::in_place, "", "gain");
    // The carrier, peak power and transmit loss are applied in place (the timeline's).
    sim::Waveform waveform = base.waveform();
    waveform.carrier_hz = 9.6e9;
    waveform.peak_power_w = 150.0;
    waveform.tx_loss = 1.5;
    ok(simulator.update_waveform(waveform), simulator, "a carrier, power and loss");
    ok(simulator.execute(), simulator, "carrier");
    reported(simulator, sim::DwellRoute::in_place, "", "carrier, power and loss");
    // A chip duration and a shorter code within capacity.max_chips (13) are the waveform
    // model's, in place; a longer code rebuilds with the capacity raised, a family switch
    // rebuilds.
    waveform.chip_duration_s = 1.2e-7;
    ok(simulator.update_waveform(waveform), simulator, "a chip duration");
    ok(simulator.execute(), simulator, "chip duration");
    reported(simulator, sim::DwellRoute::in_place, "", "chip duration");
    const std::vector<std::array<double, 2>> barker11{{1, 0},
                                                      {1, 0},
                                                      {1, 0},
                                                      {-1, 0},
                                                      {-1, 0},
                                                      {-1, 0},
                                                      {1, 0},
                                                      {-1, 0},
                                                      {-1, 0},
                                                      {1, 0},
                                                      {-1, 0}};
    waveform.chips = barker11;
    ok(simulator.update_waveform(waveform), simulator, "eleven chips");
    ok(simulator.execute(), simulator, "eleven chips");
    reported(simulator, sim::DwellRoute::in_place, "", "eleven chips");
    const std::vector<std::array<double, 2>> twenty(20, {1.0, 0.0});
    waveform.chips = twenty;
    step(
        "chips",
        [&] { ok(simulator.update_waveform(waveform), simulator, "twenty chips"); },
        "the code length exceeded capacity.max_chips");
    sim::Waveform rectangular = waveform;
    rectangular.family = sim::WaveformFamily::rectangular;
    rectangular.duration_s = 1.3e-6;
    step(
        "waveform",
        [&] { ok(simulator.update_waveform(rectangular), simulator, "a rectangular pulse"); },
        "waveform.family changed");
    step(
        "capacity",
        [&] { ok(simulator.update_targets(five.update()), simulator, "five targets"); },
        "a scene capacity was raised");
    step(
        "platform",
        [&] { ok(simulator.update_platform({}), simulator, "a static platform"); },
        "the platform gained or lost its trajectory");
    step(
        "forward scatter",
        [&] { ok(simulator.update_targets(lobed.update()), simulator, "a lobed target"); },
        "the forward-scatter targets changed");
    step(
        "refused re-arm",
        [&] {
          probe(simulator, {.refuse_rearm = true});
          ok(simulator.update_targets(lobed.update()), simulator, "the same lobed target");
        },
        "the pipeline refused the in-place update");
    probe(simulator, {});
    ok(simulator.update_targets(lobed.update()), simulator, "the lobed target again");
    ok(simulator.execute(), simulator, "in place again");
    reported(simulator, sim::DwellRoute::in_place, "", "in place again");
    receiver.phase_error = sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.3};
    step(
        "phase error added",
        [&] { ok(simulator.update_receiver(receiver), simulator, "a phase error"); },
        "the receiver changed");
    // A phase error kept is applied in place, as every other unchanged receiver.
    ok(simulator.execute(), simulator, "phase error kept");
    reported(simulator, sim::DwellRoute::in_place, "", "phase error kept");
    require(simulator.execute(Epoch{kEpoch}).code == StatusCode::invalid_argument,
            "an overlapping start was not refused");
    reported(simulator, sim::DwellRoute::in_place, "", "after a refused execute()");

    // A failure breaks the Simulator: last_dwell() returns it; setup() clears the report.
    probe(simulator, {.fail_block = 0});
    require(simulator.execute().code == StatusCode::internal, "the injected failure");
    unreported(simulator, StatusCode::internal, "a broken Simulator");
    ok(simulator.setup(config), simulator, "setup again");
    unreported(simulator, StatusCode::invalid_argument, "after setup() again");

    // An exception other than std::bad_alloc inside execute() is returned as internal (the
    // call is noexcept) and breaks the Simulator, like any runtime failure.
    probe(simulator, {.throw_update = true});
    require(simulator.execute().code == StatusCode::internal, "the injected exception");
    require(std::string(simulator.last_error().message) == "the Simulator failed internally",
            "the injected exception left another message");
    unreported(simulator, StatusCode::internal, "after an exception");
    require(simulator.execute().code == StatusCode::internal, "execute() on a broken Simulator");
    ok(simulator.setup(config), simulator, "setup after the exception");
    unreported(simulator, StatusCode::invalid_argument, "after setup() once more");
    sim::Timing renumbered = base.timing();
    renumbered.collection_id = 7;
    ok(simulator.update_timing(renumbered), simulator, "collection_id 7");
    ok(simulator.execute(), simulator, "dwell 0 with collection_id 7");
    reported(simulator,
             rebuilt,
             "timing.collection_id changed before the first dwell",
             "collection_id before the first dwell");

    // A refused target load before the first dwell leaves no report; the next dwell rebuilds.
    Simulator released;
    ok(released.setup(base.config()), released, "setup");
    ok(released.update_targets(base.targets()), released, "targets");
    probe(released, {.force_rebuild = true, .refuse_load = true});
    require(released.execute().code == StatusCode::invalid_argument, "the refused target load");
    unreported(released, StatusCode::invalid_argument, "after a refused first dwell");
    probe(released, {});
    ok(released.execute(), released, "dwell 0 after the refused load");
    reported(released,
             rebuilt,
             "no prepared pipeline (a refusal released it)",
             "after a refused target load");
    same(typed_dwell(released), run_reference({}, 64, 1, 256).front(), "dwell 0 after the load");
  }

  // Dwell 1 of a Simulator set up with `config` and the base targets, after `change` between
  // dwells 0 and 1; its route and reason must be `route` and `reason`. With `then`, applied
  // after dwell 1, a dwell 2 must be rebuilt for `then_reason`.
  Dwell second_dwell(const sim::SimulatorConfig& config,
                     const std::function<void(Simulator&)>& change,
                     sim::DwellRoute route,
                     const std::string& reason,
                     const std::string& label,
                     const std::function<void(Simulator&)>& then = {},
                     const std::string& then_reason = "",
                     sim::DwellRoute then_route = sim::DwellRoute::rebuilt) {
    Base base;
    Simulator simulator;
    ok(simulator.setup(config), simulator, label + ": setup");
    ok(simulator.update_targets(base.targets()), simulator, label + ": targets");
    ok(simulator.execute(), simulator, label + ": dwell 0");
    change(simulator);
    ok(simulator.execute(), simulator, label + ": dwell 1");
    reported(simulator, route, reason, label + ", dwell 1");
    const Dwell dwell = typed_dwell(simulator);
    if (then) {
      then(simulator);
      ok(simulator.execute(), simulator, label + ": dwell 2");
      reported(simulator, then_route, then_reason, label + ", a field it reads");
    }
    return dwell;
  }

  // A change only to fields the pipeline does not read is no change: for every waveform family,
  // noise mode and phase-error mode, the jitter seed without jitter, a -0.0 jitter bound and
  // beam, and the beam with isotropic antennas, the next dwell is in place (with a phase error
  // too) and equals the dwell without the change; a waveform field it reads is applied in place
  // (the waveform model's parameters), a receiver field it reads still rebuilds, and a jitter
  // bound or seed it reads changes the pulse times in place.
  // The filter's ripple_db is still refused outside chebyshev1.
  void unread() {
    Base base;
    const auto nothing = [](Simulator&) {};
    const auto in_place = sim::DwellRoute::in_place;

    // Waveform families: the fields the family does not read, then one it reads.
    struct Family {
      const char* name;
      std::function<void(sim::Waveform&)> set, read;
    };
    const std::vector<Family> families{
        {"lfm",
         [](sim::Waveform& w) {
           w.family = sim::WaveformFamily::lfm;
           w.duration_s = 1e-6;
           w.bandwidth_hz = -5e6;
         },
         [](sim::Waveform& w) { w.bandwidth_hz = -4e6; }},
        {"gaussian",
         [](sim::Waveform& w) {
           w.family = sim::WaveformFamily::gaussian;
           w.sigma_s = 2e-7;
           w.support_sigma = 4.0;
         },
         [](sim::Waveform& w) { w.sigma_s = 2.5e-7; }},
        {"rectangular",
         [](sim::Waveform& w) {
           w.family = sim::WaveformFamily::rectangular;
           w.duration_s = 5e-7;
           w.support_origin_s = -1e-7;
         },
         [](sim::Waveform& w) { w.duration_s = 6e-7; }},
        {"barker13",
         [](sim::Waveform& w) {
           w.family = sim::WaveformFamily::barker13;
           w.chip_duration_s = 1e-7;
         },
         [](sim::Waveform& w) { w.chip_duration_s = 1.2e-7; }},
        {"phase_code", [](sim::Waveform&) {}, [](sim::Waveform& w) { w.chip_duration_s = 1.2e-7; }},
        {"barker",
         [](sim::Waveform& w) {
           w.family = sim::WaveformFamily::barker;
           w.chip_count = 7;
           w.chip_duration_s = 1e-7;
           w.maximum_setup_bytes = 100000;
         },
         [](sim::Waveform& w) { w.chip_count = 5; }},
        {"polyphase frank",
         [](sim::Waveform& w) {
           w.family = sim::WaveformFamily::polyphase;
           w.code = sim::PolyphaseCode::frank;
           w.chip_count = 16;
           w.chip_duration_s = 1e-7;
         },
         [](sim::Waveform& w) { w.chip_duration_s = 1.2e-7; }},
        {"polyphase zadoff_chu",
         [](sim::Waveform& w) {
           w.family = sim::WaveformFamily::polyphase;
           w.code = sim::PolyphaseCode::zadoff_chu;
           w.chip_count = 13;
           w.sequence_index = 5;
           w.chip_duration_s = 1e-7;
         },
         [](sim::Waveform& w) { w.sequence_index = 6; }},
        {"stepped_fm",
         [](sim::Waveform& w) {
           w.family = sim::WaveformFamily::stepped_fm;
           w.sample_rate_hz = 40e6;
           w.num_steps = 8;
           w.step_duration_s = 2e-7;
           w.frequency_step_hz = 1e6;
           w.start_frequency_hz = -4e6;
           w.frequency_offset_hz = 1e5;
         },
         [](sim::Waveform& w) { w.frequency_step_hz = 1.5e6; }}};
    for (const Family& family : families) {
      sim::SimulatorConfig config = base.config();
      family.set(config.waveform);
      sim::Waveform unread = config.waveform;
      change_unread(unread);
      // Only zadoff_chu reads the sequence index.
      if (unread.family == sim::WaveformFamily::polyphase &&
          unread.code != sim::PolyphaseCode::zadoff_chu)
        unread.sequence_index = 9;
      sim::Waveform read = config.waveform;
      family.read(read);
      const std::string label = std::string("waveform ") + family.name;
      const Dwell control = second_dwell(config, nothing, in_place, "", label + " unchanged");
      same(second_dwell(
               config,
               [&](Simulator& s) { ok(s.update_waveform(unread), s, "unread fields"); },
               in_place,
               "",
               label + " with unread fields changed",
               [&](Simulator& s) { ok(s.update_waveform(read), s, "a read field"); },
               "",
               in_place),
           control,
           label + ": unread fields against the unchanged dwell");
    }

    // Noise modes: the fields the mode does not read, then one it reads.
    struct Mode {
      const char* name;
      sim::Noise noise;
      std::function<void(sim::Noise&)> read;
    };
    const std::vector<Mode> modes{
        {"hardware", sim::Noise{}, [](sim::Noise& n) { n.temperature_k = 300.0; }},
        {"rms",
         sim::Noise{.mode = sim::NoiseMode::rms, .rms_sqrt_w = 2e-6},
         [](sim::Noise& n) { n.rms_sqrt_w = 3e-6; }},
        {"off", sim::Noise{.mode = sim::NoiseMode::off}, [](sim::Noise& n) {
           n.system_loss = 2.0;
         }}};
    for (const Mode& mode : modes) {
      sim::SimulatorConfig config = base.config();
      config.receiver.noise = mode.noise;
      sim::Receiver unread = config.receiver;
      change_unread(unread);
      sim::Receiver read = config.receiver;
      mode.read(*read.noise);
      const std::string label = std::string("noise ") + mode.name;
      const Dwell control = second_dwell(config, nothing, in_place, "", label + " unchanged");
      same(second_dwell(
               config,
               [&](Simulator& s) { ok(s.update_receiver(unread), s, "unread fields"); },
               in_place,
               "",
               label + " with unread fields changed",
               [&](Simulator& s) { ok(s.update_receiver(read), s, "a read field"); },
               "the receiver changed"),
           control,
           label + ": unread fields against the unchanged dwell");
    }

    // Phase-error modes: the owned copies are compared, and the dwell (in place) equals the one
    // without the change; a field the mode reads rebuilds and changes the dwell.
    std::vector<double> table;
    for (int i = 0; i < 64; ++i) table.push_back(0.03 * i);
    for (const sim::PhaseErrorMode mode :
         {sim::PhaseErrorMode::polynomial, sim::PhaseErrorMode::table}) {
      sim::SimulatorConfig config = base.config();
      sim::PhaseError& error = config.receiver.phase_error.emplace();
      error.mode = mode;
      if (mode == sim::PhaseErrorMode::polynomial) {
        error.quadratic_rad = 0.4;
        error.cubic_rad = -0.3;
      } else {
        error.phase_rad = table;
        error.source_id = "table";
      }
      sim::Receiver unread = config.receiver;
      change_unread(unread);
      sim::Receiver read = config.receiver;
      std::vector<double> other_table = table;
      other_table[3] += 0.5;
      if (mode == sim::PhaseErrorMode::polynomial)
        read.phase_error->quadratic_rad = 0.5;
      else
        read.phase_error->phase_rad = other_table;
      const std::string label =
          mode == sim::PhaseErrorMode::polynomial ? "phase error polynomial" : "phase error table";
      detail::ReceiverData owned, owned_unread;
      config::Error error_detail{};
      require(is_ok(detail::own_receiver(config.receiver, owned, error_detail)) &&
                  is_ok(detail::own_receiver(unread, owned_unread, error_detail)),
              label + ": own_receiver");
      require(owned.phase_rad == owned_unread.phase_rad &&
                  owned.source_id == owned_unread.source_id &&
                  owned.value.phase_error->quadratic_rad ==
                      owned_unread.value.phase_error->quadratic_rad &&
                  owned.value.phase_error->cubic_rad == owned_unread.value.phase_error->cubic_rad,
              label + ": the owned copies differ in a field the mode does not read");
      const Dwell control = second_dwell(config, nothing, in_place, "", label + " unchanged");
      same(second_dwell(
               config,
               [&](Simulator& s) { ok(s.update_receiver(unread), s, "unread fields"); },
               in_place,
               "",
               label + " with unread fields changed"),
           control,
           label + ": unread fields against the unchanged dwell");
      const Dwell changed = second_dwell(
          config,
          [&](Simulator& s) { ok(s.update_receiver(read), s, "a read field"); },
          sim::DwellRoute::rebuilt,
          "the receiver changed",
          label + " with a read field changed");
      require(changed.iq != control.iq, label + ": a field the mode reads changed nothing");
    }

    // Timing: the jitter seed without jitter, a jitter bound, the seed under one, and a -0.0
    // jitter bound; the beam with isotropic antennas (the base configuration's).
    const sim::SimulatorConfig plain = base.config();
    const Dwell control = second_dwell(plain, nothing, in_place, "", "base unchanged");
    sim::Timing seeded = base.timing();
    seeded.jitter_seed = 99;
    sim::Timing jittered = seeded;
    jittered.jitter_bound_s = 1e-6;
    same(second_dwell(
             plain,
             [&](Simulator& s) { ok(s.update_timing(seeded), s, "a jitter seed"); },
             in_place,
             "",
             "a jitter seed without jitter"),
         control,
         "a jitter seed without jitter against the unchanged dwell");
    // A jitter bound is read: it is applied in place and moves the pulse times.
    const Dwell jittered_dwell = second_dwell(
        plain,
        [&](Simulator& s) { ok(s.update_timing(jittered), s, "jitter"); },
        in_place,
        "",
        "a jitter bound");
    require(jittered_dwell.pulse_times_s != control.pulse_times_s,
            "a jitter bound left the pulse times unchanged");
    // With jitter the seed is read: changing it alone is applied in place and moves the pulse
    // times.
    sim::SimulatorConfig with_jitter = base.config();
    with_jitter.timing.jitter_bound_s = 1e-6;
    with_jitter.timing.jitter_seed = 9;
    const Dwell jitter_control =
        second_dwell(with_jitter, nothing, in_place, "", "jitter unchanged");
    sim::Timing reseeded = with_jitter.timing;
    reseeded.jitter_seed = 10;
    const Dwell reseeded_dwell = second_dwell(
        with_jitter,
        [&](Simulator& s) { ok(s.update_timing(reseeded), s, "a jitter seed with jitter"); },
        in_place,
        "",
        "a jitter seed with jitter");
    require(reseeded_dwell.pulse_times_s != jitter_control.pulse_times_s,
            "a jitter seed changed with jitter on left the pulse times unchanged");
    sim::Timing negative_zero = base.timing();
    negative_zero.jitter_bound_s = -0.0;
    same(second_dwell(
             plain,
             [&](Simulator& s) { ok(s.update_timing(negative_zero), s, "a -0.0 jitter bound"); },
             in_place,
             "",
             "a -0.0 jitter bound"),
         control,
         "a -0.0 jitter bound against the unchanged dwell");
    same(second_dwell(
             plain,
             [&](Simulator& s) { ok(s.update_beam({0.3, -0.1}), s, "a beam"); },
             in_place,
             "",
             "a beam with isotropic antennas"),
         control,
         "a beam with isotropic antennas against the unchanged dwell");

    // -0.0 beam angles with analytic antennas, which read the beam: in place and equal; a turn
    // is applied in place too (the antennas replace their mounting) and changes the dwell.
    sim::SimulatorConfig analytic = base.config();
    analytic.antenna.transmit = {.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 0.9,
                                 .el_beamwidth_rad = 0.9,
                                 .power_gain = 1000.0};
    analytic.antenna.receive = analytic.antenna.transmit;
    const Dwell analytic_control =
        second_dwell(analytic, nothing, in_place, "", "analytic antennas unchanged");
    same(second_dwell(
             analytic,
             [&](Simulator& s) { ok(s.update_beam({-0.0, -0.0}), s, "a -0.0 beam"); },
             in_place,
             "",
             "a -0.0 beam with analytic antennas"),
         analytic_control,
         "a -0.0 beam against the unchanged dwell");
    require(second_dwell(
                analytic,
                [&](Simulator& s) { ok(s.update_beam({0.05, 0.0}), s, "a turned beam"); },
                in_place,
                "",
                "a turned beam with analytic antennas")
                    .iq != analytic_control.iq,
            "a turned beam with analytic antennas changed nothing");

    // ripple_db outside chebyshev1 is kept, so the filter still refuses it.
    if (detail::receiver_hardware_available()) {
      Simulator simulator;
      ok(simulator.setup(base.config()), simulator, "setup");
      ok(simulator.execute(), simulator, "dwell 0");
      sim::Receiver filtered;
      filtered.noise = sim::Noise{};
      filtered.filter = sim::Filter{.family = sim::FilterFamily::butterworth, .ripple_db = 0.5};
      ok(simulator.update_receiver(filtered), simulator, "a Butterworth filter with ripple_db");
      const Status refused = simulator.execute();
      std::printf("ripple_db with a Butterworth filter: code %d, %s\n",
                  static_cast<int>(refused.code),
                  describe(refused, simulator.last_error()).c_str());
      require(refused.code == StatusCode::invalid_argument,
              "ripple_db outside chebyshev1 was not refused");
    } else {
      std::printf("SKIPPED (receiver hardware effects not built): the filter's ripple_db\n");
    }
  }

  // The waveform of `base` with another carrier, peak power and transmit loss.
  sim::Waveform transmit_of(const Base& base, double carrier_hz, double power_w, double loss) {
    sim::Waveform waveform = base.waveform();
    waveform.carrier_hz = carrier_hz;
    waveform.peak_power_w = power_w;
    waveform.tx_loss = loss;
    return waveform;
  }

  Overrides transmit_overrides(double carrier_hz, double power_w, double loss) {
    return {{"models.timeline.params.carrier_hz", real(carrier_hz)},
            {"models.timeline.params.peak_power_w", real(power_w)},
            {"models.timeline.params.tx_loss", real(loss)}};
  }

  // Dwells 0 to `changes.size()` of a Simulator set up with `config` and `targets` (default:
  // the base targets),
  // `changes[k - 1]` applied before dwell k, each dwell after the first in place, against the
  // same dwells with every dwell rebuilt (test probe).
  void against_rebuilt(const sim::SimulatorConfig& config,
                       const std::vector<std::function<void(Simulator&)>>& changes,
                       const std::string& label,
                       const std::optional<sim::TargetUpdate>& targets = std::nullopt) {
    Base base;
    const auto run = [&](bool rebuild) {
      Simulator simulator;
      ok(simulator.setup(config), simulator, label + ": setup");
      probe(simulator, {.force_rebuild = rebuild});
      ok(simulator.update_targets(targets ? *targets : base.targets()),
         simulator,
         label + ": targets");
      std::vector<Dwell> dwells;
      for (std::size_t k = 0; k <= changes.size(); ++k) {
        if (k) changes[k - 1](simulator);
        ok(simulator.execute(), simulator, label + ": dwell " + std::to_string(k));
        if (k && !rebuild) applied_in_place(simulator, label + ": dwell " + std::to_string(k));
        dwells.push_back(typed_dwell(simulator));
      }
      return dwells;
    };
    const std::vector<Dwell> in_place = run(false), rebuilt = run(true);
    for (std::size_t k = 0; k < in_place.size(); ++k)
      same(in_place[k], rebuilt[k], label + ": dwell " + std::to_string(k) + " against rebuilt");
    for (std::size_t k = 1; k < in_place.size(); ++k)
      require(in_place[k].iq != in_place[k - 1].iq,
              label + ": dwell " + std::to_string(k) + " equals the one before");
    std::printf("%s: in place, equal to the dwells rebuilt\n", label.c_str());
  }

  // The carrier, the peak power and the transmit loss (the timeline's values), each alone and
  // together, in place: against the same dwells rebuilt and against YAML references; with a
  // receive array, history pulses, jitter, the direct path and polarized antennas; pending
  // before the first dwell (a restage); combined with targets, knots, a beam and a gain; and a
  // carrier change scales a moving target's pulse-to-pulse phase as the carrier.
  void transmit() {
    Base base;
    {
      // Targets on a long knot grid and a static platform, so that five dwells are covered.
      const Tracks three(3);
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(three.update()), simulator, "targets");
      ok(simulator.execute(), simulator, "dwell 0");
      const std::vector<std::array<double, 3>> steps{{9.6e9, 100.0, 1.0},
                                                     {9.6e9, 150.0, 1.0},
                                                     {9.6e9, 150.0, 1.5},
                                                     {9.4e9, 80.0, 1.2}};
      const char* labels[] = {"a carrier", "a peak power", "a transmit loss", "all three"};
      Dwell previous = typed_dwell(simulator);
      for (std::size_t k = 0; k < steps.size(); ++k) {
        const auto& [carrier, power, loss] = steps[k];
        ok(simulator.update_waveform(transmit_of(base, carrier, power, loss)),
           simulator,
           labels[k]);
        ok(simulator.execute(), simulator, labels[k]);
        applied_in_place(simulator, labels[k]);
        const Dwell typed = typed_dwell(simulator);
        const auto dwell = static_cast<std::int64_t>(k + 1);
        Overrides edits = dwell_overrides(dwell, kEpoch + dwell * 6400000, 64);
        for (const auto& edit : transmit_overrides(carrier, power, loss)) edits.push_back(edit);
        edits.emplace_back("models.scene.params.trajectory", trajectory_yaml(three.update()));
        edits.emplace_back("models.platform", static_platform_yaml());
        same(typed, run_reference(edits, 64, 1, 256).front(), std::string(labels[k]) + " alone");
        require(typed.iq != previous.iq, std::string(labels[k]) + " changed nothing");
        signal_present(typed, labels[k]);
        previous = typed;
      }
      std::printf(
          "a carrier, a peak power, a transmit loss and all three: in place, equal to "
          "references\n");
    }
    // Pending before the first dwell: a restage of the pipeline setup() built.
    {
      Simulator simulator;
      ok(simulator.setup(base.config()), simulator, "setup");
      ok(simulator.update_waveform(transmit_of(base, 9.6e9, 150.0, 1.5)), simulator, "pending");
      ok(simulator.update_targets(base.targets()), simulator, "targets");
      ok(simulator.execute(), simulator, "dwell 0");
      applied_in_place(simulator, "a carrier pending before the first dwell");
      same(typed_dwell(simulator),
           run_reference(transmit_overrides(9.6e9, 150.0, 1.5), 64, 1, 256).front(),
           "a carrier pending before the first dwell");
      std::printf("pending before the first dwell: restaged, equal to the reference\n");
    }
    const auto change = [&base](double carrier, double power, double loss) {
      return [&base, carrier, power, loss](Simulator& s) {
        ok(s.update_waveform(transmit_of(base, carrier, power, loss)), s, "update_waveform");
      };
    };
    const std::vector<std::function<void(Simulator&)>> transmit_changes{change(9.6e9, 150.0, 1.5),
                                                                        change(9.4e9, 100.0, 1.0)};
    // A receive array: the channels' phases follow the wavelength.
    {
      const std::vector<std::array<double, 3>> offsets{{0.0, -0.0225, 0.0},
                                                       {0.0, -0.0075, 0.0},
                                                       {0.0, 0.0075, 0.0},
                                                       {0.0, 0.0225, 0.0}};
      sim::SimulatorConfig config = base.config();
      config.antenna.array = sim::ReceiveArray{offsets, std::nullopt};
      against_rebuilt(config, transmit_changes, "a receive array");
    }
    {
      sim::SimulatorConfig config = base.config();
      config.timing.history_pulses = 2;
      config.advanced.pulses_per_block = 32;
      against_rebuilt(config, transmit_changes, "history pulses");
    }
    {
      sim::SimulatorConfig config = base.config();
      config.timing.jitter_bound_s = 2.0e-6;
      config.timing.jitter_seed = 9;
      against_rebuilt(config, transmit_changes, "jitter");
    }
    {
      sim::SimulatorConfig config = base.config();
      // From a transmitter 0.1 m from the one receive element.
      config.advanced.synthesis.direct_path = true;
      const std::vector<std::array<double, 3>> element{{0.0, 0.0, 0.0}};
      config.antenna.array = sim::ReceiveArray{element, std::array<double, 3>{0.1, 0.0, 0.0}};
      against_rebuilt(config, transmit_changes, "the direct path");
    }
    {
      sim::SimulatorConfig config = base.config();
      config.antenna.transmit = {.type = sim::AntennaType::polarized,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 0.9,
                                 .el_beamwidth_rad = 0.9,
                                 .power_gain = 1000.0,
                                 .polarization = {.kind = sim::PolarizationKind::v}};
      config.antenna.receive = config.antenna.transmit;
      config.antenna.receive.polarization = {.kind = sim::PolarizationKind::rhc};
      against_rebuilt(config, transmit_changes, "polarized antennas");
    }
    // Targets, knots, a beam, a gain and the transmit values in one dwell.
    {
      sim::SimulatorConfig config = base.config();
      config.antenna.transmit = {.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 0.9,
                                 .el_beamwidth_rad = 0.9,
                                 .power_gain = 1000.0};
      config.antenna.receive = config.antenna.transmit;
      config.receiver.gain = 2.0;
      Moved moved;
      sim::PlatformTrajectory platform = base.platforms.front().trajectory;
      std::vector<std::array<double, 3>> shifted = base.platform_position;
      for (auto& row : shifted) row[1] += 0.5;
      platform.position_m = shifted;
      against_rebuilt(config,
                      {[&](Simulator& s) {
                        ok(s.update_targets(moved.update()), s, "targets");
                        ok(s.update_platform(platform), s, "platform");
                        ok(s.update_beam({0.03, 0.02}), s, "beam");
                        sim::Receiver receiver = config.receiver;
                        receiver.gain = 3.0;
                        ok(s.update_receiver(receiver), s, "gain");
                        change(9.6e9, 150.0, 1.5)(s);
                      }},
                      "targets, knots, a beam, a gain and the transmit values");
    }

    // One target moving radially at 5 m/s, no noise, a static platform: the echo's phase
    // advances by -4 pi f v PRI / c per pulse, so a carrier 1.2 times higher advances it 1.2
    // times faster.
    {
      sim::SimulatorConfig config = base.config();
      config.receiver = {};
      config.platforms = {};
      const std::vector<double> times{-0.01, 0.0, 0.01, 0.02, 0.03};
      std::vector<std::array<double, 3>> positions, velocities;
      for (const double t : times) {
        positions.push_back({600.0 + 5.0 * t, 0.0, 0.0});
        velocities.push_back({5.0, 0.0, 0.0});
      }
      sim::TargetTrajectory target;
      target.id = 1;
      target.rcs_sqm = 10.0;
      target.position_m = positions;
      target.velocity_m_s = velocities;
      const std::vector<sim::TargetTrajectory> list{target};
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup (moving target)");
      ok(simulator.update_targets({{Epoch{kEpoch}, times}, list}), simulator, "target");
      const auto increment = [&](double carrier_hz) {
        ok(simulator.update_waveform(transmit_of(base, carrier_hz, 100.0, 1.0)),
           simulator,
           "carrier");
        ok(simulator.execute(), simulator, "moving target");
        applied_in_place(simulator, "moving target");
        const Dwell dwell = typed_dwell(simulator);
        std::vector<std::complex<float>> iq(dwell.iq.size() / sizeof(std::complex<float>));
        std::memcpy(iq.data(), dwell.iq.data(), dwell.iq.size());
        const auto samples = static_cast<std::size_t>(dwell.samples);
        std::size_t peak = 0;
        for (std::size_t i = 0; i < samples; ++i)
          if (std::abs(iq[i]) > std::abs(iq[peak])) peak = i;
        std::complex<double> sum{};
        for (std::size_t p = 0; p + 1 < static_cast<std::size_t>(dwell.pulses); ++p)
          sum += std::complex<double>(iq[(p + 1) * samples + peak]) *
                 std::conj(std::complex<double>(iq[p * samples + peak]));
        return std::arg(sum);
      };
      const double low = increment(9.5e9), high = increment(11.4e9);
      const double expected_low = -4 * std::numbers::pi * 9.5e9 * 5.0 * 1e-4 / 299792458.0;
      std::printf(
          "pulse-to-pulse phase: %.6f rad at 9.5 GHz (expected %.6f), %.6f rad at "
          "11.4 GHz (ratio %.6f, expected 1.2)\n",
          low,
          expected_low,
          high,
          high / low);
      require(std::abs(low - expected_low) < 1e-3 * std::abs(expected_low),
              "the pulse-to-pulse phase at 9.5 GHz differs from -4 pi f v PRI / c");
      require(std::abs(high / low - 1.2) < 1e-3,
              "the pulse-to-pulse phase does not scale with the carrier");
    }
  }

  // A receiver phase error with targets, a beam, a gain and a carrier changed in place (against
  // the same dwells rebuilt); a change of its parameters rebuilds.
  void phase_changes() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.antenna.transmit = {.type = sim::AntennaType::analytic,
                               .family = sim::PatternFamily::gaussian,
                               .az_beamwidth_rad = 0.9,
                               .el_beamwidth_rad = 0.9,
                               .power_gain = 1000.0};
    config.antenna.receive = config.antenna.transmit;
    config.receiver.phase_error = sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.3};
    config.receiver.gain = 2.0;
    config.platforms = {};
    const Tracks three(3), two(2, 3);
    sim::Receiver gained = config.receiver;
    gained.gain = 3.0;
    against_rebuilt(config,
                    {[&](Simulator& s) { ok(s.update_targets(two.update()), s, "targets"); },
                     [&](Simulator& s) { ok(s.update_beam({0.04, 0.03}), s, "beam"); },
                     [&](Simulator& s) { ok(s.update_receiver(gained), s, "gain"); },
                     [&](Simulator& s) {
                       sim::Waveform waveform = base.waveform();
                       waveform.carrier_hz = 9.6e9;
                       ok(s.update_waveform(waveform), s, "carrier");
                     }},
                    "a phase error with targets, a beam, a gain and a carrier",
                    three.update());
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "targets");
    ok(simulator.execute(), simulator, "dwell 0");
    sim::Receiver other = config.receiver;
    other.phase_error->quadratic_rad = 0.5;
    ok(simulator.update_receiver(other), simulator, "another phase error");
    ok(simulator.execute(), simulator, "dwell 1");
    const detail::DwellRecord record = record_of(simulator);
    require(record.route == detail::Route::rebuilt && record.reason == "the receiver changed",
            "a phase-error parameter change did not rebuild (" + record.reason + ")");
    std::printf("a phase-error parameter change rebuilds\n");
  }

  // ------------------------------------------------------------------------------------------
  // dwell.route_bistatic, dwell.route_sar, dwell.route_clutter

  // One dwell of a mode's route check: the updates before it, and the route and reason it
  // must take when nothing forces a rebuild.
  struct ModeStep {
    std::string what;
    std::function<void(Simulator&)> update;
    sim::DwellRoute route = sim::DwellRoute::in_place;
    std::string reason;
  };

  // Static targets for every dwell of a route check: still at `positions` from 1 s before the
  // epoch to 10 s after it.
  struct StillTargets {
    std::vector<double> times{-1.0, 10.0};
    std::vector<std::vector<std::array<double, 3>>> rows;
    std::vector<sim::TargetTrajectory> list;
    explicit StillTargets(const std::vector<std::array<double, 3>>& positions) {
      rows.reserve(positions.size());
      for (std::size_t i = 0; i < positions.size(); ++i) {
        rows.push_back({positions[i], positions[i]});
        sim::TargetTrajectory target;
        target.id = static_cast<std::int64_t>(i) + 1;
        target.rcs_sqm = 10.0;
        target.fluctuation =
            i % 2 == 0 ? sim::Fluctuation::swerling_0 : sim::Fluctuation::swerling_1;
        target.position_m = rows.back();
        list.push_back(target);
      }
    }
    StillTargets(const StillTargets&) = delete;
    StillTargets& operator=(const StillTargets&) = delete;
    [[nodiscard]] sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, list}; }
  };

  // A platform that stands at `at` (attitude identity) from 1 s before the epoch to 10 s after.
  sim::PlatformTrajectory standing(const std::vector<double>& times,
                                   const std::vector<std::array<double, 3>>& rows) {
    return {{Epoch{kEpoch}, times}, rows, {}, {}};
  }

  // `config` (its targets in the configuration) runs `steps` twice: as the routes go, where each
  // dwell takes its step's route and reason (dwell 0 as prepared), and with every dwell rebuilt
  // (test probe). The two runs agree byte for byte, noise included, and each in-place change
  // changes the dwell. `each` checks the dwell of the routed run after each step.
  void mode_routes(const sim::SimulatorConfig& config,
                   const std::vector<ModeStep>& steps,
                   const std::string& label,
                   const std::function<void(Simulator&, std::size_t)>& each = {}) {
    const auto run = [&](bool rebuild) {
      Simulator simulator;
      ok(simulator.setup(config), simulator, label + ": setup");
      if (rebuild) probe(simulator, {.force_rebuild = true});
      std::vector<Dwell> dwells;
      ok(simulator.execute(), simulator, label + ": dwell 0");
      if (!rebuild) reported(simulator, sim::DwellRoute::as_prepared, "", label + ": dwell 0");
      dwells.push_back(typed_dwell(simulator));
      for (std::size_t k = 0; k < steps.size(); ++k) {
        const std::string name = label + ": dwell " + std::to_string(k + 1) + ", " + steps[k].what;
        steps[k].update(simulator);
        ok(simulator.execute(), simulator, name);
        if (rebuild) {
          require(record_of(simulator).route == detail::Route::rebuilt, name + ": not rebuilt");
        } else {
          reported(simulator, steps[k].route, steps[k].reason, name);
          if (each) each(simulator, k + 1);
        }
        dwells.push_back(typed_dwell(simulator));
      }
      return dwells;
    };
    const std::vector<Dwell> routed = run(false), rebuilt = run(true);
    signal_present(routed.front(), label + ": dwell 0");
    for (std::size_t k = 0; k < routed.size(); ++k)
      same(routed[k], rebuilt[k], label + ": dwell " + std::to_string(k) + " against rebuilt");
    for (std::size_t k = 1; k < routed.size(); ++k)
      if (steps[k - 1].route == sim::DwellRoute::in_place)
        require(routed[k].iq != routed[k - 1].iq,
                label + ": dwell " + std::to_string(k) + " (" + steps[k - 1].what +
                    ") equals the one before");
    std::printf("%s: %zu dwells equal the same dwells rebuilt\n", label.c_str(), routed.size());
  }

  // Analytic Gaussian patterns, wide enough that small steers keep the targets in the beam.
  sim::AntennaPattern wide_gaussian() {
    return {.type = sim::AntennaType::analytic,
            .family = sim::PatternFamily::gaussian,
            .az_beamwidth_rad = 0.6,
            .el_beamwidth_rad = 0.6,
            .power_gain = 1000.0};
  }

  // A transmit beam, a receive beam, a carrier, a PRF and a receiver gain, each in place.
  std::vector<ModeStep> parameter_steps(const sim::SimulatorConfig& config) {
    const sim::Waveform waveform = config.waveform;
    const sim::Timing timing = config.timing;
    const sim::Receiver receiver = config.receiver;
    return {{"a transmit beam",
             [](Simulator& s) {
               ok(s.update_beam(sim::AntennaSide::transmit, {0.05, 0.0}), s, "transmit beam");
             }},
            {"a receive beam",
             [](Simulator& s) {
               ok(s.update_beam(sim::AntennaSide::receive, {-0.04, 0.0}), s, "receive beam");
             }},
            {"a carrier",
             [waveform](Simulator& s) {
               sim::Waveform w = waveform;
               w.carrier_hz *= 1.02;
               ok(s.update_waveform(w), s, "carrier");
             }},
            {"a PRF",
             [timing](Simulator& s) {
               sim::Timing t = timing;
               t.prf_hz *= 0.8;
               ok(s.update_timing(t), s, "PRF");
             }},
            {"a receiver gain", [receiver](Simulator& s) {
               sim::Receiver r = receiver;
               r.gain = 3.0;
               ok(s.update_receiver(r), s, "gain");
             }}};
  }

  // The bistatic pulse-Doppler geometry (a transmitter and a receiver platform 400 m apart, each
  // standing on knots): the parameter changes are applied in place to models named as in the
  // monostatic pipeline (tx_antenna, rx_antenna, timeline, receiver_gain) and equal the same
  // dwells rebuilt.
  void route_bistatic() {
    const std::vector<double> times{-1.0, 10.0};
    const std::vector<std::array<double, 3>> tx_rows{{0.0, 0.0, 10.0}, {0.0, 0.0, 10.0}},
        rx_rows{{0.0, 400.0, 10.0}, {0.0, 400.0, 10.0}};
    std::vector<sim::Platform> platforms(2);
    platforms[0].role = sim::PlatformRole::transmitter;
    platforms[0].entity_id = 1;
    platforms[0].trajectory = standing(times, tx_rows);
    platforms[1].role = sim::PlatformRole::receiver;
    platforms[1].entity_id = 2;
    platforms[1].trajectory = standing(times, rx_rows);
    const StillTargets targets({{1500.0, 100.0, 20.0}, {1800.0, 300.0, 0.0}});
    Base base;
    sim::SimulatorConfig config = base.config();
    config.waveform.chips = {};
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 5.0e6;
    config.timing.samples = 512;
    config.timing.sample_delay_s = 4.0e-6;
    config.antenna.transmit = config.antenna.receive = wide_gaussian();
    config.receiver.gain = 2.0;
    config.platforms = platforms;
    config.targets = targets.update();
    mode_routes(config, parameter_steps(config), "bistatic pulse-Doppler");
  }

  // SAR in the time domain: a platform passing along +y at 100 m/s, the targets broadside at
  // +x. The parameter changes and a bandwidth are applied in place and equal the same dwells
  // rebuilt; collection() describes each dwell with the carrier, PRF and waveform it ran.
  void route_sar() {
    const std::vector<double> times{-1.0, 10.0};
    const std::vector<std::array<double, 3>> rows{{0.0, -100.0, 50.0}, {0.0, 1000.0, 50.0}},
        velocities{{0.0, 100.0, 0.0}, {0.0, 100.0, 0.0}};
    std::vector<sim::Platform> platforms(1);
    platforms[0].trajectory = standing(times, rows);
    platforms[0].trajectory.velocity_m_s = velocities;
    const StillTargets targets({{1000.0, 0.0, 0.0}, {1010.0, 5.0, 0.0}});
    Base base;
    sim::SimulatorConfig config = base.config();
    config.mode = sim::Mode::sar;
    config.waveform.chips = {};
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 5.0e6;
    config.timing.samples = 512;
    config.timing.sample_delay_s = 6.0e-6;
    config.antenna.transmit = config.antenna.receive = wide_gaussian();
    config.receiver.gain = 2.0;
    config.platforms = platforms;
    config.targets = targets.update();
    std::vector<ModeStep> steps = parameter_steps(config);
    const sim::Waveform waveform = config.waveform;
    steps.push_back({"a bandwidth", [waveform](Simulator& s) {
                       sim::Waveform w = waveform;
                       w.carrier_hz *= 1.02;
                       w.bandwidth_hz = 8.0e6;
                       ok(s.update_waveform(w), s, "bandwidth");
                     }});
    // The description follows the dwell: dwell 3 on has the new carrier, dwell 4 on the PRF's
    // pulse spacing, dwell 6 the bandwidth.
    const double carrier = config.waveform.carrier_hz * 1.02, prf = config.timing.prf_hz * 0.8;
    const auto described = [&](Simulator& s, std::size_t k) {
      sim::SarDescription d;
      ok(s.collection(d), s, "collection");
      require(d.waveform.carrier_hz == (k >= 3 ? carrier : config.waveform.carrier_hz),
              "SAR dwell " + std::to_string(k) + ": the description's carrier");
      require(d.waveform.bandwidth_hz == (k >= 6 ? 8.0e6 : 5.0e6),
              "SAR dwell " + std::to_string(k) + ": the description's bandwidth");
      require(d.transmit_time_s.size() == 64 &&
                  std::abs((d.transmit_time_s[1] - d.transmit_time_s[0]) -
                           1.0 / (k >= 4 ? prf : config.timing.prf_hz)) < 1e-12,
              "SAR dwell " + std::to_string(k) + ": the description's pulse times");
    };
    mode_routes(config, steps, "SAR in the time domain", described);
  }

  // Land clutter in pulse-Doppler: a peak power, a PRF, a beam and a gain in place equal the
  // same dwells rebuilt; a carrier, a range gate start and a waveform change rebuild with
  // their reasons (the clutter's lattice and tables follow them), each equal to the dwell
  // rebuilt.
  void route_clutter() {
    const std::vector<double> times{-1.0, 10.0};
    const std::vector<std::array<double, 3>> rows{{0.0, 0.0, 20.0}, {0.0, 0.0, 20.0}};
    std::vector<sim::Platform> platforms(1);
    platforms[0].trajectory = standing(times, rows);
    sim::ClutterRegion region;
    region.shape.annulus = {{0.0, 0.0}, {300.0, 1500.0}, std::array<double, 2>{-20.0, 20.0}};
    region.terrain.kind = sim::ClutterTerrainKind::gamma;
    region.terrain.gamma_db = -20.0;
    region.distribution = sim::ClutterDistribution{sim::ClutterFamily::k, 1.0};
    region.seed = 11;
    const std::vector<sim::ClutterRegion> regions{region};
    const StillTargets targets({{900.0, 10.0, 5.0}, {1200.0, -40.0, 0.0}});
    Base base;
    sim::SimulatorConfig config = base.config();
    config.waveform.chips = {};
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 1.0e7;
    config.timing.prf_hz = 5000.0;
    config.timing.samples = 512;
    config.timing.sample_delay_s = 1.0e-6;
    config.antenna.transmit = config.antenna.receive = wide_gaussian();
    config.receiver.gain = 2.0;
    config.platforms = platforms;
    config.clutter = sim::LandClutter{8000, regions};
    config.advanced.device_memory_budget_bytes = std::int64_t{2} << 30;
    config.targets = targets.update();
    const sim::Waveform waveform = config.waveform;
    const sim::Timing timing = config.timing;
    const sim::Receiver receiver = config.receiver;
    const std::vector<ModeStep> steps{
        {"a peak power",
         [waveform](Simulator& s) {
           sim::Waveform w = waveform;
           w.peak_power_w = 400.0;
           ok(s.update_waveform(w), s, "peak power");
         }},
        {"a PRF",
         [timing](Simulator& s) {
           sim::Timing t = timing;
           t.prf_hz = 4000.0;
           ok(s.update_timing(t), s, "PRF");
         }},
        {"a beam", [](Simulator& s) { ok(s.update_beam({0.05, 0.0}), s, "beam"); }},
        {"a receiver gain",
         [receiver](Simulator& s) {
           sim::Receiver r = receiver;
           r.gain = 3.0;
           ok(s.update_receiver(r), s, "gain");
         }},
        {"a carrier",
         [waveform](Simulator& s) {
           sim::Waveform w = waveform;
           w.peak_power_w = 400.0;
           w.carrier_hz = 9.6e9;
           ok(s.update_waveform(w), s, "carrier");
         },
         sim::DwellRoute::rebuilt,
         "waveform.carrier_hz changed with land clutter"},
        {"a range gate start",
         [timing](Simulator& s) {
           sim::Timing t = timing;
           t.prf_hz = 4000.0;
           t.sample_delay_s = 1.5e-6;
           ok(s.update_timing(t), s, "range gate start");
         },
         sim::DwellRoute::rebuilt,
         "timing.sample_delay_s changed with land clutter"},
        {"a bandwidth",
         [waveform](Simulator& s) {
           sim::Waveform w = waveform;
           w.peak_power_w = 400.0;
           w.carrier_hz = 9.6e9;
           w.bandwidth_hz = 8.0e6;
           ok(s.update_waveform(w), s, "bandwidth");
         },
         sim::DwellRoute::rebuilt,
         "the waveform changed with land clutter"},
        {"in place after the rebuilds", [](Simulator&) {}}};
    mode_routes(config, steps, "pulse-Doppler with land clutter");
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
    // A restage of the prepared dwell: the same three targets' slots and knots.
    expect_route(replaced, detail::Route::in_place, "", "an update before dwell 0");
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
      {"dwell.rebuild_route", rebuild_route},
      {"dwell.first_updates", first_updates},
      {"dwell.rebuilt_targets", rebuilt_targets},
      {"dwell.routes", routes},
      {"dwell.unread", unread},
      {"dwell.transmit", transmit},
      {"dwell.phase_changes", phase_changes},
      {"dwell.route_bistatic", route_bistatic},
      {"dwell.route_sar", route_sar},
      {"dwell.route_clutter", route_clutter}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }
