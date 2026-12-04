// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator timing updates applied in place between dwells: the PRF, a
 * staggered PRI, the jitter bound and seed, the range gate start (sample_delay_s), the pulse
 * count within capacity.max_pulses and listed transmission IDs, against the same dwells
 * rebuilt (test probe) and against tests/simulator/reference_pd.yaml configured for each dwell.
 *
 * Each check is one CTest (simulator.timing.<check>), selected by its name on the command line:
 * - timing.alone: each change alone (a PRF, a staggered PRI, a jitter bound and seed, a range
 *   gate start, 48 and 96 pulses, listed IDs, 40 listed IDs) between dwells 0 and 1 is applied
 *   in place (last_dwell()), equals the same dwell rebuilt and the reference configured for
 *   dwell 1 byte for byte (pulse times, noise power and start included), and changes the dwell;
 *   pending before the first dwell, each is a restage that equals the reference's dwell 0.
 * - timing.combined: a scripted sequence of dwells of varying PRF, PRI pattern, jitter, range
 *   gate and length, combined with targets, platform knots, a beam, a gain and the carrier,
 *   each in place and equal to the same dwells rebuilt, with the same transmission IDs; no ID
 *   repeats, and no noise window of one dwell repeats in another.
 * - timing.capacity: capacity.max_pulses 256: 200 and 256 pulses in place (four blocks of the
 *   prepared 64), 300 rebuilt once ("timing.pulses exceeded capacity.max_pulses", the capacity
 *   raised to 512), then 400 and 64 in place again; the output shape [1, pulses, 256] follows
 *   each dwell, and the library's device buffer and pinned copy do not move within setup()'s
 *   capacity or the longest dwell they have held (the raised capacity reserves nothing);
 *   caller storage too small for a longer dwell is refused ("storage") with nothing
 *   changed, and the dwell runs once the storage fits; listed IDs with a count change in place.
 *   Each dwell equals the same dwell rebuilt.
 * - timing.routes: each timing change that still rebuilds, with its reason: the samples, the
 *   sample rate, history pulses added, a PRF and a range gate start with history pulses
 *   (against a reference configured for the dwell), the first window, a pulse count and listed
 *   IDs with a receiver phase error; a PRF with a phase error is in place and equals the dwell
 *   rebuilt; next_dwell() reports the pending timing's duration and query span; knots that do
 *   not cover the pending timing are refused with nothing changed.
 * - timing.large: 1100 targets (the synthesizer's large-batch path, 1024 or more carriers per
 *   transmission) prepared at 64 pulses: 200, 448 and 200 pulses in place (blocks of 64)
 *   against the same dwells rebuilt (one block of 200 or 448; 200 after 448 as one block),
 *   byte for byte.
 * - timing.reserve: capacity.max_pulses 2^31-2 at 1024 samples, whose output buffer cannot be
 *   allocated: setup() succeeds, dwells of 64, 64 and 128 pulses (in place) run, with their
 *   pinned host copies, and equal the same dwells without the capacity.
 * - timing.blocks: advanced.pulses_per_block 32 with 64 pulses at setup(), then 16 and 64
 *   pulses (in place without history pulses, rebuilt with them): each dwell equals the same
 *   dwell rebuilt and that of a Simulator with 16 pulses per block.
 * - timing.physics: a target moving radially: the pulse-to-pulse phase is -4 pi f v PRI / c,
 *   and halving the PRF doubles it (in place); a range gate start 1 us later moves the echo 20
 *   samples (at 20 MHz) earlier in the window, against the same dwell with the earlier start.
 */
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <numbers>

#include "internal.hpp"
#include "support.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;

  detail::DwellRecord record_of(const Simulator& simulator) {
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record), "dwell_record");
    return record;
  }

  void probe(Simulator& simulator, const detail::Probe& value) {
    require(detail::set_probe(simulator, value), "set_probe");
  }

  // last_dwell() reports `route` with `reason`.
  void reported(const Simulator& simulator,
                sim::DwellRoute route,
                const std::string& reason,
                const std::string& label) {
    sim::DwellReport report;
    ok(simulator.last_dwell(report), simulator, label + ": last_dwell");
    const std::string text = report.reason ? report.reason : "";
    require(report.route == route && text == reason,
            label + ": last_dwell reports route " + std::to_string(static_cast<int>(report.route)) +
                " (\"" + text + "\"), expected " + std::to_string(static_cast<int>(route)) +
                " (\"" + reason + "\")");
    std::printf("%s: %s%s\n",
                label.c_str(),
                route == sim::DwellRoute::in_place  ? "in place"
                : route == sim::DwellRoute::rebuilt ? "rebuilt - "
                                                    : "as prepared",
                text.c_str());
  }

  void in_place(const Simulator& simulator, const std::string& label) {
    reported(simulator, sim::DwellRoute::in_place, "", label);
  }

  // Targets on a long knot grid (8 knots over 350 ms around the epoch), half with velocities.
  struct Tracks {
    std::vector<double> times{-0.01, 0.04, 0.09, 0.14, 0.19, 0.24, 0.29, 0.34};
    std::vector<std::vector<std::array<double, 3>>> positions, velocities;
    std::vector<sim::TargetTrajectory> list;
    std::vector<std::array<double, 3>> platform_position, platform_velocity;
    std::vector<std::array<double, 4>> platform_attitude;

    Tracks(std::size_t count, std::size_t first = 0, double drift = 0) {
      positions.resize(count);
      velocities.resize(count);
      for (std::size_t n = 0; n < count; ++n) {
        const auto i = static_cast<double>(n + first);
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
    [[nodiscard]] sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, list}; }
    [[nodiscard]] sim::PlatformTrajectory platform() const {
      return {{Epoch{kEpoch}, times}, platform_position, platform_velocity, platform_attitude};
    }
  };

  // reference_pd.yaml configured for one dwell of `t` (no history pulses): its timing, range
  // gate start and IDs, collection `collection`, offset `offset`, at `epoch`.
  Overrides configured(const sim::Timing& t,
                       std::int64_t collection,
                       std::int64_t offset,
                       std::int64_t epoch) {
    std::string timing = t.pri_pattern_s.empty()
                             ? "{mode: fixed_prf, prf_hz: " + real(t.prf_hz)
                             : "{mode: staggered_pri, pri_pattern_s: " +
                                   reals_text({t.pri_pattern_s.data(), t.pri_pattern_s.size()});
    timing += ", pulse_count: " + std::to_string(t.pulses) + ", start_time_s: 0.0";
    if (t.jitter_bound_s != 0)
      timing += ", jitter_bound_s: " + real(t.jitter_bound_s) +
                ", jitter_seed: " + std::to_string(t.jitter_seed);
    if (t.transmission_ids.empty()) timing += ", first_transmission_id: 1";
    timing += "}";
    Overrides edits = identity_overrides(collection, offset, epoch, 0);
    edits.emplace_back("models.timeline.params.timing", timing);
    edits.emplace_back("models.timeline.params.axis0", real(t.sample_delay_s));
    edits.emplace_back("execution.blocks",
                       "[{block_index: 0, window_begin: 0, window_count: " +
                           std::to_string(t.pulses) + ", epoch_gps_ns: " + std::to_string(epoch) +
                           ", scenario_id: 1, receiver_id: 7, presence: 0, scene_version: 1, "
                           "provenance_hash: 4660}]");
    if (!t.transmission_ids.empty()) {
      std::string ids = "[";
      for (std::size_t i = 0; i < t.transmission_ids.size(); ++i)
        ids += (i ? ", " : "") + std::to_string(t.transmission_ids[i]);
      edits.emplace_back("models.timeline.params.transmission_ids", ids + "]");
    }
    return edits;
  }

  // Dwell 1 of a Simulator set up with `config` and the base targets, with `change` before it
  // (in place), and with every dwell rebuilt (`rebuild`).
  Dwell second(const sim::SimulatorConfig& config,
               const std::function<void(Simulator&)>& change,
               bool rebuild,
               const std::string& label) {
    Base base;
    Simulator simulator;
    ok(simulator.setup(config), simulator, label + ": setup");
    probe(simulator, {.force_rebuild = rebuild});
    ok(simulator.update_targets(base.targets()), simulator, label + ": targets");
    ok(simulator.execute(), simulator, label + ": dwell 0");
    change(simulator);
    ok(simulator.execute(), simulator, label + ": dwell 1");
    if (!rebuild) in_place(simulator, label + ", dwell 1");
    return typed_dwell(simulator);
  }

  // Each timing change alone: in place, equal to the dwell rebuilt and to the reference
  // configured for it; pending before the first dwell, a restage equal to dwell 0.
  void alone() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.capacity.max_pulses = 128;
    const sim::Timing plain = base.timing();
    const Dwell unchanged = second(config, [](Simulator&) {}, false, "unchanged");
    static const std::vector<double> kPattern{1.0e-4, 1.25e-4};
    static std::vector<std::int64_t> listed, fewer;
    for (std::int64_t i = 0; i < 64; ++i) listed.push_back(2 + (i * 37) % 64 * 3);
    for (std::int64_t i = 0; i < 40; ++i) fewer.push_back(300 - (i * 7) % 40 * 5);
    std::vector<std::pair<std::string, sim::Timing>> cases;
    sim::Timing t = plain;
    t.prf_hz = 8000.0;
    cases.emplace_back("a PRF", t);
    t = plain;
    t.prf_hz = 0;
    t.pri_pattern_s = kPattern;
    cases.emplace_back("a staggered PRI", t);
    t = plain;
    t.jitter_bound_s = 2.0e-6;
    t.jitter_seed = 9;
    cases.emplace_back("a jitter bound and seed", t);
    t = plain;
    t.sample_delay_s = 3.0e-6;
    cases.emplace_back("a range gate start", t);
    t = plain;
    t.pulses = 48;
    cases.emplace_back("48 pulses", t);
    t = plain;
    t.pulses = 96;
    cases.emplace_back("96 pulses", t);
    t = plain;
    t.transmission_ids = listed;
    cases.emplace_back("listed IDs", t);
    t = plain;
    t.pulses = 40;
    t.transmission_ids = fewer;
    cases.emplace_back("40 listed IDs", t);
    for (const auto& [label, timing] : cases) {
      const sim::Timing value = timing;
      const auto change = [value](Simulator& s) { ok(s.update_timing(value), s, "update_timing"); };
      const Dwell typed = second(config, change, false, label);
      same(typed, second(config, change, true, label + " rebuilt"), label + " against rebuilt");
      same(
          typed,
          run_reference(configured(timing, 2, 64, kEpoch + 6400000), timing.pulses, 1, 256).front(),
          label + " against the reference");
      require(typed.pulses != unchanged.pulses || typed.iq != unchanged.iq ||
                  typed.pulse_times_s != unchanged.pulse_times_s,
              label + " changed nothing");
      signal_present(typed, label);
      // Pending before the first dwell: a restage of the pipeline setup() built.
      Simulator first;
      ok(first.setup(config), first, label + ": setup");
      ok(first.update_timing(timing), first, label + ": pending timing");
      ok(first.update_targets(base.targets()), first, label + ": targets");
      ok(first.execute(), first, label + ": dwell 0");
      in_place(first, label + " before the first dwell");
      same(typed_dwell(first),
           run_reference(configured(timing, 1, 0, kEpoch), timing.pulses, 1, 256).front(),
           label + " before the first dwell against the reference");
    }
  }

  // A scripted sequence of timing changes combined with the other in-place changes.
  struct Sequence {
    std::vector<Dwell> dwells;
    std::vector<detail::DwellRecord> records;
  };

  Sequence run_combined(bool rebuild) {
    Base base;
    const Tracks three(3), moved(3, 0, 1.0), four(4, 1, 2.0);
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
    config.receiver.gain = 2.0;
    config.capacity.max_pulses = 160;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    probe(simulator, {.force_rebuild = rebuild, .record_ids = true});
    ok(simulator.update_targets(three.update()), simulator, "targets");
    Sequence sequence;
    const auto run = [&](const std::string& label) {
      ok(simulator.execute(), simulator, label);
      if (!rebuild && !sequence.dwells.empty()) in_place(simulator, label);
      sequence.dwells.push_back(typed_dwell(simulator));
      sequence.records.push_back(record_of(simulator));
    };
    run("dwell 0");
    static const std::vector<double> kPattern{1.0e-4, 1.25e-4, 0.9e-4};
    sim::Timing timing = base.timing();
    timing.prf_hz = 12500.0;
    timing.pulses = 80;
    timing.sample_delay_s = 2.5e-6;
    ok(simulator.update_timing(timing), simulator, "timing 1");
    ok(simulator.update_targets(moved.update()), simulator, "targets 1");
    ok(simulator.update_platform(moved.platform()), simulator, "platform 1");
    ok(simulator.update_beam({0.03, 0.02}), simulator, "beam 1");
    sim::Receiver receiver = config.receiver;
    receiver.gain = 3.0;
    ok(simulator.update_receiver(receiver), simulator, "gain 1");
    sim::Waveform waveform = base.waveform();
    waveform.carrier_hz = 9.6e9;
    ok(simulator.update_waveform(waveform), simulator, "carrier 1");
    run("dwell 1, PRF, 80 pulses, range gate, targets, knots, beam, gain, carrier");
    timing.prf_hz = 0;
    timing.pri_pattern_s = kPattern;
    timing.pulses = 32;
    timing.jitter_bound_s = 1.5e-6;
    timing.jitter_seed = 3;
    ok(simulator.update_timing(timing), simulator, "timing 2");
    run("dwell 2, staggered PRI, 32 pulses and jitter");
    timing.pri_pattern_s = {};
    timing.prf_hz = 40000.0;
    timing.pulses = 160;
    timing.sample_delay_s = 1.0e-6;
    ok(simulator.update_timing(timing), simulator, "timing 3");
    ok(simulator.update_targets(four.update()), simulator, "targets 3");
    ok(simulator.update_beam({-0.02, 0.0}), simulator, "beam 3");
    run("dwell 3, PRF, 160 pulses, range gate, targets and beam");
    run("dwell 4, no change");
    timing.jitter_bound_s = 0;
    timing.pulses = 7;
    timing.prf_hz = 9000.0;
    ok(simulator.update_timing(timing), simulator, "timing 5");
    waveform.carrier_hz = 9.4e9;
    ok(simulator.update_waveform(waveform), simulator, "carrier 5");
    run("dwell 5, 7 pulses, PRF and carrier");
    timing.pulses = 150;
    ok(simulator.update_timing(timing), simulator, "timing 6");
    run("dwell 6, 150 pulses");
    return sequence;
  }

  // Bytes of window `window` of a single-channel dwell.
  std::vector<unsigned char> window_bytes(const Dwell& dwell, std::int64_t window) {
    const auto row = static_cast<std::ptrdiff_t>(dwell.samples * 8);
    return {dwell.iq.begin() + window * row, dwell.iq.begin() + (window + 1) * row};
  }

  void combined() {
    const Sequence in_place_run = run_combined(false);
    const Sequence rebuilt = run_combined(true);
    std::vector<std::int64_t> ids;
    std::int64_t offset = 0;
    for (std::size_t k = 0; k < in_place_run.dwells.size(); ++k) {
      const std::string label = "dwell " + std::to_string(k);
      require(rebuilt.records[k].route == detail::Route::rebuilt, label + " was not rebuilt");
      same(in_place_run.dwells[k], rebuilt.dwells[k], label + " in place against rebuilt");
      const detail::DwellRecord &a = in_place_run.records[k], &b = rebuilt.records[k];
      require(a.collection_id == b.collection_id && a.id_offset == b.id_offset &&
                  a.window_ids == b.window_ids && a.transmission_ids == b.transmission_ids,
              label + ": the identity differs from the rebuilt dwell's");
      require(a.id_offset == offset, label + ": the offset is not the running sum of max(T)");
      offset += static_cast<std::int64_t>(a.window_ids.size());
      ids.insert(ids.end(), a.transmission_ids.begin(), a.transmission_ids.end());
      if (k) signal_present(in_place_run.dwells[k], label);
    }
    const std::size_t listed = ids.size();
    std::sort(ids.begin(), ids.end());
    require(std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
            "a transmission ID was used by two dwells");
    // No noise window repeats: every window differs from every other one, in any dwell.
    std::vector<std::vector<unsigned char>> windows;
    for (const Dwell& dwell : in_place_run.dwells)
      for (std::int64_t w = 0; w < dwell.pulses; ++w) windows.push_back(window_bytes(dwell, w));
    const std::size_t row = windows.front().size();
    const auto before = [row](const std::vector<unsigned char>& x,
                              const std::vector<unsigned char>& y) {
      return std::memcmp(x.data(), y.data(), row) < 0;
    };
    const auto equal = [row](const std::vector<unsigned char>& x,
                             const std::vector<unsigned char>& y) {
      return std::memcmp(x.data(), y.data(), row) == 0;
    };
    std::sort(windows.begin(), windows.end(), before);
    require(std::adjacent_find(windows.begin(), windows.end(), equal) == windows.end(),
            "a receive window repeats");
    std::printf(
        "%zu dwells in place equal to rebuilt; %zu transmission IDs, %zu windows, none "
        "repeated\n",
        in_place_run.dwells.size(),
        listed,
        windows.size());
  }

  // capacity.max_pulses: within it in place, beyond it one rebuild with the capacity raised;
  // the output shape and buffers; caller storage; listed IDs with a count change.
  void capacity() {
    Base base;
    const Tracks three(3);
    sim::SimulatorConfig config = base.config();
    config.platforms = {};
    config.capacity.max_pulses = 256;
    struct Step {
      std::int64_t pulses;
      sim::DwellRoute route;
      std::string reason;
    };
    const auto in = sim::DwellRoute::in_place;
    const std::vector<Step> steps{
        {200, in, ""},
        {256, in, ""},
        {300, sim::DwellRoute::rebuilt, "timing.pulses exceeded capacity.max_pulses"},
        {400, in, ""},
        {512, in, ""},
        {64, in, ""}};
    const auto run = [&](bool rebuild) {
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup");
      probe(simulator, {.force_rebuild = rebuild});
      ok(simulator.update_targets(three.update()), simulator, "targets");
      ok(simulator.execute(), simulator, "dwell 0");
      std::vector<Dwell> dwells{typed_dwell(simulator)};
      sim::DwellOutput output;
      ok(simulator.device_output(output), simulator, "device_output");
      const void* device = output.data;
      ok(simulator.host_output(output), simulator, "host_output");
      const void* host = output.data;
      // The pulses the library's buffers hold: setup()'s capacity, then the longest dwell.
      std::int64_t held = config.capacity.max_pulses;
      sim::Timing timing = base.timing();
      timing.prf_hz = 50000.0;
      for (const Step& step : steps) {
        const std::string label = std::to_string(step.pulses) + " pulses";
        timing.pulses = step.pulses;
        ok(simulator.update_timing(timing), simulator, label);
        ok(simulator.execute(), simulator, label);
        if (!rebuild) reported(simulator, step.route, step.reason, label);
        ok(simulator.device_output(output), simulator, label + ": device_output");
        require(output.channels == 1 && output.pulses == step.pulses && output.samples == 256 &&
                    output.bytes == static_cast<std::size_t>(step.pulses) * 256 * 8,
                label + ": the output shape differs");
        // The library's buffers were sized for setup()'s capacity, not for the raised one:
        // they move only for a dwell longer than any they held (300, 400 and 512 pulses).
        const bool grown = step.pulses > held;
        held = std::max(held, step.pulses);
        require(grown || output.data == device,
                label + ": the device buffer moved within the pulses it holds");
        device = output.data;
        ok(simulator.host_output(output), simulator, label + ": host_output");
        require(grown || output.data == host,
                label + ": the pinned copy moved within the pulses it holds");
        host = output.data;
        dwells.push_back(typed_dwell(simulator));
      }
      return dwells;
    };
    const std::vector<Dwell> in_place_run = run(false), rebuilt = run(true);
    for (std::size_t k = 0; k < in_place_run.size(); ++k)
      same(in_place_run[k],
           rebuilt[k],
           "dwell " + std::to_string(k) + " (" + std::to_string(in_place_run[k].pulses) +
               " pulses) against rebuilt");
    std::printf("pulse counts within capacity.max_pulses in place, one rebuild beyond it\n");

    // Caller storage too small for a longer dwell: refused, nothing changed.
    {
      Simulator simulator;
      sim::SimulatorConfig small = base.config();
      small.capacity.max_pulses = 128;
      ok(simulator.setup(small), simulator, "setup");
      ok(simulator.update_targets(base.targets()), simulator, "targets");
      void* storage = nullptr;
      constexpr std::size_t kBytes = std::size_t{64} * 256 * 8;  // 64 pulses
      require(cudaMalloc(&storage, kBytes) == cudaSuccess, "cudaMalloc");
      ok(simulator.set_output_storage({storage, kBytes, Device::cuda}),
         simulator,
         "caller storage");
      ok(simulator.execute(), simulator, "dwell 0");
      const Dwell first = typed_dwell(simulator);
      sim::Timing longer = base.timing();
      longer.pulses = 96;
      ok(simulator.update_timing(longer), simulator, "96 pulses");
      const Status refused = simulator.execute();
      require(refused.code == StatusCode::invalid_argument &&
                  std::string(simulator.last_error().path) == "storage",
              "caller storage too small for 96 pulses was not refused (" +
                  describe(refused, simulator.last_error()) + ")");
      same(typed_dwell(simulator), first, "the last dwell after the refusal");
      ok(simulator.set_output_storage({}), simulator, "library storage");
      ok(simulator.execute(), simulator, "96 pulses");
      in_place(simulator, "96 pulses after the storage refusal");
      same(typed_dwell(simulator),
           run_reference(configured(longer, 2, 64, kEpoch + 6400000), 96, 1, 256).front(),
           "96 pulses after the storage refusal against the reference");
      (void)cudaFree(storage);
    }
    std::printf("caller storage too small for a longer dwell: refused, nothing changed\n");

    // Listed IDs with a count change, in place: against the reference with those IDs.
    {
      Simulator simulator;
      sim::SimulatorConfig listed_config = base.config();
      listed_config.capacity.max_pulses = 128;
      static std::vector<std::int64_t> first_ids, second_ids;
      for (std::int64_t i = 0; i < 64; ++i) first_ids.push_back(1000 - 3 * i);
      for (std::int64_t i = 0; i < 100; ++i) second_ids.push_back(7 + (i * 31) % 100 * 2);
      listed_config.timing.transmission_ids = first_ids;
      ok(simulator.setup(listed_config), simulator, "setup with listed IDs");
      ok(simulator.update_targets(base.targets()), simulator, "targets");
      ok(simulator.execute(), simulator, "dwell 0");
      sim::Timing timing = listed_config.timing;
      timing.pulses = 100;
      timing.transmission_ids = second_ids;
      timing.prf_hz = 20000.0;
      ok(simulator.update_timing(timing), simulator, "100 listed IDs");
      ok(simulator.execute(), simulator, "dwell 1");
      in_place(simulator, "100 listed IDs");
      same(typed_dwell(simulator),
           run_reference(configured(timing, 2, 1000, kEpoch + 6400000), 100, 1, 256).front(),
           "100 listed IDs against the reference (offset 1000)");
      timing.pulses = 64;
      timing.transmission_ids = first_ids;
      ok(simulator.update_timing(timing), simulator, "64 listed IDs again");
      ok(simulator.execute(), simulator, "dwell 2");
      in_place(simulator, "64 listed IDs again");
      same(typed_dwell(simulator),
           run_reference(configured(timing, 3, 1000 + 205, kEpoch + 6400000 + 5000000), 64, 1, 256)
               .front(),
           "64 listed IDs again against the reference (offset 1205)");
    }
    std::printf("listed IDs with a count change: in place, equal to references\n");
  }

  // The authored blocks of 64 pulses in blocks of `size`; the planner takes each block's
  // history rows from the timeline.
  std::string history_blocks(std::int64_t size, std::int64_t epoch) {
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

  // The timing changes that rebuild, each with its reason; a PRF with a phase error in place;
  // next_dwell() and the knot coverage with pending timing.
  void routes() {
    Base base;
    const auto rebuilt = sim::DwellRoute::rebuilt;
    const auto timing_change = [](const sim::Timing& t) {
      return [t](Simulator& s) { ok(s.update_timing(t), s, "update_timing"); };
    };
    const auto check = [&](const sim::SimulatorConfig& config,
                           const std::function<void(Simulator&)>& change,
                           sim::DwellRoute route,
                           const std::string& reason,
                           const std::string& label) {
      Simulator simulator;
      ok(simulator.setup(config), simulator, label + ": setup");
      ok(simulator.update_targets(base.targets()), simulator, label + ": targets");
      ok(simulator.execute(), simulator, label + ": dwell 0");
      change(simulator);
      ok(simulator.execute(), simulator, label + ": dwell 1");
      reported(simulator, route, reason, label);
      return typed_dwell(simulator);
    };
    const sim::SimulatorConfig plain = base.config();
    sim::Timing t = base.timing();
    t.samples = 200;
    check(plain, timing_change(t), rebuilt, "the samples or sample rate changed", "samples");
    t = base.timing();
    t.sample_rate_hz = 25.0e6;
    check(plain, timing_change(t), rebuilt, "the samples or sample rate changed", "sample rate");
    t = base.timing();
    t.history_pulses = 2;
    sim::SimulatorConfig blocked = plain;
    blocked.advanced.pulses_per_block = 32;
    check(blocked, timing_change(t), rebuilt, "timing.history_pulses changed", "history added");
    t = base.timing();
    t.first_window = 5;
    check(plain, timing_change(t), rebuilt, "timing.first_window changed", "first window");
    t = base.timing();
    t.pulses = 65;
    check(plain,
          timing_change(t),
          rebuilt,
          "timing.pulses exceeded capacity.max_pulses",
          "65 pulses beyond the default capacity");

    // With history pulses every timing change rebuilds, and the dwell equals a reference
    // configured for it.
    sim::SimulatorConfig history = blocked;
    history.timing.history_pulses = 2;
    const double lookback = (2.0 + 1.0 - 1.0e-6) / 8000.0;
    t = history.timing;
    t.prf_hz = 8000.0;
    const Dwell slower = check(history,
                               timing_change(t),
                               rebuilt,
                               "the timing changed with history pulses",
                               "a PRF with history pulses");
    const std::int64_t epoch = kEpoch + 6400000;
    Overrides edits = identity_overrides(2, 67, epoch, 0);
    edits.emplace_back("models.timeline.params.timing",
                       "{mode: fixed_prf, pulse_count: 64, start_time_s: 0.0, prf_hz: 8000.0, "
                       "fill_count: 3, lookback_s: " +
                           real(lookback) + ", first_transmission_id: 1}");
    edits.emplace_back("execution.work_limits.max_carriers", "4480");
    edits.emplace_back("execution.blocks", history_blocks(32, epoch));
    same(slower,
         run_reference_text(reference_without_plan(), edits, 64, 1, 256).front(),
         "a PRF with history pulses against the reference");
    t = history.timing;
    t.sample_delay_s = 3.0e-6;
    check(history,
          timing_change(t),
          rebuilt,
          "the timing changed with history pulses",
          "a range gate start with history pulses");
    t = history.timing;
    t.pulses = 32;
    check(history,
          timing_change(t),
          rebuilt,
          "the timing changed with history pulses",
          "a pulse count with history pulses");

    // A receiver phase error: the PRF in place (equal to the rebuilt dwell); a pulse count or
    // listed IDs rebuild.
    sim::SimulatorConfig phased = plain;
    phased.capacity.max_pulses = 128;
    phased.receiver.phase_error = sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.3};
    t = base.timing();
    t.prf_hz = 8000.0;
    const Dwell faster =
        check(phased, timing_change(t), sim::DwellRoute::in_place, "", "a PRF with a phase error");
    same(faster,
         second(phased, timing_change(t), true, "a PRF with a phase error rebuilt"),
         "a PRF with a phase error against rebuilt");
    t = base.timing();
    t.pulses = 48;
    check(phased,
          timing_change(t),
          rebuilt,
          "the pulse count or transmission IDs changed with a receiver phase error",
          "a pulse count with a phase error");
    static std::vector<std::int64_t> listed;
    for (std::int64_t i = 0; i < 64; ++i) listed.push_back(64 - i);
    t = base.timing();
    t.transmission_ids = listed;
    check(phased,
          timing_change(t),
          rebuilt,
          "the pulse count or transmission IDs changed with a receiver phase error",
          "listed IDs with a phase error");

    // next_dwell() follows the pending timing; knots that do not cover it are refused.
    {
      Simulator simulator;
      sim::SimulatorConfig config = plain;
      config.capacity.max_pulses = 128;
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(base.targets()), simulator, "targets");
      ok(simulator.execute(), simulator, "dwell 0");
      t = base.timing();
      t.pulses = 100;
      t.prf_hz = 5000.0;
      t.jitter_bound_s = 3.0e-6;
      t.jitter_seed = 2;
      ok(simulator.update_timing(t), simulator, "100 pulses at 5 kHz with jitter");
      sim::NextDwell next;
      ok(simulator.next_dwell(next), simulator, "next_dwell");
      require(next.start.gps_ns == kEpoch + 6400000 && std::abs(next.duration_s - 0.02) < 1e-15 &&
                  std::abs(next.first_query_s + 3.0e-6) < 1e-18 &&
                  std::abs(next.last_query_s - (99 * 2.0e-4 + 3.0e-6)) < 1e-15,
              "next_dwell does not follow the pending timing");
      // 6.4 ms + 20 ms stays within the knots (30 ms); 110 pulses would not.
      t.pulses = 120;
      ok(simulator.update_timing(t), simulator, "120 pulses at 5 kHz");
      const Status refused = simulator.execute();
      require(refused.code == StatusCode::invalid_argument &&
                  std::string(simulator.last_error().path) == "targets.times",
              "knots that do not cover the pending timing were not refused (" +
                  describe(refused, simulator.last_error()) + ")");
      in_place(simulator, "the last dwell after the coverage refusal (dwell 0's report)");
      t.pulses = 100;
      ok(simulator.update_timing(t), simulator, "100 pulses again");
      ok(simulator.execute(), simulator, "dwell 1");
      in_place(simulator, "100 pulses at 5 kHz with jitter");
      same(typed_dwell(simulator),
           run_reference(configured(t, 2, 64, kEpoch + 6400000), 100, 1, 256).front(),
           "100 pulses at 5 kHz with jitter against the reference");
    }
    std::printf("next_dwell() and the knot coverage follow the pending timing\n");
  }

  // The pulse-to-pulse phase of one radially moving target scales with the PRI; a later range
  // gate start moves the echo earlier in the window.
  void physics() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.receiver = {};
    config.platforms = {};
    const std::vector<double> times{-0.01, 0.0, 0.01, 0.02, 0.03, 0.04};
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
    const sim::TargetUpdate targets{{Epoch{kEpoch}, times}, list};
    const auto samples_of = [](const Dwell& dwell) {
      std::vector<std::complex<float>> iq(dwell.iq.size() / sizeof(std::complex<float>));
      std::memcpy(iq.data(), dwell.iq.data(), dwell.iq.size());
      return iq;
    };
    {
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup (moving target)");
      ok(simulator.update_targets(targets), simulator, "target");
      ok(simulator.execute(), simulator, "dwell 0");
      const auto increment = [&](double prf_hz) {
        sim::Timing timing = base.timing();
        timing.prf_hz = prf_hz;
        ok(simulator.update_timing(timing), simulator, "PRF");
        ok(simulator.execute(), simulator, "moving target");
        in_place(simulator, "moving target at " + std::to_string(prf_hz) + " Hz");
        const Dwell dwell = typed_dwell(simulator);
        const std::vector<std::complex<float>> iq = samples_of(dwell);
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
      const double fast = increment(10000.0), slow = increment(5000.0);
      const double expected = -4 * std::numbers::pi * 9.5e9 * 5.0 * 1e-4 / 299792458.0;
      std::printf(
          "pulse-to-pulse phase: %.6f rad at 10 kHz (expected %.6f), %.6f rad at 5 kHz "
          "(ratio %.6f, expected 2)\n",
          fast,
          expected,
          slow,
          slow / fast);
      require(std::abs(fast - expected) < 1e-3 * std::abs(expected),
              "the pulse-to-pulse phase at 10 kHz differs from -4 pi f v PRI / c");
      require(std::abs(slow / fast - 2) < 2e-3,
              "the pulse-to-pulse phase does not scale with the PRI");
    }
    // The same dwell with the range gate 1 us later: sample n holds what sample n + 20 held.
    const auto gated = [&](double delay_s) {
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup (range gate)");
      ok(simulator.update_targets(targets), simulator, "target");
      ok(simulator.execute(), simulator, "dwell 0");
      sim::Timing timing = base.timing();
      timing.sample_delay_s = delay_s;
      ok(simulator.update_timing(timing), simulator, "range gate");
      ok(simulator.execute(), simulator, "dwell 1");
      if (delay_s != base.timing().sample_delay_s) in_place(simulator, "a later range gate");
      return typed_dwell(simulator);
    };
    const Dwell early = gated(2.0e-6), late = gated(3.0e-6);
    const std::vector<std::complex<float>> a = samples_of(early), b = samples_of(late);
    const auto samples = static_cast<std::size_t>(early.samples);
    double peak = 0, largest = 0;
    std::size_t peak_early = 0, peak_late = 0;
    for (std::size_t i = 0; i < samples; ++i) {
      if (std::abs(a[i]) > std::abs(a[peak_early])) peak_early = i;
      if (std::abs(b[i]) > std::abs(b[peak_late])) peak_late = i;
    }
    for (std::size_t p = 0; p < static_cast<std::size_t>(early.pulses); ++p)
      for (std::size_t n = 0; n + 20 < samples; ++n) {
        const std::complex<float> x = a[p * samples + n + 20], y = b[p * samples + n];
        peak = std::max(peak, static_cast<double>(std::abs(x)));
        largest = std::max(largest, static_cast<double>(std::abs(x - y)));
      }
    std::printf(
        "range gate 1 us later: echo peak at sample %zu, then %zu; largest difference "
        "of the shifted samples %.3g of the peak\n",
        peak_early,
        peak_late,
        largest / peak);
    require(peak_late + 20 == peak_early, "the echo did not move 20 samples earlier");
    require(peak > 0 && largest <= 1e-5 * peak,
            "the shifted samples differ from the earlier gate's");
  }

  // A batch of at least 1024 carriers per transmission (1100 targets) takes the synthesizer's
  // large-batch path. Prepared at 64 pulses, 200 and 448 pulses run in place as blocks of 64;
  // rebuilt, as one block each (and 200 pulses rebuilt from 448 as blocks of 448). The dwells
  // agree byte for byte.
  void large() {
    Base base;
    std::vector<sim::TargetTrajectory> list;
    std::vector<std::vector<std::array<double, 3>>> positions(1100);
    for (std::size_t n = 0; n < positions.size(); ++n) {
      const auto i = static_cast<double>(n);
      for (const double t : base.times)
        positions[n].push_back({450.0 + 1.3 * i + 20.0 * t, 40.0 * std::sin(i) - 3.0 * t, 5.0});
      sim::TargetTrajectory target;
      target.id = static_cast<std::int64_t>(n) + 1;
      target.rcs_sqm = 0.5 + 0.01 * i;
      target.fluctuation = static_cast<sim::Fluctuation>(n % 5);
      target.position_m = positions[n];
      list.push_back(target);
    }
    const sim::TargetUpdate targets{{Epoch{kEpoch}, base.times}, list};
    sim::SimulatorConfig config = base.config();
    config.scene.max_targets = 1100;
    config.capacity.max_pulses = 512;
    const std::vector<std::int64_t> counts{200, 448, 200};
    const auto run = [&](bool rebuild) {
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup");
      probe(simulator, {.force_rebuild = rebuild});
      ok(simulator.update_targets(targets), simulator, "1100 targets");
      ok(simulator.execute(), simulator, "dwell 0");
      std::vector<Dwell> dwells{typed_dwell(simulator)};
      sim::Timing timing = base.timing();
      timing.prf_hz = 80000.0;
      for (const std::int64_t pulses : counts) {
        timing.pulses = pulses;
        ok(simulator.update_timing(timing), simulator, std::to_string(pulses) + " pulses");
        ok(simulator.execute(), simulator, std::to_string(pulses) + " pulses");
        if (!rebuild) in_place(simulator, std::to_string(pulses) + " pulses with 1100 targets");
        dwells.push_back(typed_dwell(simulator));
      }
      return dwells;
    };
    const std::vector<Dwell> in_place_run = run(false), rebuilt = run(true);
    for (std::size_t k = 0; k < in_place_run.size(); ++k) {
      const Dwell &a = in_place_run[k], &b = rebuilt[k];
      std::size_t differing = 0;
      double largest = 0, peak = 0;
      const auto* x = reinterpret_cast<const float*>(a.iq.data());
      const auto* y = reinterpret_cast<const float*>(b.iq.data());
      for (std::size_t i = 0; i < a.iq.size() / 4; ++i) {
        peak = std::max(peak, static_cast<double>(std::abs(y[i])));
        if (x[i] != y[i]) {
          ++differing;
          largest = std::max(largest, static_cast<double>(std::abs(x[i] - y[i])));
        }
      }
      std::printf(
          "1100 targets, %lld pulses: %zu of %zu floats differ from the rebuilt dwell, "
          "largest %.3g of the peak\n",
          static_cast<long long>(a.pulses),
          differing,
          a.iq.size() / 4,
          peak > 0 ? largest / peak : 0.0);
      same(a, b, "1100 targets, " + std::to_string(a.pulses) + " pulses against rebuilt");
      signal_present(a, "1100 targets, " + std::to_string(a.pulses) + " pulses");
    }
  }

  // A capacity.max_pulses whose output buffer no device or host can hold: the reservation
  // is best-effort, so setup() succeeds, the dwells run (the buffers sized for each dwell)
  // and equal those without the capacity, a longer dwell within it runs in place, and the
  // pinned host copy is made; the Simulator is never broken.
  void reserve() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.timing.samples = 1024;
    sim::SimulatorConfig reserved = config;
    reserved.capacity.max_pulses = 2147483646;  // 16 TiB of output at 1024 samples
    const auto run = [&](const sim::SimulatorConfig& c, const std::string& name) {
      Simulator s;
      ok(s.setup(c), s, name + ": setup");
      ok(s.update_targets(base.targets()), s, name + ": targets");
      std::vector<Dwell> dwells;
      for (const std::int64_t pulses : {64, 64, 128}) {
        sim::Timing t = c.timing;
        t.pulses = pulses;
        ok(s.update_timing(t), s, name + ": timing");
        ok(s.execute(), s, name + ": " + std::to_string(pulses) + " pulses");
        if (dwells.size() == 2 && c.capacity.max_pulses != 0)
          in_place(s, name + ": 128 pulses within the capacity");
        sim::DwellOutput host;
        ok(s.host_output(host), s, name + ": host_output");
        dwells.push_back(typed_dwell(s));
        require(std::memcmp(host.data, dwells.back().iq.data(), host.bytes) == 0,
                name + ": the host copy differs from the device output");
      }
      return dwells;
    };
    const std::vector<Dwell> a = run(reserved, "max_pulses 2^31-2"), b = run(config, "plain");
    for (std::size_t k = 0; k < a.size(); ++k)
      same(a[k], b[k], "dwell " + std::to_string(k) + " with an unaffordable reservation");
    std::printf(
        "an unaffordable max_pulses reservation: the dwells run and equal the plain ones\n");
  }

  // advanced.pulses_per_block 32 is checked against setup()'s 64 pulses only: a later dwell of
  // 16 pulses runs as one block of 16 (in place; with history pulses rebuilt), equal to the
  // same dwell rebuilt and to one of a Simulator set up with 16 pulses per block; 64 pulses
  // again run as blocks of 32.
  void blocks() {
    Base base;
    for (const std::int64_t history : {0, 2}) {
      sim::SimulatorConfig config = base.config();
      config.advanced.pulses_per_block = 32;
      config.timing.history_pulses = history;
      const std::string name = history ? "with history pulses" : "without history pulses";
      const auto run = [&](const sim::SimulatorConfig& c, bool rebuild) {
        Simulator s;
        ok(s.setup(c), s, name + ": setup");
        probe(s, {.force_rebuild = rebuild});
        ok(s.update_targets(base.targets()), s, name + ": targets");
        std::vector<Dwell> dwells;
        for (const std::int64_t pulses : {64, 16, 64}) {
          sim::Timing t = c.timing;
          t.pulses = pulses;
          ok(s.update_timing(t), s, name + ": timing");
          ok(s.execute(), s, name + ": " + std::to_string(pulses) + " pulses");
          if (!rebuild && dwells.size() == 1) {
            if (history)
              reported(s,
                       sim::DwellRoute::rebuilt,
                       "the timing changed with history pulses",
                       name + ": 16 pulses");
            else
              in_place(s, name + ": 16 pulses");
          }
          dwells.push_back(typed_dwell(s));
        }
        return dwells;
      };
      const std::vector<Dwell> typed = run(config, false), rebuilt = run(config, true);
      sim::SimulatorConfig small = config;
      small.advanced.pulses_per_block = 16;
      const std::vector<Dwell> sixteen = run(small, false);
      for (std::size_t k = 0; k < typed.size(); ++k) {
        same(typed[k], rebuilt[k], name + ", dwell " + std::to_string(k) + " against rebuilt");
        same(typed[k], sixteen[k], name + ", dwell " + std::to_string(k) + " against blocks of 16");
      }
      std::printf("pulses_per_block 32 %s: a 16-pulse dwell runs and equals the others\n",
                  name.c_str());
    }
  }

  const std::map<std::string, std::function<void()>> kChecks{{"timing.reserve", reserve},
                                                             {"timing.blocks", blocks},
                                                             {"timing.alone", alone},
                                                             {"timing.large", large},
                                                             {"timing.combined", combined},
                                                             {"timing.capacity", capacity},
                                                             {"timing.routes", routes},
                                                             {"timing.physics", physics}};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || !kChecks.contains(argv[1])) {
    std::fprintf(stderr, "usage: %s CHECK\n", argv[0]);
    return 2;
  }
  try {
    kChecks.at(argv[1])();
    std::printf("simulator.%s: PASS\n", argv[1]);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "simulator.%s: FAIL: %s\n", argv[1], error.what());
    return 1;
  }
}
