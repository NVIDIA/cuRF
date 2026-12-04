// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator waveform updates applied in place between dwells: the parameters
 * of every family, phase codes of other lengths within capacity.max_chips and named codes,
 * against the same dwells rebuilt (test probe) and against tests/simulator/reference_pd.yaml
 * configured for each dwell (with the waveform's parameters and no chip_capacity).
 *
 * Each check is one CTest (simulator.waveform.<check>), selected by its name on the command
 * line:
 * - waveform.alone: for every family, each field it reads alone between dwells 0 and 1 (LFM
 *   duration, bandwidth and a down-sweep; Gaussian sigma and support; rectangular duration and
 *   support origin; barker13 chip duration and support origin; phase_code chip duration,
 *   support origin, chips of the same count and of 20 and 7 chips within capacity.max_chips
 *   32; barker chip count and chip duration; polyphase code, chip count and Zadoff-Chu
 *   sequence index; stepped-FM step duration, frequency step, start, offset and sample rate)
 *   is in place, equals the same dwell rebuilt and the reference configured for dwell 1 byte
 *   for byte (pulse times, noise power and start included), and changes the dwell; pending
 *   before the first dwell, the first field of each family is a restage equal to the
 *   reference's dwell 0.
 * - waveform.codes: phase codes of 20, 32, 7, 13, 33 (rebuilt once, "the code length exceeded
 *   capacity.max_chips", raised to 66), 50 and 5 chips; Barker codes of every length from 2 to
 *   13; Frank, P1, P2, P3, P4 and Zadoff-Chu codes of several lengths and roots, and a Frank
 *   code beyond the capacity (rebuilt); each dwell equals the reference configured for it and
 *   the same dwell rebuilt. capacity.max_chips 4096 changes no byte of a 13-chip dwell; a
 *   family switch rebuilds ("waveform.family changed") and a stepped-FM step count
 *   ("waveform.num_steps changed"); later changes are in place again. A max_chips whose
 *   device table the budget cannot hold is refused by setup() (work_limit), and the Simulator
 *   keeps working.
 * - waveform.combined: a waveform change with timing, carrier, power, targets, platform knots,
 *   a beam and a gain in one dwell; with history pulses; with the direct path; with a
 *   four-element receive array; with 1100 targets (the synthesizer's large-batch recurrence):
 *   each in place and equal to the same dwells rebuilt, identity included.
 * - waveform.physics: one static target without noise: the echo energy doubles with the LFM
 *   duration and with the chip count; the chirp rate measured from the echo phase is B / T
 *   within 1e-3 for two bandwidths; correlating the echo with each code's replica peaks with
 *   the code that was sent.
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
  using F = sim::WaveformFamily;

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
  }

  void in_place(const Simulator& simulator, const std::string& label) {
    reported(simulator, sim::DwellRoute::in_place, "", label);
  }

  constexpr std::int64_t kDwellNs = 6400000;  // 64 pulses at 10 kHz

  // reference_pd.yaml configured for dwell k of 64-pulse dwells with the waveform `w`.
  Overrides configured(const sim::Waveform& w, std::int64_t k) {
    Overrides edits = dwell_overrides(k, kEpoch + k * kDwellNs, 64);
    edits.push_back(waveform_override(w));
    return edits;
  }

  Dwell reference(const sim::Waveform& w, std::int64_t k) {
    return run_reference(configured(w, k), 64, 1, 256).front();
  }

  // Unit-magnitude chips exp(i rate j^2).
  std::vector<std::array<double, 2>> unit_chips(std::size_t count, double rate) {
    std::vector<std::array<double, 2>> chips;
    for (std::size_t j = 0; j < count; ++j) {
      const double phase = rate * static_cast<double>(j * j);
      chips.push_back({std::cos(phase), std::sin(phase)});
    }
    return chips;
  }

  // Dwell 1 of a Simulator set up with `config` and the base targets, with `change` before it
  // (in place, unless `rebuild` forces every dwell to rebuild).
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

  // A family's configured waveform, its capacity.max_chips (0: the default), and waveforms
  // that each change one field it reads.
  struct Family {
    std::string name;
    sim::Waveform waveform;
    std::int64_t max_chips = 0;
    std::vector<std::pair<std::string, sim::Waveform>> changes;
  };

  std::vector<Family> families(const Base& base,
                               const std::vector<std::array<double, 2>>& same_count,
                               const std::vector<std::array<double, 2>>& twenty,
                               const std::vector<std::array<double, 2>>& seven) {
    const sim::Waveform transmit = base.waveform();
    const auto of = [&](F family) {
      sim::Waveform w;
      w.carrier_hz = transmit.carrier_hz;
      w.peak_power_w = transmit.peak_power_w;
      w.family = family;
      return w;
    };
    std::vector<Family> list;
    const auto add =
        [&](Family family,
            const std::vector<std::pair<std::string, std::function<void(sim::Waveform&)>>>& edits) {
          for (const auto& [label, edit] : edits) {
            sim::Waveform changed = family.waveform;
            edit(changed);
            family.changes.emplace_back(label, changed);
          }
          list.push_back(std::move(family));
        };
    sim::Waveform w = of(F::lfm);
    w.duration_s = 1.0e-6;
    w.bandwidth_hz = 5.0e6;
    add({"lfm", w},
        {{"bandwidth", [](sim::Waveform& v) { v.bandwidth_hz = 8.0e6; }},
         {"a down-sweep", [](sim::Waveform& v) { v.bandwidth_hz = -5.0e6; }},
         {"duration", [](sim::Waveform& v) { v.duration_s = 2.0e-6; }}});
    w = of(F::gaussian);
    w.sigma_s = 2.0e-7;
    w.support_sigma = 4.0;
    add({"gaussian", w},
        {{"sigma", [](sim::Waveform& v) { v.sigma_s = 3.0e-7; }},
         {"support", [](sim::Waveform& v) { v.support_sigma = 3.0; }}});
    w = of(F::rectangular);
    w.duration_s = 5.0e-7;
    add({"rectangular", w},
        {{"duration", [](sim::Waveform& v) { v.duration_s = 8.0e-7; }},
         {"support origin", [](sim::Waveform& v) { v.support_origin_s = -1.0e-7; }}});
    w = of(F::barker13);
    w.chip_duration_s = 1.0e-7;
    add({"barker13", w},
        {{"chip duration", [](sim::Waveform& v) { v.chip_duration_s = 1.5e-7; }},
         {"support origin", [](sim::Waveform& v) { v.support_origin_s = 5.0e-8; }}});
    add({"phase_code", transmit, 32},
        {{"chip duration", [](sim::Waveform& v) { v.chip_duration_s = 1.2e-7; }},
         {"support origin", [](sim::Waveform& v) { v.support_origin_s = 5.0e-8; }},
         {"chips of the same count", [&](sim::Waveform& v) { v.chips = same_count; }},
         {"20 chips", [&](sim::Waveform& v) { v.chips = twenty; }},
         {"7 chips", [&](sim::Waveform& v) { v.chips = seven; }}});
    w = of(F::barker);
    w.chip_count = 7;
    w.chip_duration_s = 1.0e-7;
    add({"barker", w, 13},
        {{"13 chips", [](sim::Waveform& v) { v.chip_count = 13; }},
         {"3 chips", [](sim::Waveform& v) { v.chip_count = 3; }},
         {"chip duration", [](sim::Waveform& v) { v.chip_duration_s = 1.5e-7; }}});
    w = of(F::polyphase);
    w.code = sim::PolyphaseCode::frank;
    w.chip_count = 16;
    w.chip_duration_s = 1.0e-7;
    add({"polyphase", w, 64},
        {{"a P1 code", [](sim::Waveform& v) { v.code = sim::PolyphaseCode::p1; }},
         {"a P4 code of 25 chips",
          [](sim::Waveform& v) {
            v.code = sim::PolyphaseCode::p4;
            v.chip_count = 25;
          }},
         {"a Frank code of 36 chips", [](sim::Waveform& v) { v.chip_count = 36; }},
         {"a Zadoff-Chu code", [](sim::Waveform& v) {
            v.code = sim::PolyphaseCode::zadoff_chu;
            v.chip_count = 31;
            v.sequence_index = 3;
          }}});
    w.code = sim::PolyphaseCode::zadoff_chu;
    w.chip_count = 31;
    w.sequence_index = 3;
    add({"zadoff_chu", w, 64},
        {{"sequence index", [](sim::Waveform& v) { v.sequence_index = 5; }},
         {"chip duration", [](sim::Waveform& v) { v.chip_duration_s = 0.8e-7; }}});
    w = of(F::stepped_fm);
    w.sample_rate_hz = 40.0e6;
    w.num_steps = 8;
    w.step_duration_s = 2.0e-7;
    w.frequency_step_hz = 1.0e6;
    w.start_frequency_hz = -4.0e6;
    w.frequency_offset_hz = 1.0e5;
    add({"stepped_fm", w},
        {{"step duration", [](sim::Waveform& v) { v.step_duration_s = 2.5e-7; }},
         {"frequency step", [](sim::Waveform& v) { v.frequency_step_hz = 1.5e6; }},
         {"start frequency", [](sim::Waveform& v) { v.start_frequency_hz = -3.0e6; }},
         {"frequency offset", [](sim::Waveform& v) { v.frequency_offset_hz = 2.0e5; }},
         {"sample rate", [](sim::Waveform& v) { v.sample_rate_hz = 22.0e6; }}});
    return list;
  }

  // Each field of each family alone: in place, equal to the dwell rebuilt and to the
  // reference configured for it, and different from the unchanged dwell.
  void alone() {
    Base base;
    const std::vector<std::array<double, 2>> same_count = unit_chips(13, 0.4),
                                             twenty = unit_chips(20, 0.3),
                                             seven = unit_chips(7, 0.9);
    for (const Family& family : families(base, same_count, twenty, seven)) {
      sim::SimulatorConfig config = base.config();
      config.waveform = family.waveform;
      config.capacity.max_chips = family.max_chips;
      const Dwell unchanged = second(config, [](Simulator&) {}, false, family.name + " unchanged");
      same(unchanged, reference(family.waveform, 1), family.name + " unchanged against reference");
      for (const auto& [field, waveform] : family.changes) {
        const std::string label = family.name + " " + field;
        const sim::Waveform value = waveform;
        const auto change = [value](Simulator& s) {
          ok(s.update_waveform(value), s, "update_waveform");
        };
        const Dwell typed = second(config, change, false, label);
        same(typed, second(config, change, true, label + " rebuilt"), label + " against rebuilt");
        same(typed, reference(waveform, 1), label + " against the reference");
        require(typed.iq != unchanged.iq, label + " changed nothing");
        signal_present(typed, label);
        std::printf("%s: in place, equal to the rebuilt dwell and the reference\n", label.c_str());
      }
      // The first change pending before the first dwell: a restage of the pipeline setup()
      // built.
      const sim::Waveform& pending = family.changes.front().second;
      Simulator first;
      ok(first.setup(config), first, family.name + ": setup");
      ok(first.update_waveform(pending), first, family.name + ": pending waveform");
      ok(first.update_targets(base.targets()), first, family.name + ": targets");
      ok(first.execute(), first, family.name + ": dwell 0");
      in_place(first, family.name + " before the first dwell");
      same(typed_dwell(first),
           reference(pending, 0),
           family.name + " before the first dwell against the reference");
    }
  }

  // The base targets on knots that cover 30 dwells: constant velocities from their first
  // knot, over [-10 ms, 200 ms].
  struct LongTargets {
    std::vector<double> times{-0.01, 0.05, 0.1, 0.15, 0.2};
    std::vector<std::vector<std::array<double, 3>>> positions;
    std::vector<sim::TargetTrajectory> list;
    explicit LongTargets(const Base& base) {
      const std::array<std::array<double, 3>, 3> velocity{
          {{30.0, -100.0, 0.0}, {-50.0, 0.0, 0.0}, {10.0, -20.0, 0.0}}};
      for (std::size_t n = 0; n < base.target_list.size(); ++n) {
        const std::array<double, 3> start = base.target_list[n].position_m.front();
        std::vector<std::array<double, 3>> rows;
        rows.reserve(times.size());
        for (const double t : times)
          rows.push_back({start[0] + velocity[n][0] * (t + 0.01),
                          start[1] + velocity[n][1] * (t + 0.01),
                          start[2] + velocity[n][2] * (t + 0.01)});
        positions.push_back(rows);
      }
      for (std::size_t n = 0; n < base.target_list.size(); ++n) {
        sim::TargetTrajectory target = base.target_list[n];
        target.position_m = positions[n];
        target.velocity_m_s = {};
        list.push_back(target);
      }
    }
    LongTargets(const LongTargets&) = delete;
    LongTargets& operator=(const LongTargets&) = delete;
    [[nodiscard]] sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, list}; }
    // The reference's scene and platform for them (a static platform).
    [[nodiscard]] Overrides overrides() const {
      return {{"models.scene.params.trajectory", trajectory_yaml(update())},
              {"models.platform", static_platform_yaml()}};
    }
  };

  // A run of dwells with a waveform per dwell, and the same run rebuilt every dwell.
  struct Script {
    sim::SimulatorConfig config;
    std::vector<sim::Waveform> waveforms;  // dwell k runs waveforms[k]
    std::vector<std::string> reasons;      // "" in place, else the rebuild reason
  };

  std::vector<Dwell> run_script(const Script& script, bool rebuild, const std::string& name) {
    Base base;
    const LongTargets targets(base);
    sim::SimulatorConfig config = script.config;
    config.platforms = {};
    Simulator simulator;
    ok(simulator.setup(config), simulator, name + ": setup");
    probe(simulator, {.force_rebuild = rebuild});
    ok(simulator.update_targets(targets.update()), simulator, name + ": targets");
    std::vector<Dwell> dwells;
    for (std::size_t k = 0; k < script.waveforms.size(); ++k) {
      const std::string label = name + " dwell " + std::to_string(k);
      if (k) ok(simulator.update_waveform(script.waveforms[k]), simulator, label + ": update");
      ok(simulator.execute(), simulator, label);
      if (!rebuild && k) {
        if (script.reasons[k].empty())
          in_place(simulator, label);
        else
          reported(simulator, sim::DwellRoute::rebuilt, script.reasons[k], label);
      }
      dwells.push_back(typed_dwell(simulator));
    }
    return dwells;
  }

  void check_script(const Script& script, const std::string& name) {
    Base base;
    const LongTargets targets(base);
    const std::vector<Dwell> typed = run_script(script, false, name),
                             rebuilt = run_script(script, true, name + " rebuilt");
    for (std::size_t k = 0; k < typed.size(); ++k) {
      const std::string label = name + " dwell " + std::to_string(k);
      same(typed[k], rebuilt[k], label + " against rebuilt");
      Overrides edits = configured(script.waveforms[k], static_cast<std::int64_t>(k));
      for (const auto& edit : targets.overrides()) edits.push_back(edit);
      same(typed[k], run_reference(edits, 64, 1, 256).front(), label + " against the reference");
      signal_present(typed[k], label);
    }
    std::printf("%s: %zu dwells equal the rebuilt dwells and their references\n",
                name.c_str(),
                typed.size());
  }

  void codes() {
    Base base;
    // Phase codes of other lengths within capacity.max_chips 32; 33 rebuilds once.
    {
      Script script;
      script.config = base.config();
      script.config.capacity.max_chips = 32;
      const sim::Waveform start = base.waveform();
      std::vector<std::vector<std::array<double, 2>>> codes;
      for (const std::size_t count : {std::size_t{20},
                                      std::size_t{32},
                                      std::size_t{7},
                                      std::size_t{13},
                                      std::size_t{33},
                                      std::size_t{50},
                                      std::size_t{5}})
        codes.push_back(unit_chips(count, 0.05 * static_cast<double>(count)));
      script.waveforms.push_back(start);
      script.reasons.emplace_back();
      for (const std::vector<std::array<double, 2>>& code : codes) {
        sim::Waveform w = start;
        w.chips = code;
        script.waveforms.push_back(w);
        script.reasons.emplace_back(
            code.size() == 33 ? "the code length exceeded capacity.max_chips" : "");
      }
      check_script(script, "phase codes");
    }
    // Every Barker length within max_chips 13.
    {
      Script script;
      script.config = base.config();
      sim::Waveform w;
      w.carrier_hz = 9.5e9;
      w.peak_power_w = 100.0;
      w.family = F::barker;
      w.chip_duration_s = 1.0e-7;
      w.chip_count = 2;
      script.config.waveform = w;
      script.config.capacity.max_chips = 13;
      for (const std::int64_t count : {2, 3, 4, 5, 7, 11, 13, 4}) {
        w.chip_count = count;
        script.waveforms.push_back(w);
        script.reasons.emplace_back();
      }
      check_script(script, "Barker codes");
    }
    // Polyphase codes, lengths and roots within max_chips 64; a Frank code of 81 rebuilds.
    {
      Script script;
      script.config = base.config();
      sim::Waveform w;
      w.carrier_hz = 9.5e9;
      w.peak_power_w = 100.0;
      w.family = F::polyphase;
      w.chip_duration_s = 1.0e-7;
      w.code = sim::PolyphaseCode::frank;
      w.chip_count = 16;
      script.config.waveform = w;
      script.config.capacity.max_chips = 64;
      const auto add =
          [&](sim::PolyphaseCode code, std::int64_t count, std::int64_t root, const char* reason) {
            w.code = code;
            w.chip_count = count;
            w.sequence_index = root;
            script.waveforms.push_back(w);
            script.reasons.emplace_back(reason);
          };
      add(sim::PolyphaseCode::frank, 16, 1, "");
      add(sim::PolyphaseCode::p1, 16, 1, "");
      add(sim::PolyphaseCode::p2, 16, 1, "");
      add(sim::PolyphaseCode::p3, 25, 1, "");
      add(sim::PolyphaseCode::p4, 49, 1, "");
      add(sim::PolyphaseCode::zadoff_chu, 31, 3, "");
      add(sim::PolyphaseCode::zadoff_chu, 31, 7, "");
      add(sim::PolyphaseCode::frank, 64, 1, "");
      add(sim::PolyphaseCode::frank, 81, 1, "the code length exceeded capacity.max_chips");
      add(sim::PolyphaseCode::p3, 100, 1, "");
      check_script(script, "polyphase codes");
    }
    // A reserved table changes no byte.
    {
      sim::SimulatorConfig reserved = base.config();
      reserved.capacity.max_chips = 4096;
      const std::vector<std::array<double, 2>> other = unit_chips(13, 0.7);
      const auto run = [&](const sim::SimulatorConfig& config) {
        Simulator s;
        ok(s.setup(config), s, "setup");
        ok(s.update_targets(base.targets()), s, "targets");
        ok(s.execute(), s, "dwell 0");
        std::vector<Dwell> dwells{typed_dwell(s)};
        sim::Waveform w = base.waveform();
        w.chips = other;
        ok(s.update_waveform(w), s, "chips");
        ok(s.execute(), s, "dwell 1");
        dwells.push_back(typed_dwell(s));
        return dwells;
      };
      const std::vector<Dwell> a = run(reserved), b = run(base.config());
      for (std::size_t k = 0; k < a.size(); ++k)
        same(a[k], b[k], "max_chips 4096, dwell " + std::to_string(k));
      std::printf("max_chips 4096 changes no byte\n");
    }
    // A code near a large reserved capacity is applied in place: its chips fit the parameter
    // limit of the Session, which counts the reserved chips and not the configured code's.
    {
      sim::SimulatorConfig reserved = base.config();
      reserved.capacity.max_chips = 24000;
      Simulator s;
      ok(s.setup(reserved), s, "setup with max_chips 24000");
      ok(s.execute(), s, "dwell 0");
      sim::Waveform w = base.waveform();
      const std::vector<std::array<double, 2>> many = unit_chips(23000, 0.3);
      w.chips = many;
      ok(s.update_waveform(w), s, "23000 chips");
      ok(s.execute(), s, "23000 chips within max_chips 24000");
      reported(s, sim::DwellRoute::in_place, "", "23000 chips within max_chips 24000");
    }
    // A family switch and a stepped-FM step count rebuild; later changes are in place.
    {
      const LongTargets targets(base);
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      Simulator s;
      ok(s.setup(config), s, "setup");
      ok(s.update_targets(targets.update()), s, "targets");
      ok(s.execute(), s, "dwell 0");
      sim::Waveform w = base.waveform();
      w.family = F::lfm;
      w.duration_s = 1.0e-6;
      w.bandwidth_hz = 5.0e6;
      ok(s.update_waveform(w), s, "an LFM pulse");
      ok(s.execute(), s, "lfm");
      reported(s, sim::DwellRoute::rebuilt, "waveform.family changed", "a family switch");
      w.bandwidth_hz = 6.0e6;
      ok(s.update_waveform(w), s, "a bandwidth");
      ok(s.execute(), s, "bandwidth");
      in_place(s, "a bandwidth after the switch");
      w.family = F::stepped_fm;
      w.sample_rate_hz = 40.0e6;
      w.num_steps = 8;
      w.step_duration_s = 2.0e-7;
      w.frequency_step_hz = 1.0e6;
      ok(s.update_waveform(w), s, "stepped FM");
      ok(s.execute(), s, "stepped FM");
      reported(s, sim::DwellRoute::rebuilt, "waveform.family changed", "stepped FM");
      w.num_steps = 6;
      ok(s.update_waveform(w), s, "six steps");
      ok(s.execute(), s, "six steps");
      reported(s, sim::DwellRoute::rebuilt, "waveform.num_steps changed", "a step count");
      w.frequency_step_hz = 1.2e6;
      ok(s.update_waveform(w), s, "a frequency step");
      ok(s.execute(), s, "frequency step");
      in_place(s, "a frequency step after the step count");
      std::printf("a family switch and a step count rebuild; later changes are in place\n");
    }
    // A Barker code's chip capacity is 13 at most: after a phase code raised it to 26, a
    // switch to the Barker family lowers it to 13 (and writes no chip_capacity for 13 chips).
    {
      sim::SimulatorConfig config = base.config();
      config.waveform.family = F::barker;
      config.waveform.chip_count = 7;
      detail::ConfigData data;
      config::Error error{};
      require(is_ok(detail::own_config(config, data, error)), "own_config of a Barker code");
      data.capacity.max_chips = 26;
      detail::fit_capacity(data);
      require(data.capacity.max_chips == 13,
              "a Barker code kept chip capacity " + std::to_string(data.capacity.max_chips));
      detail::PipelineBuild build;
      require(is_ok(detail::build_pipeline(data, {Epoch{kEpoch}, 1, 0}, build, error)),
              "build_pipeline of a Barker code");
      const ParamTree* capacity =
          build.pipeline.find("models")->find("waveform")->find("params")->find("chip_capacity");
      require(capacity != nullptr && capacity->integer() == 13,
              "the Barker code's pipeline does not reserve 13 chips");
      // Through the Simulator: 20 chips (raised to 26), then Barker 7 (a family switch, 13),
      // then Barker 13 in place, equal to its reference.
      const LongTargets targets(base);
      sim::SimulatorConfig start = base.config();
      start.platforms = {};
      Simulator s;
      ok(s.setup(start), s, "Barker capacity: setup");
      ok(s.update_targets(targets.update()), s, "Barker capacity: targets");
      ok(s.execute(), s, "Barker capacity: dwell 0");
      sim::Waveform w = base.waveform();
      const std::vector<std::array<double, 2>> twenty = unit_chips(20, 0.3);
      w.chips = twenty;
      ok(s.update_waveform(w), s, "20 chips");
      ok(s.execute(), s, "20 chips");
      reported(s, sim::DwellRoute::rebuilt, "the code length exceeded capacity.max_chips", "20");
      w.family = F::barker;
      w.chip_count = 7;
      ok(s.update_waveform(w), s, "Barker 7");
      ok(s.execute(), s, "Barker 7");
      reported(s, sim::DwellRoute::rebuilt, "waveform.family changed", "Barker 7");
      w.chip_count = 13;
      ok(s.update_waveform(w), s, "Barker 13");
      ok(s.execute(), s, "Barker 13");
      in_place(s, "Barker 13 after the switch");
      Overrides edits = configured(w, 3);
      for (const auto& edit : targets.overrides()) edits.push_back(edit);
      same(typed_dwell(s), run_reference(edits, 64, 1, 256).front(), "Barker 13 after the switch");
      std::printf("a Barker code's chip capacity is lowered to 13\n");
    }
    // A raised chip capacity the device budget cannot hold: the rebuild is tried again with
    // the code's own length, and the dwell runs. 2.25 MiB holds a table of 50001 chips but not
    // one of 100000.
    {
      const LongTargets targets(base);
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      config.waveform.family = F::polyphase;
      config.waveform.code = sim::PolyphaseCode::p4;
      config.waveform.chip_count = 16;
      config.waveform.chip_duration_s = 1.0e-10;
      config.capacity.max_chips = 50000;
      config.advanced.device_memory_budget_bytes = std::int64_t{2304} << 10;
      sim::SimulatorConfig doubled = config;
      doubled.capacity.max_chips = 100000;
      Simulator refused;
      require(refused.setup(doubled).code == StatusCode::work_limit,
              "the budget holds a table of 100000 chips");
      const auto run = [&](const sim::SimulatorConfig& c, std::int64_t chips) {
        Simulator s;
        ok(s.setup(c), s, "fallback: setup");
        ok(s.update_targets(targets.update()), s, "fallback: targets");
        ok(s.execute(), s, "fallback: dwell 0");
        sim::Waveform w = c.waveform;
        w.chip_count = chips;
        ok(s.update_waveform(w), s, "fallback: a longer code");
        ok(s.execute(), s, "fallback: dwell 1");
        return std::pair{typed_dwell(s), record_of(s)};
      };
      const auto [typed, record] = run(config, 50001);
      require(record.route == detail::Route::rebuilt &&
                  record.reason == "the code length exceeded capacity.max_chips",
              "fallback: the longer code did not rebuild for the capacity: " + record.reason);
      sim::SimulatorConfig exact = config;
      exact.waveform.chip_count = 50001;
      exact.capacity.max_chips = 0;
      Simulator fresh;
      ok(fresh.setup(exact), fresh, "fallback: reference setup");
      ok(fresh.update_targets(targets.update()), fresh, "fallback: reference targets");
      ok(fresh.execute(), fresh, "fallback: reference dwell 0");
      ok(fresh.execute(), fresh, "fallback: reference dwell 1");
      same(typed, typed_dwell(fresh), "fallback: the dwell against a code-length capacity");
      std::printf("a raised chip capacity over the budget falls back to the code's length\n");
    }
    // A chip table the device budget cannot hold is refused at setup(); the Simulator keeps
    // working with its previous configuration.
    {
      Simulator s;
      ok(s.setup(base.config()), s, "setup");
      ok(s.update_targets(base.targets()), s, "targets");
      ok(s.execute(), s, "dwell 0");
      const Dwell before = typed_dwell(s);
      sim::SimulatorConfig huge = base.config();
      huge.capacity.max_chips = 2147483647;  // 48 GiB of chips and edges
      const Status refused = s.setup(huge);
      require(refused.code == StatusCode::work_limit,
              std::string("an unaffordable chip table was not refused with work_limit: ") +
                  (refused.message ? refused.message : ""));
      std::printf("max_chips 2^31-1: setup() refused (%s at %s)\n",
                  refused.message,
                  s.last_error().path);
      ok(s.update_targets(base.targets()), s, "targets after the refusal");
      ok(s.execute(), s, "dwell 1 after the refusal");
      same(typed_dwell(s),
           run_reference(dwell_overrides(1, kEpoch + kDwellNs, 64), 64, 1, 256).front(),
           "the dwell after the refused setup()");
      require(before.iq != typed_dwell(s).iq, "the dwells after the refusal did not advance");
      // A fresh Simulator refuses it the same way and stays usable.
      Simulator fresh;
      require(fresh.setup(huge).code == StatusCode::work_limit, "a fresh setup() was not refused");
      ok(fresh.setup(base.config()), fresh, "a fresh setup() after the refusal");
    }
  }

  // Many targets on one shared knot grid, around 600 to 2000 m.
  struct Crowd {
    std::vector<double> times{-0.01, 0.2};
    std::vector<std::vector<std::array<double, 3>>> positions;
    std::vector<sim::TargetTrajectory> list;
    explicit Crowd(std::size_t count) {
      positions.resize(count);
      for (std::size_t n = 0; n < count; ++n) {
        const auto i = static_cast<double>(n);
        const double range = 600.0 + std::fmod(i * 1.37, 1400.0);
        const double angle = 0.001 * i;
        for (const double t : times)
          positions[n].push_back(
              {range * std::cos(angle) + 20.0 * t, range * std::sin(angle), 5.0 + 0.01 * i});
        sim::TargetTrajectory target;
        target.id = static_cast<std::int64_t>(n) + 1;
        target.rcs_sqm = 1.0 + 0.01 * i;
        target.fluctuation = static_cast<sim::Fluctuation>(n % 5);
        target.position_m = positions[n];
        list.push_back(target);
      }
    }
    Crowd(const Crowd&) = delete;
    Crowd& operator=(const Crowd&) = delete;
    [[nodiscard]] sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, list}; }
  };

  // A sequence of dwells with `changes[k]` before dwell k + 1, in place (each reported in
  // place) and with every dwell rebuilt: equal, identity included.
  void against_rebuilt(const sim::SimulatorConfig& config,
                       const sim::TargetUpdate& targets,
                       const std::vector<std::function<void(Simulator&)>>& changes,
                       const std::string& name,
                       std::int64_t max_targets = 0) {
    const auto run = [&](bool rebuild) {
      sim::SimulatorConfig c = config;
      if (max_targets) c.scene.max_targets = max_targets;
      Simulator s;
      ok(s.setup(c), s, name + ": setup");
      probe(s, {.force_rebuild = rebuild, .record_ids = true});
      ok(s.update_targets(targets), s, name + ": targets");
      ok(s.execute(), s, name + ": dwell 0");
      std::vector<std::pair<Dwell, detail::DwellRecord>> dwells;
      for (std::size_t k = 0; k < changes.size(); ++k) {
        const std::string label = name + " dwell " + std::to_string(k + 1);
        changes[k](s);
        ok(s.execute(), s, label);
        if (!rebuild) in_place(s, label);
        dwells.emplace_back(typed_dwell(s), record_of(s));
      }
      return dwells;
    };
    const auto typed = run(false), rebuilt = run(true);
    for (std::size_t k = 0; k < typed.size(); ++k) {
      const std::string label = name + " dwell " + std::to_string(k + 1);
      same(typed[k].first, rebuilt[k].first, label + " against rebuilt");
      require(typed[k].second.collection_id == rebuilt[k].second.collection_id &&
                  typed[k].second.id_offset == rebuilt[k].second.id_offset &&
                  typed[k].second.transmission_ids == rebuilt[k].second.transmission_ids,
              label + ": the identity differs");
    }
    std::printf("%s: %zu in-place dwells equal the rebuilt ones\n", name.c_str(), typed.size());
  }

  void combined() {
    Base base;
    const std::vector<std::array<double, 2>> twenty = unit_chips(20, 0.3),
                                             seven = unit_chips(7, 0.9);
    // Everything in one dwell, with analytic antennas and a gain.
    {
      sim::SimulatorConfig config = base.config();
      config.antenna.transmit = {.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 0.9,
                                 .el_beamwidth_rad = 0.9,
                                 .power_gain = 1000.0};
      config.antenna.receive = config.antenna.transmit;
      config.receiver.gain = 2.0;
      config.capacity.max_chips = 32;
      // The platform's knots moved 1 m in y, the targets' 3 m in x.
      std::vector<std::array<double, 3>> platform_moved = base.platform_position,
                                         t0_moved = base.t0_position;
      for (auto& row : platform_moved) row[1] += 1.0;
      for (auto& row : t0_moved) row[0] += 3.0;
      std::vector<sim::TargetTrajectory> moved = base.target_list;
      moved[0].position_m = t0_moved;
      const sim::TargetUpdate moved_targets{{Epoch{kEpoch}, base.times}, moved};
      sim::PlatformTrajectory platform = base.platforms.front().trajectory;
      platform.position_m = platform_moved;
      const auto everything = [&](Simulator& s) {
        sim::Timing t = base.timing();
        t.prf_hz = 12000.0;
        t.pulses = 48;
        t.sample_delay_s = 2.5e-6;
        ok(s.update_timing(t), s, "timing");
        sim::Waveform w = base.waveform();
        w.carrier_hz = 9.6e9;
        w.peak_power_w = 150.0;
        w.chip_duration_s = 1.2e-7;
        w.chips = twenty;
        ok(s.update_waveform(w), s, "waveform, carrier and power");
        ok(s.update_targets(moved_targets), s, "targets");
        ok(s.update_platform(platform), s, "platform");
        ok(s.update_beam({0.03, 0.02}), s, "beam");
        sim::Receiver r = config.receiver;
        r.gain = 3.0;
        ok(s.update_receiver(r), s, "gain");
      };
      const auto waveform_only = [&](Simulator& s) {
        sim::Waveform w = base.waveform();
        w.carrier_hz = 9.6e9;
        w.peak_power_w = 150.0;
        w.chips = seven;
        ok(s.update_waveform(w), s, "seven chips");
      };
      against_rebuilt(config,
                      base.targets(),
                      {everything, waveform_only, [](Simulator&) {}},
                      "timing, transmit, targets, knots, beam, gain and waveform");
    }
    // An LFM pulse's bandwidth and duration with history pulses: the synthesizer's look-back
    // check reads the new support.
    {
      sim::SimulatorConfig config = base.config();
      config.timing.history_pulses = 2;
      config.waveform.family = F::lfm;
      config.waveform.duration_s = 1.0e-6;
      config.waveform.bandwidth_hz = 5.0e6;
      const auto change = [&](double duration, double bandwidth) {
        return [=](Simulator& s) {
          sim::Waveform w = config.waveform;
          w.duration_s = duration;
          w.bandwidth_hz = bandwidth;
          ok(s.update_waveform(w), s, "an LFM pulse");
        };
      };
      against_rebuilt(config,
                      base.targets(),
                      {change(2.0e-6, 5.0e6), change(2.0e-6, -8.0e6), change(0.5e-6, 3.0e6)},
                      "LFM with history pulses");
      // A phase code of another length with history pulses.
      sim::SimulatorConfig coded = base.config();
      coded.timing.history_pulses = 2;
      coded.capacity.max_chips = 32;
      against_rebuilt(coded,
                      base.targets(),
                      {[&](Simulator& s) {
                        sim::Waveform w = base.waveform();
                        w.chips = twenty;
                        w.support_origin_s = 1.0e-7;
                        ok(s.update_waveform(w), s, "20 chips");
                      }},
                      "a phase code with history pulses");
    }
    // With the direct path, and with a receive array.
    {
      sim::SimulatorConfig config = base.config();
      // From a transmitter 0.1 m from the one receive element.
      config.advanced.synthesis.direct_path = true;
      static const std::vector<std::array<double, 3>> kElement{{0.0, 0.0, 0.0}};
      config.antenna.array = sim::ReceiveArray{kElement, std::array<double, 3>{0.1, 0.0, 0.0}};
      config.capacity.max_chips = 32;
      const auto chips = [&](const std::vector<std::array<double, 2>>& code, double chip) {
        return [&base, &code, chip](Simulator& s) {
          sim::Waveform w = base.waveform();
          w.chips = code;
          w.chip_duration_s = chip;
          ok(s.update_waveform(w), s, "chips");
        };
      };
      against_rebuilt(config,
                      base.targets(),
                      {chips(twenty, 1.1e-7), chips(seven, 0.9e-7)},
                      "the direct path");
      static const std::vector<std::array<double, 3>> kOffsets{{0.0, 0.0, 0.0},
                                                               {0.0, 0.015, 0.0},
                                                               {0.0, 0.03, 0.0},
                                                               {0.0, 0.045, 0.0}};
      sim::SimulatorConfig array = base.config();
      array.antenna.array = sim::ReceiveArray{kOffsets, std::nullopt};
      array.capacity.max_chips = 32;
      against_rebuilt(array,
                      base.targets(),
                      {chips(twenty, 1.1e-7), chips(seven, 0.9e-7)},
                      "a receive array");
    }
    // 1100 targets: the synthesizer's large-batch recurrence over the code's chips.
    {
      const Crowd crowd(1100);
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      config.capacity.max_chips = 32;
      against_rebuilt(config,
                      crowd.update(),
                      {[&](Simulator& s) {
                         sim::Waveform w = base.waveform();
                         w.chips = twenty;
                         ok(s.update_waveform(w), s, "20 chips");
                       },
                       [&](Simulator& s) {
                         sim::Waveform w = base.waveform();
                         w.chips = seven;
                         w.chip_duration_s = 1.5e-7;
                         ok(s.update_waveform(w), s, "7 chips");
                       }},
                      "1100 targets",
                      1100);
    }
  }

  // The complex samples of pulse `p` of a single-channel dwell.
  std::vector<std::complex<float>> pulse_samples(const Dwell& dwell, std::int64_t p) {
    std::vector<std::complex<float>> out(static_cast<std::size_t>(dwell.samples));
    std::memcpy(out.data(),
                dwell.iq.data() + static_cast<std::size_t>(p * dwell.samples) * 8,
                out.size() * 8);
    return out;
  }

  double energy(const Dwell& dwell) {
    return mean_power(dwell) * static_cast<double>(dwell.pulses * dwell.samples);
  }

  void physics() {
    Base base;
    // One static target at a two-way delay of 10.025 us (half a sample past a sample
    // instant, so every pulse covers whole samples), a static platform, isotropic antennas,
    // no noise.
    const double range = 299792458.0 * 10.025e-6 / 2;
    const std::vector<double> times{-0.01, 0.1};
    const std::vector<std::array<double, 3>> still{{range, 0.0, 0.0}, {range, 0.0, 0.0}};
    const std::vector<std::array<double, 3>> zero{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    sim::TargetTrajectory target;
    target.id = 1;
    target.rcs_sqm = 10.0;
    target.position_m = still;
    target.velocity_m_s = zero;
    const std::vector<sim::TargetTrajectory> targets{target};
    sim::SimulatorConfig config = base.config();
    config.platforms = {};
    config.receiver = {};
    config.waveform.family = F::lfm;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 5.0e6;
    const auto run = [&](const sim::SimulatorConfig& c, const std::vector<sim::Waveform>& later) {
      Simulator s;
      ok(s.setup(c), s, "setup");
      ok(s.update_targets({{Epoch{kEpoch}, times}, targets}), s, "target");
      ok(s.execute(), s, "dwell 0");
      std::vector<Dwell> dwells{typed_dwell(s)};
      for (const sim::Waveform& w : later) {
        ok(s.update_waveform(w), s, "waveform");
        ok(s.execute(), s, "dwell");
        in_place(s, "physics");
        dwells.push_back(typed_dwell(s));
      }
      return dwells;
    };
    // The chirp rate: the second difference of the echo phase is 2 pi B / (T fs^2).
    const auto chirp_rate = [](const Dwell& dwell) {
      const std::vector<std::complex<float>> x = pulse_samples(dwell, 0);
      float peak = 0;
      for (const auto& v : x) peak = std::max(peak, std::abs(v));
      std::vector<std::size_t> echo;
      for (std::size_t n = 0; n < x.size(); ++n)
        if (std::abs(x[n]) > 0.5F * peak) echo.push_back(n);
      require(echo.size() > 8, "the echo is too short");
      double sum = 0;
      int terms = 0;
      // Interior samples only: the first and last may be partly outside the pulse.
      for (std::size_t i = 2; i + 2 < echo.size(); ++i) {
        const std::size_t n = echo[i];
        const std::complex<double> a(x[n - 1]), b(x[n]), c(x[n + 1]);
        sum += std::arg(c * std::conj(b) * std::conj(b * std::conj(a)));
        ++terms;
      }
      const double fs = 20.0e6;
      return sum / terms * fs * fs / (2 * std::numbers::pi);
    };
    sim::Waveform wide = config.waveform, longer = config.waveform;
    wide.bandwidth_hz = 10.0e6;
    longer.duration_s = 2.0e-6;
    const std::vector<Dwell> lfm = run(config, {wide, longer});
    for (const auto& [dwell, slope, label] :
         {std::tuple{lfm.data(), 5.0e12, "5 MHz over 1 us"},
          std::tuple{&lfm[1], 1.0e13, "10 MHz over 1 us (in place)"},
          std::tuple{&lfm[2], 2.5e12, "5 MHz over 2 us (in place)"}}) {
      const double measured = chirp_rate(*dwell);
      std::printf("chirp rate, %s: %.6g Hz/s (B / T %.6g)\n", label, measured, slope);
      require(std::abs(measured / slope - 1) < 1e-3, std::string("chirp rate, ") + label);
    }
    const double ratio = energy(lfm[2]) / energy(lfm[0]);
    std::printf("echo energy, 2 us against 1 us: %.6f\n", ratio);
    require(std::abs(ratio - 2) < 2e-3, "the echo energy did not double with the duration");

    // A phase code: the energy doubles with the chip count; the echo correlates with the code
    // sent.
    sim::SimulatorConfig coded = config;
    coded.waveform = base.waveform();
    const std::vector<std::array<double, 2>> ten = unit_chips(10, 0.7),
                                             twenty = unit_chips(20, 0.37);
    coded.waveform.chips = ten;
    coded.capacity.max_chips = 32;
    sim::Waveform second = coded.waveform;
    second.chips = twenty;
    const std::vector<Dwell> codes = run(coded, {second});
    const double code_ratio = energy(codes[1]) / energy(codes[0]);
    std::printf("echo energy, 20 chips against 10: %.6f\n", code_ratio);
    require(std::abs(code_ratio - 2) < 2e-3, "the echo energy did not double with the chips");
    // Normalized correlation peak of pulse 0 with a replica of two samples per chip.
    const auto correlation = [](const Dwell& dwell, const std::vector<std::array<double, 2>>& c) {
      const std::vector<std::complex<float>> x = pulse_samples(dwell, 0);
      std::vector<std::complex<double>> replica;
      for (const auto& chip : c)
        for (int k = 0; k < 2; ++k) replica.emplace_back(chip[0], chip[1]);
      double best = 0, energy_x = 0;
      for (const auto& v : x) energy_x += std::norm(std::complex<double>(v));
      for (std::size_t lag = 0; lag + replica.size() <= x.size(); ++lag) {
        std::complex<double> sum = 0;
        for (std::size_t i = 0; i < replica.size(); ++i)
          sum += std::complex<double>(x[lag + i]) * std::conj(replica[i]);
        best = std::max(best, std::abs(sum));
      }
      return best / std::sqrt(energy_x * static_cast<double>(replica.size()));
    };
    // Twenty chips sent: the replica of the code sent matches it far better than the old one.
    const double own = correlation(codes[1], twenty),
                 old = correlation(codes[1], unit_chips(20, 0.7));
    std::printf("correlation with the code sent %.4f, with another code %.4f\n", own, old);
    require(own > 0.9 && own > 2 * old, "the echo does not follow the new code");
  }

  const std::map<std::string, std::function<void()>> kChecks{{"waveform.alone", alone},
                                                             {"waveform.codes", codes},
                                                             {"waveform.combined", combined},
                                                             {"waveform.physics", physics}};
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
