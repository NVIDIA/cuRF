// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Session::rearm and Session::restage with waveform entries (DwellUpdate::params) for
 * curf.simulation.waveform.pulsed: every family's parameters and phase codes of other
 * lengths within chip_capacity, against pipelines configured for each dwell.
 *
 * The pipeline is tests/simulator/reference_pd.yaml run through Session::configure_yaml with
 * the simulation types registered as built-ins (tests/simulator/support.hpp), its targets on
 * knots that cover several dwells and a static platform. A pipeline configured for dwell k has
 * that dwell's epoch, collection ID 1 + k, transmission_id_offset 64 k and the dwell's
 * waveform parameters, without chip_capacity.
 *
 * Each check is one CTest (session.waveform.<check>), selected by its name on the command line:
 * - families: for each family, entries changing its parameters (LFM bandwidth and duration,
 *   Gaussian sigma and support, rectangular duration and origin, barker13 chip duration, a
 *   phase code's chip duration and origin, Barker 7 to 13 chips, Frank 16 to P4 25, a
 *   Zadoff-Chu root, stepped-FM frequency step and step duration) in a re-arm (dwell 1, then
 *   kept by a re-arm without entries) and in a restage (dwell 0) equal, byte for byte (IQ,
 *   pulse times, noise power, start, block headers and transmission IDs), a pipeline
 *   configured with them.
 * - codes: chip_capacity 32: entries of 20, 7 and 32 chips in re-arms and of 32 in a restage
 *   equal configured pipelines; chips of the same count through DwellChips equal the same
 *   chips through an entry, and an entry after DwellChips (a new chip duration) equals its
 *   configured pipeline; without chip_capacity a 13-chip pipeline takes 7 chips and 13 again.
 * - refusals: a family switch, a chip_capacity change and a stepped-FM step count
 *   (not_supported), 33 chips over chip_capacity 32 (work_limit), an entry whose own
 *   chip_capacity is below its code (32 for 33 chips, 8 for 13: invalid_argument, the model
 *   cannot be constructed from it), a chip off unit magnitude (invalid_argument), chips and
 *   an entry for the waveform in one update (invalid_argument); the next dwell equals the one
 *   without them.
 * - restores: re-arms with waveform entries refused after the model took them (block epochs
 *   beyond the Epoch range), twice in a row, after an accepted 7-chip entry and after
 *   DwellChips replaced the chips: the next re-arm without entries equals the run without the
 *   refused calls.
 * - combined: one re-arm with a waveform entry (20 chips, a chip duration), a timeline entry
 *   (carrier and PRF), both antennas' mountings and a receiver gain equals a pipeline
 *   configured with all of them; a restage with the same entries likewise.
 * - history: look-back pipelines (two history pulses): with a non-causal Gaussian pulse (whose
 *   blocks point synthesis refuses, so only collection starts run), re-arms without entries
 *   are accepted and an entry that moves the support origin is refused; with targets, a
 *   rectangular pulse's support origin moved before 0 is refused (not_supported) and one moved
 *   after 0 is accepted and equals its configured pipeline; with a carrier capacity of 1100 and
 *   no planned recurrence scratch (a pulse starting after the look-back span), an origin that
 *   gives a pass count above 0 is refused, and a re-arm without entries is accepted; with a
 *   carrier capacity of 1100 and a pulse from 0 (a pass count above 0), an origin after the
 *   look-back span (a pass count of 0) is accepted and equals its configured pipeline.
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/simulator/config/tree.hpp>
#include <functional>
#include <limits>
#include <map>

#include "support.hpp"

namespace {
  using namespace simtest;
  using F = sim::WaveformFamily;

  constexpr std::int64_t kDwellNs = 6400000;  // 64 pulses at 10 kHz

  // The base targets on knots over [-10 ms, 200 ms] with constant velocities.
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
  };

  // The scene and platform every pipeline of this test has.
  Overrides scene() {
    static const Base base;
    static const LongTargets targets(base);
    static const Overrides edits{{"models.scene.params.trajectory",
                                  trajectory_yaml({{Epoch{kEpoch}, targets.times}, targets.list})},
                                 {"models.platform", static_platform_yaml()}};
    return edits;
  }

  Overrides with(Overrides edits, const Overrides& more) {
    edits.insert(edits.end(), more.begin(), more.end());
    return edits;
  }

  // reference_pd.yaml configured for dwell k with the waveform `w` (and chip_capacity when
  // `capacity` is above 0).
  Overrides configured(const sim::Waveform& w, std::int64_t k, std::int64_t capacity = 0) {
    Overrides edits = with(scene(), dwell_overrides(k, kEpoch + k * kDwellNs, 64));
    edits.push_back(waveform_override(w, capacity));
    return edits;
  }

  Dwell reference(const Overrides& edits) { return run_reference(edits, 64, 1, 256).front(); }

  std::vector<std::array<double, 2>> unit_chips(std::size_t count, double rate) {
    std::vector<std::array<double, 2>> chips;
    for (std::size_t j = 0; j < count; ++j) {
      const double phase = rate * static_cast<double>(j * j);
      chips.push_back({std::cos(phase), std::sin(phase)});
    }
    return chips;
  }

  class Prepared {
   public:
    explicit Prepared(const Overrides& overrides, const std::string& text = reference_yaml()) {
      ComposerOptions options;
      options.builtins = builtins;
      session_ = std::make_unique<Session>(options);
      std::vector<CompositionOverride> edits;
      for (const auto& [path, value] : overrides)
        edits.push_back({{path.data(), path.size()}, {value.data(), value.size()}});
      config::Error error{};
      require(is_ok(session_->configure_yaml({text.data(), text.size()},
                                             edits.data(),
                                             edits.size(),
                                             error)),
              std::string("configure: ") + error.path + ": " + error.message);
      const std::string context_text = context_yaml();
      require(is_ok(RunContextOwner::from_yaml({context_text.data(), context_text.size()},
                                               context_,
                                               error)),
              std::string("context: ") + error.message);
      require(is_ok(Stream::create(0, stream_)), "stream");
      require(is_ok(session_->set_consumer_streams({&stream_, 1})), "consumer streams");
      RunContext run{};
      require(is_ok(context_.context(run)), "context view");
      require(is_ok(session_->prepare(run, context_.owner(), error)),
              std::string("prepare: ") + error.path + ": " + error.message);
    }
    Prepared(const Prepared&) = delete;
    Prepared& operator=(const Prepared&) = delete;
    ~Prepared() {
      (void)session_->close();
      (void)context_.drain();
    }
    Session& session() { return *session_; }
    Dwell run() {
      Dwell dwell;
      run_reference_dwell(*session_, 64, 1, 256, 0, dwell);
      return dwell;
    }

   private:
    Stream stream_;
    RunContextOwner context_;
    std::unique_ptr<Session> session_;
  };

  // Parameter trees and the entries that view them.
  struct Entries {
    std::vector<ParamTree> trees;
    std::vector<std::string> names;
    std::vector<DwellParams> entries;
    std::vector<c128> chip_values;
    std::optional<DwellChips> chips;
    Entries() = default;
    Entries(const Entries&) = delete;
    Entries& operator=(const Entries&) = delete;
    Entries& add(const std::string& model, ParamTree tree) {
      names.push_back(model);
      trees.push_back(std::move(tree));
      return *this;
    }
    Entries& waveform(const sim::Waveform& w, std::int64_t capacity = 0) {
      return add("waveform", waveform_params(w, capacity));
    }
    Entries& code(const std::vector<std::array<double, 2>>& values) {
      for (const auto& chip : values) chip_values.emplace_back(chip[0], chip[1]);
      chips = DwellChips{{"waveform", 8}, chip_values};
      return *this;
    }
    DwellUpdate update(std::optional<Epoch> start = std::nullopt) {
      entries.clear();
      for (std::size_t i = 0; i < trees.size(); ++i)
        entries.push_back({{names[i].data(), names[i].size()}, trees[i].view()});
      DwellUpdate value;
      value.start = start;
      value.params = entries;
      if (chips) value.chips = {&*chips, 1};
      return value;
    }
  };

  void accepted(Status status, const std::string& label) {
    require(is_ok(status), label + ": " + (status.message ? status.message : ""));
  }

  void refused(Status status, StatusCode code, const std::string& text, const std::string& label) {
    const std::string message = status.message ? status.message : "";
    require(status.code == code && message.find(text) != std::string::npos,
            label + ": expected a refusal containing \"" + text + "\", got \"" + message + "\"");
    std::printf("%s: refused (%s)\n", label.c_str(), message.c_str());
  }

  // Samples, accessors, block headers and transmission IDs of two dwells.
  void equal(const Dwell& dwell, const Dwell& configured_dwell, const std::string& label) {
    same(dwell, configured_dwell, label);
    require(dwell.headers.size() == configured_dwell.headers.size() &&
                std::memcmp(dwell.headers.data(),
                            configured_dwell.headers.data(),
                            dwell.headers.size() * sizeof(BlockHeader)) == 0,
            label + ": block headers differ");
    require(dwell.window_ids == configured_dwell.window_ids, label + ": transmission IDs differ");
  }

  sim::Waveform family_waveform(F family) {
    sim::Waveform w;
    w.carrier_hz = 9.5e9;
    w.peak_power_w = 100.0;
    w.family = family;
    return w;
  }

  void families() {
    Base base;
    struct Case {
      std::string name;
      sim::Waveform before, after;
      std::int64_t capacity = 0;
    };
    std::vector<Case> cases;
    sim::Waveform w = family_waveform(F::lfm);
    w.duration_s = 1.0e-6;
    w.bandwidth_hz = 5.0e6;
    sim::Waveform v = w;
    v.bandwidth_hz = -8.0e6;
    v.duration_s = 1.5e-6;
    cases.push_back({"lfm bandwidth and duration", w, v});
    w = family_waveform(F::gaussian);
    w.sigma_s = 2.0e-7;
    w.support_sigma = 4.0;
    v = w;
    v.sigma_s = 3.0e-7;
    v.support_sigma = 3.5;
    cases.push_back({"gaussian sigma and support", w, v});
    w = family_waveform(F::rectangular);
    w.duration_s = 5.0e-7;
    v = w;
    v.duration_s = 8.0e-7;
    v.support_origin_s = 1.0e-7;
    cases.push_back({"rectangular duration and origin", w, v});
    w = family_waveform(F::barker13);
    w.chip_duration_s = 1.0e-7;
    v = w;
    v.chip_duration_s = 1.5e-7;
    cases.push_back({"barker13 chip duration", w, v});
    w = base.waveform();
    v = w;
    v.chip_duration_s = 1.2e-7;
    v.support_origin_s = -5.0e-8;
    cases.push_back({"phase_code chip duration and origin", w, v});
    w = family_waveform(F::barker);
    w.chip_count = 7;
    w.chip_duration_s = 1.0e-7;
    v = w;
    v.chip_count = 13;
    cases.push_back({"barker 7 to 13 chips", w, v, 13});
    w = family_waveform(F::polyphase);
    w.code = sim::PolyphaseCode::frank;
    w.chip_count = 16;
    w.chip_duration_s = 1.0e-7;
    v = w;
    v.code = sim::PolyphaseCode::p4;
    v.chip_count = 25;
    cases.push_back({"Frank 16 to P4 25", w, v, 64});
    w.code = sim::PolyphaseCode::zadoff_chu;
    w.chip_count = 31;
    w.sequence_index = 3;
    v = w;
    v.sequence_index = 7;
    cases.push_back({"a Zadoff-Chu root", w, v});
    w = family_waveform(F::stepped_fm);
    w.sample_rate_hz = 40.0e6;
    w.num_steps = 8;
    w.step_duration_s = 2.0e-7;
    w.frequency_step_hz = 1.0e6;
    w.start_frequency_hz = -4.0e6;
    v = w;
    v.frequency_step_hz = 1.2e6;
    v.step_duration_s = 2.5e-7;
    cases.push_back({"stepped_fm frequency step and step duration", w, v});
    for (const Case& c : cases) {
      const Overrides setup = with(scene(), {waveform_override(c.before, c.capacity)});
      {
        Prepared prepared(setup);
        equal(prepared.run(), reference(configured(c.before, 0)), c.name + ": dwell 0");
        Entries entries;
        entries.waveform(c.after, c.capacity);
        accepted(prepared.session().rearm(entries.update()), c.name + ": re-arm");
        const Dwell first = prepared.run();
        equal(first, reference(configured(c.after, 1)), c.name + ": re-armed dwell 1");
        require(first.iq != reference(configured(c.before, 1)).iq,
                c.name + ": the entry changed nothing");
        accepted(prepared.session().rearm({}), c.name + ": re-arm without entries");
        equal(prepared.run(), reference(configured(c.after, 2)), c.name + ": dwell 2 keeps it");
      }
      {
        Prepared prepared(setup);
        Entries entries;
        entries.waveform(c.after, c.capacity);
        accepted(prepared.session().restage(entries.update()), c.name + ": restage");
        equal(prepared.run(), reference(configured(c.after, 0)), c.name + ": restaged");
      }
      std::printf("%s: re-armed and restaged dwells equal configured pipelines\n", c.name.c_str());
    }
  }

  void codes() {
    Base base;
    const sim::Waveform start = base.waveform();
    const auto coded = [&](const std::vector<std::array<double, 2>>& chips, double chip = 1e-7) {
      sim::Waveform w = start;
      w.chips = chips;
      w.chip_duration_s = chip;
      return w;
    };
    const std::vector<std::array<double, 2>> twenty = unit_chips(20, 0.3),
                                             seven = unit_chips(7, 0.9),
                                             thirty_two = unit_chips(32, 0.05),
                                             other13 = unit_chips(13, 0.4);
    const Overrides setup = with(scene(), {waveform_override(start, 32)});
    {
      Prepared prepared(setup);
      prepared.run();
      std::int64_t k = 1;
      for (const auto* chips : {&twenty, &seven, &thirty_two}) {
        Entries entries;
        entries.waveform(coded(*chips), 32);
        const std::string label = std::to_string(chips->size()) + " chips";
        accepted(prepared.session().rearm(entries.update()), label);
        equal(prepared.run(), reference(configured(coded(*chips), k)), label);
        ++k;
      }
      Prepared restaged(setup);
      Entries entries;
      entries.waveform(coded(thirty_two), 32);
      accepted(restaged.session().restage(entries.update()), "a restage of 32 chips");
      equal(restaged.run(), reference(configured(coded(thirty_two), 0)), "restaged 32 chips");
      std::printf("codes of 20, 7 and 32 chips within chip_capacity 32: equal\n");
    }
    // DwellChips and an entry with the same chips give the same dwell; an entry after
    // DwellChips takes its own chips and chip duration.
    {
      Prepared by_chips(setup), by_entry(setup);
      by_chips.run();
      by_entry.run();
      Entries chips;
      chips.code(other13);
      accepted(by_chips.session().rearm(chips.update()), "DwellChips");
      Entries entry;
      entry.waveform(coded(other13), 32);
      accepted(by_entry.session().rearm(entry.update()), "the same chips as an entry");
      const Dwell a = by_chips.run(), b = by_entry.run();
      equal(a, b, "DwellChips against the entry");
      equal(a, reference(configured(coded(other13), 1)), "DwellChips against the reference");
      Entries after;
      after.waveform(coded(other13, 1.3e-7), 32);
      accepted(by_chips.session().rearm(after.update()), "an entry after DwellChips");
      equal(by_chips.run(),
            reference(configured(coded(other13, 1.3e-7), 2)),
            "an entry after DwellChips");
      std::printf("DwellChips equal the entry with the same chips\n");
    }
    // Without chip_capacity the configured count is the reservation.
    {
      Prepared prepared(with(scene(), {waveform_override(start)}));
      prepared.run();
      Entries shorter;
      shorter.waveform(coded(seven));
      accepted(prepared.session().rearm(shorter.update()), "7 chips without chip_capacity");
      equal(prepared.run(), reference(configured(coded(seven), 1)), "7 chips");
      Entries back;
      back.waveform(start);
      accepted(prepared.session().rearm(back.update()), "13 chips again");
      equal(prepared.run(), reference(configured(start, 2)), "13 chips again");
      std::printf("without chip_capacity: 7 chips, then 13 again\n");
    }
  }

  void refusals() {
    Base base;
    const sim::Waveform start = base.waveform();
    const Overrides setup = with(scene(), {waveform_override(start, 32)});
    Prepared prepared(setup);
    prepared.run();
    const auto attempt = [&](const std::function<void(Entries&)>& fill,
                             StatusCode code,
                             const std::string& text,
                             const std::string& label) {
      Entries entries;
      fill(entries);
      refused(prepared.session().rearm(entries.update()), code, text, label);
    };
    sim::Waveform lfm = family_waveform(F::lfm);
    lfm.duration_s = 1.0e-6;
    lfm.bandwidth_hz = 5.0e6;
    attempt([&](Entries& e) { e.waveform(lfm); },
            StatusCode::not_supported,
            "waveform: a waveform family change needs a rebuild",
            "a family switch");
    attempt([&](Entries& e) { e.waveform(start, 64); },
            StatusCode::not_supported,
            "waveform: a waveform chip_capacity change needs a rebuild",
            "another chip_capacity");
    sim::Waveform long_code = start;
    const std::vector<std::array<double, 2>> thirty_three = unit_chips(33, 0.1);
    long_code.chips = thirty_three;
    attempt([&](Entries& e) { e.waveform(long_code); },
            StatusCode::work_limit,
            "waveform: waveform chip count exceeds its chip_capacity",
            "33 chips over chip_capacity 32");
    // An entry whose own chip_capacity is below its code is a parameter the model could not
    // be constructed from: invalid_argument, before the capacity comparison.
    attempt([&](Entries& e) { e.waveform(long_code, 32); },
            StatusCode::invalid_argument,
            "waveform chip_capacity must hold the code's chips",
            "an entry with chip_capacity 32 below its 33 chips");
    attempt([&](Entries& e) { e.waveform(start, 8); },
            StatusCode::invalid_argument,
            "waveform chip_capacity must hold the code's chips",
            "an entry with chip_capacity 8 below its 13 chips");
    attempt(
        [&](Entries& e) {
          ParamTree tree = waveform_params(start, 32);
          ParamTree chips = ParamTree::list();
          for (std::size_t j = 0; j < 13; ++j)
            chips.push(ParamTree::list({j == 4 ? 1.5 : 1.0, 0.0}));
          tree.set("chips", std::move(chips));
          e.add("waveform", std::move(tree));
        },
        StatusCode::invalid_argument,
        "phase-code chips must have unit magnitude",
        "a chip off unit magnitude");
    const std::vector<std::array<double, 2>> other13 = unit_chips(13, 0.4);
    attempt(
        [&](Entries& e) {
          sim::Waveform w = start;
          w.chip_duration_s = 1.2e-7;
          e.waveform(w, 32);
          e.code(other13);
        },
        StatusCode::invalid_argument,
        "waveform: re-arm chips and params name the same waveform",
        "chips and an entry for one waveform");
    accepted(prepared.session().rearm({}), "re-arm after the refusals");
    equal(prepared.run(), reference(configured(start, 1)), "the dwell after the refusals");
    // A stepped-FM step count.
    sim::Waveform stepped = family_waveform(F::stepped_fm);
    stepped.sample_rate_hz = 40.0e6;
    stepped.num_steps = 8;
    stepped.step_duration_s = 2.0e-7;
    stepped.frequency_step_hz = 1.0e6;
    Prepared stepped_pipeline(with(scene(), {waveform_override(stepped)}));
    stepped_pipeline.run();
    sim::Waveform fewer = stepped;
    fewer.num_steps = 6;
    Entries entries;
    entries.waveform(fewer);
    refused(stepped_pipeline.session().rearm(entries.update()),
            StatusCode::not_supported,
            "waveform: a stepped-FM step count change needs a rebuild",
            "a stepped-FM step count");
    accepted(stepped_pipeline.session().rearm({}), "re-arm after the step count");
    equal(stepped_pipeline.run(),
          reference(configured(stepped, 1)),
          "the stepped-FM dwell after the refusal");
  }

  constexpr Epoch kTooLate{std::numeric_limits<std::int64_t>::max()};

  void restores() {
    Base base;
    const sim::Waveform start = base.waveform();
    // Block epochs one nanosecond after the timeline's make a start at kTooLate overflow.
    const auto shifted = [](Overrides edits, std::int64_t k) {
      edits.emplace_back("execution.blocks.0.epoch_gps_ns",
                         std::to_string(kEpoch + k * kDwellNs + 1));
      return edits;
    };
    const auto coded = [&](const std::vector<std::array<double, 2>>& chips, double chip) {
      sim::Waveform w = start;
      w.chips = chips;
      w.chip_duration_s = chip;
      return w;
    };
    const std::vector<std::array<double, 2>> twenty = unit_chips(20, 0.3),
                                             seven = unit_chips(7, 0.9),
                                             other7 = unit_chips(7, 0.2);
    Prepared prepared(shifted(with(scene(), {waveform_override(start, 32)}), 0));
    prepared.run();
    const auto late = [&](const std::string& label) {
      for (int attempt = 0; attempt < 2; ++attempt) {
        Entries entries;
        entries.waveform(coded(twenty, 1.4e-7), 32);
        refused(prepared.session().rearm(entries.update(kTooLate)),
                StatusCode::invalid_argument,
                "re-arm block epochs exceed the Epoch range",
                label + (attempt ? ", again" : ""));
      }
    };
    late("a waveform entry refused late");
    accepted(prepared.session().rearm({}), "a re-arm without entries");
    same(prepared.run(),
         reference(shifted(configured(start, 1), 1)),
         "after late refusals: the configured waveform");
    Entries shorter;
    shorter.waveform(coded(seven, 1e-7), 32);
    accepted(prepared.session().rearm(shorter.update()), "7 chips");
    same(prepared.run(), reference(shifted(configured(coded(seven, 1e-7), 2), 2)), "7 chips");
    late("a waveform entry refused late after 7 chips");
    // Chips replaced by DwellChips are kept by the restore as well.
    Entries chips;
    chips.code(other7);
    accepted(prepared.session().rearm(chips.update()), "DwellChips of 7 chips");
    same(prepared.run(),
         reference(shifted(configured(coded(other7, 1e-7), 3), 3)),
         "DwellChips of 7 chips");
    late("a waveform entry refused late after DwellChips");
    accepted(prepared.session().rearm({}), "a re-arm without entries after DwellChips");
    same(prepared.run(),
         reference(shifted(configured(coded(other7, 1e-7), 4), 4)),
         "after a late refusal: the chips DwellChips gave");
    std::printf("late refusals restore the waveform exactly\n");
  }

  // A waveform entry with timeline, antenna and gain entries in one re-arm and one restage.
  void combined() {
    Base base;
    const std::string pattern =
        "family: gaussian, az_beamwidth_rad: 0.6, el_beamwidth_rad: 0.8, power_gain: 1000.0";
    const auto antennas = [&](const std::string& mounting) {
      const std::string antenna = "{type: curf.simulation.antenna.analytic, params: {" + pattern +
                                  (mounting.empty() ? "" : ", pattern_to_body: " + mounting) + "}}";
      return Overrides{{"models.tx_antenna", antenna},
                       {"models.rx_antenna", antenna},
                       {"models.timeline.params.nominal_rx_jones", "[[1.0, 0.0], [0.0, 0.0]]"}};
    };
    const auto gain = [](double value) {
      return Overrides{
          {"models.receiver_gain",
           "{type: curf.simulation.receiver.gain, params: {gain: " + real(value) + "}}"},
          {"stages.receive.models.effects", "[receiver_noise, receiver_gain]"}};
    };
    const double a = 0.05;
    const std::array<double, 4> turn{std::cos(a), 0.0, 0.0, std::sin(a)};
    const std::string turned = "[" + real(turn[0]) + ", 0.0, 0.0, " + real(turn[3]) + "]";
    const std::vector<std::array<double, 2>> twenty = unit_chips(20, 0.3);
    sim::Waveform after = base.waveform();
    after.chips = twenty;
    after.chip_duration_s = 1.2e-7;
    const Overrides setup = with(with(with(scene(), antennas("")), gain(2.0)),
                                 {waveform_override(base.waveform(), 32)});
    // The timeline with carrier 9.6 GHz and 12.5 kHz.
    const auto timeline_tree = [] {
      ParamTree timing = ParamTree::object();
      timing.set("mode", "fixed_prf");
      timing.set("prf_hz", 12500.0);
      timing.set("pulse_count", std::int64_t{64});
      timing.set("start_time_s", 0.0);
      timing.set("first_transmission_id", std::int64_t{1});
      ParamTree tree = ParamTree::object();
      tree.set("domain", "fast_time");
      tree.set("collection_id", std::int64_t{1});
      tree.set("first_window", std::int64_t{0});
      tree.set("epoch_gps_ns", kEpoch);
      tree.set("carrier_hz", 9.6e9);
      tree.set("peak_power_w", 100.0);
      tree.set("sample_count", std::int64_t{256});
      tree.set("axis0", 2.0e-6);
      tree.set("axis_step", 5.0e-8);
      tree.set("receiver_id", std::int64_t{7});
      tree.set("transmitter_id", std::int64_t{7});
      tree.set("tx_phase_ref_id", std::int64_t{1});
      tree.set("rx_phase_ref_id", std::int64_t{1});
      tree.set("nominal_rx_jones",
               ParamTree::list({ParamTree::list({1.0, 0.0}), ParamTree::list({0.0, 0.0})}));
      tree.set("timing", std::move(timing));
      return tree;
    };
    const auto fill = [&](Entries& entries) {
      entries.waveform(after, 32);
      entries.add("timeline", timeline_tree());
      for (const char* model : {"tx_antenna", "rx_antenna"}) {
        ParamTree tree = ParamTree::object();
        tree.set("family", "gaussian");
        tree.set("az_beamwidth_rad", 0.6);
        tree.set("el_beamwidth_rad", 0.8);
        tree.set("power_gain", 1000.0);
        tree.set("pattern_to_body", ParamTree::list({turn[0], 0.0, 0.0, turn[3]}));
        entries.add(model, std::move(tree));
      }
      ParamTree g = ParamTree::object();
      g.set("gain", 3.0);
      entries.add("receiver_gain", std::move(g));
    };
    const auto expected = [&](std::int64_t k, std::int64_t epoch) {
      Overrides edits = with(with(with(scene(), antennas(turned)), gain(3.0)),
                             identity_overrides(1 + k, 64 * k, epoch));
      edits.push_back(waveform_override(after));
      edits.emplace_back("models.timeline.params.carrier_hz", "9600000000.0");
      edits.emplace_back("models.timeline.params.timing.prf_hz", "12500.0");
      return reference(edits);
    };
    {
      Prepared prepared(setup);
      prepared.run();
      Entries entries;
      fill(entries);
      accepted(prepared.session().rearm(entries.update()), "the combined re-arm");
      equal(prepared.run(), expected(1, kEpoch + kDwellNs), "the combined re-arm");
    }
    {
      Prepared prepared(setup);
      Entries entries;
      fill(entries);
      accepted(prepared.session().restage(entries.update()), "the combined restage");
      equal(prepared.run(), expected(0, kEpoch), "the combined restage");
    }
    std::printf("a waveform entry with timeline, antenna and gain entries: equal\n");
  }

  // reference_pd.yaml as a look-back pipeline (two history pulses: three fill transmissions,
  // a look-back just under three PRIs, two authored blocks of 32 windows, whose history rows
  // the planner takes from the timeline), without the memory plan, for the dwell k of 64-pulse
  // dwells (offset 67 k).
  std::string lookback_text() { return reference_without_plan(); }
  Overrides lookback(std::int64_t k, const Overrides& more, std::int64_t max_carriers = 4480) {
    const std::int64_t epoch = kEpoch + k * kDwellNs;
    const double lookback_s = (2.0 + 1.0 - 1.0e-6) / 10000.0;
    char lookback_text_value[40];
    std::snprintf(lookback_text_value, sizeof(lookback_text_value), "%.17g", lookback_s);
    std::string blocks = "[";
    for (std::int64_t first = 0, index = 0; first < 64; first += 32, ++index)
      blocks += std::string(index ? ", " : "") + "{block_index: " + std::to_string(index) +
                ", window_begin: " + std::to_string(first) + ", window_count: 32" +
                ", epoch_gps_ns: " + std::to_string(epoch) +
                ", scenario_id: 1, receiver_id: 7, presence: 0, scene_version: 1, "
                "provenance_hash: 4660}";
    blocks += "]";
    Overrides edits = identity_overrides(1 + k, 67 * k, epoch, 0);
    edits.emplace_back("models.timeline.params.timing",
                       std::string("{mode: fixed_prf, pulse_count: 64, start_time_s: 0.0, prf_hz: "
                                   "10000.0, fill_count: 3, lookback_s: ") +
                           lookback_text_value + ", first_transmission_id: 1}");
    edits.emplace_back("execution.blocks", blocks);
    edits.emplace_back("execution.work_limits.max_carriers", std::to_string(max_carriers));
    return with(edits, more);
  }

  // Look-back pipelines and the synthesize stage's form checks at a collection start:
  // - a non-causal pulse (Gaussian, support from -0.8 us): re-arms without entries are
  //   accepted (the causal check runs only for a support origin that changes), an entry with
  //   another sigma is refused;
  // - with targets and a rectangular pulse from 0: an entry moving the origin to -0.1 us is
  //   refused ("PD history requires a causal waveform") with nothing changed, one moving it to
  //   +0.1 us is accepted and equals the pipeline configured with it;
  // - with a carrier capacity of 1100 (the large-batch path) and a rectangular pulse whose
  //   support starts after the look-back span (no recurrence pass, so no scratch is planned),
  //   an entry moving the origin to 0 (a pass count above 0) is refused ("synthesis's
  //   look-back scratch ...") with nothing changed, and a re-arm without entries is accepted;
  // - with the same carrier capacity and a rectangular pulse from 0 (a pass count above 0), an
  //   entry moving the origin after the look-back span (a pass count of 0) is accepted and
  //   equals the pipeline configured with it.
  void history() {
    sim::Waveform gaussian = family_waveform(F::gaussian);
    gaussian.sigma_s = 2.0e-7;
    gaussian.support_sigma = 4.0;
    sim::Waveform rectangular = family_waveform(F::rectangular);
    rectangular.duration_s = 5.0e-7;
    {
      Prepared prepared(lookback(0, with(scene(), {waveform_override(rectangular)})),
                        lookback_text());
      prepared.run();
      sim::Waveform early = rectangular, late = rectangular;
      early.support_origin_s = -1.0e-7;
      late.support_origin_s = 1.0e-7;
      Entries before;
      before.waveform(early);
      refused(prepared.session().rearm(before.update()),
              StatusCode::not_supported,
              "PD history requires a causal waveform",
              "a support origin moved before 0 with look-back");
      Entries after;
      after.waveform(late);
      accepted(prepared.session().rearm(after.update()), "a support origin moved after 0");
      equal(prepared.run(),
            run_reference_text(lookback_text(),
                               lookback(1, with(scene(), {waveform_override(late)})),
                               64,
                               1,
                               256)
                .front(),
            "a support origin moved after 0 with look-back");
      std::printf("a support origin moved before 0 is refused, after 0 accepted\n");
    }
    {
      // Point synthesis refuses a non-causal pulse with look-back in every block it runs, so
      // this pipeline's blocks are not run: its collection starts are. A re-arm without
      // entries keeps the form and is accepted, twice; an entry that moves the support origin
      // (another sigma) is refused.
      Prepared prepared(lookback(0, with(scene(), {waveform_override(gaussian)})), lookback_text());
      accepted(prepared.session().rearm({}), "a re-arm without entries, non-causal pulse");
      accepted(prepared.session().rearm({}), "a second re-arm without entries, non-causal pulse");
      sim::Waveform wider = gaussian;
      wider.sigma_s = 3.0e-7;
      Entries entries;
      entries.waveform(wider);
      refused(prepared.session().rearm(entries.update()),
              StatusCode::not_supported,
              "PD history requires a causal waveform",
              "a non-causal support origin moved further");
      accepted(prepared.session().rearm({}), "a re-arm without entries after the refusal");
      std::printf("a look-back pipeline with a non-causal pulse re-arms without entries\n");
    }
    {
      // The look-back span of a window is about 0.3 ms plus its 12.75 us of samples: a pulse
      // from 1 ms has no pass, so no recurrence scratch is planned.
      sim::Waveform delayed = rectangular;
      delayed.support_origin_s = 1.0e-3;
      const Overrides large{{"models.scene.params.target_capacity", "1100"}};
      Prepared prepared(
          lookback(0, with(with(scene(), large), {waveform_override(delayed)}), 2000000),
          lookback_text());
      prepared.run();
      Entries entries;
      entries.waveform(rectangular);
      refused(prepared.session().rearm(entries.update()),
              StatusCode::not_supported,
              "look-back scratch is planned for the waveform support it was composed with",
              "a pass count above 0 without the scratch");
      accepted(prepared.session().rearm({}), "a re-arm without entries after the refusal");
      prepared.run();
    }
    {
      // The pass count drops from above 0 to 0: the scratch planned for the pulse from 0 is
      // not needed by the pulse from 1 ms.
      sim::Waveform delayed = rectangular;
      delayed.support_origin_s = 1.0e-3;
      const Overrides large{{"models.scene.params.target_capacity", "1100"}};
      Prepared prepared(
          lookback(0, with(with(scene(), large), {waveform_override(rectangular)}), 2000000),
          lookback_text());
      prepared.run();
      Entries entries;
      entries.waveform(delayed);
      accepted(prepared.session().rearm(entries.update()), "a pass count dropped to 0");
      equal(prepared.run(),
            run_reference_text(
                lookback_text(),
                lookback(1, with(with(scene(), large), {waveform_override(delayed)}), 2000000),
                64,
                1,
                256)
                .front(),
            "a pass count dropped to 0 with look-back");
      std::printf("a pass count dropped to 0 is accepted and equals its configured pipeline\n");
    }
  }

  const std::map<std::string, std::function<void()>> kChecks{{"families", families},
                                                             {"codes", codes},
                                                             {"refusals", refusals},
                                                             {"restores", restores},
                                                             {"combined", combined},
                                                             {"history", history}};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || !kChecks.contains(argv[1])) {
    std::fprintf(stderr, "usage: %s CHECK\n", argv[0]);
    return 2;
  }
  try {
    kChecks.at(argv[1])();
    std::printf("session.waveform.%s: PASS\n", argv[1]);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "session.waveform.%s: FAIL: %s\n", argv[1], error.what());
    return 1;
  }
}
