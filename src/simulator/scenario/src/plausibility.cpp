// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Scenario plausibility: inputs that are valid but almost certainly not meant.
 *
 * parse_scenario() checks each key on its own; these checks look at the scenario as a whole
 * and only where the answer is decided by the scenario's own values. They warn and let the
 * scenario run, so configs that ran keep running, with one exception: a point target that sits
 * on the radar for the whole collection (a zero-length leg), which the run would refuse anyway.
 * Each check logs at most one warning, naming the first offending target and how many others
 * share the problem. Targets or platforms that move by a `kinematics` model are skipped: their
 * positions are the models' to compute. The embedded Simulator runs the same checks at setup()
 * on the scenario it builds, with PlausibilityOptions saying which parts of that scenario are
 * the collection's own and how to name its keys.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <curf/core/constants.hpp>
#include <curf/core/diagnostics.hpp>
#include <optional>
#include <string>
#include <utility>

#include "spec.hpp"

namespace curf::scenario_detail {
  namespace {
    // Below this a carrier is a unit slip (10 for 10 GHz): HF radars start at 3 MHz, and the
    // simulator is tested from 1 MHz up.
    constexpr double kLowestCarrierHz = 1.0e6;

    std::string format(const char* pattern, auto... values) {
      char text[768];
      std::snprintf(text, sizeof(text), pattern, values...);
      return text;
    }

    // Logs `text` as a warning at the scenario path `path`, as `options` names it.
    void warn(const PlausibilityOptions& options,
              const std::string& path,
              const std::string& text) {
      log(LogLevel::warning, options.locate(path) + ": " + text);
    }

    // The name of the scenario key at `path` in a warning's text.
    std::string name(const PlausibilityOptions& options, const std::string& path) {
      return options.name(path);
    }

    std::string target_path(std::size_t index) {
      return "$.scene.targets[" + std::to_string(index) + "]";
    }

    // "" or " (and 2 more targets)" for a warning that names the first of `count` targets.
    std::string others(std::size_t count) {
      if (count <= 1) return {};
      return format(" (and %zu more target%s)", count - 1, count == 2 ? "" : "s");
    }

    double length(const Vector3& v) { return std::hypot(v[0], v[1], v[2]); }

    Vector3 at(const Vector3& position_m, const Vector3& velocity_m_s, double time_s) {
      return {position_m[0] + velocity_m_s[0] * time_s,
              position_m[1] + velocity_m_s[1] * time_s,
              position_m[2] + velocity_m_s[2] * time_s};
    }

    double distance(const Vector3& a, const Vector3& b) {
      return length({a[0] - b[0], a[1] - b[1], a[2] - b[2]});
    }

    double number(const Node& node) {
      return node.kind() == Node::Kind::integer ? static_cast<double>(node.integer()) : node.real();
    }

    std::optional<double> number_at(const Node& map, const char* key) {
      const Node* value = map.is_map() ? map.find(key) : nullptr;
      if (!value || (value->kind() != Node::Kind::integer && value->kind() != Node::Kind::real))
        return std::nullopt;
      return number(*value);
    }

    // The radar's phase centers move linearly: no platform rides a kinematics model.
    bool linear_radar(const Scenario& scenario) {
      return scenario.platform.kinematics.empty() &&
             (!scenario.receiver_platform || scenario.receiver_platform->kinematics.empty());
    }

    const Platform& receiver(const Scenario& scenario) {
      return scenario.receiver_platform ? *scenario.receiver_platform : scenario.platform;
    }

    // Two-way delay (s) of a scene-frame target at `time_s`, from the transmitting platform
    // and back to the receiving one, both at their origins.
    double delay_s(const Scenario& scenario, const Target& target, double time_s) {
      const Vector3 point = at(target.position_m, target.velocity_m_s, time_s);
      const Platform& tx = scenario.platform;
      const Platform& rx = receiver(scenario);
      return (distance(point, at(tx.position_m, tx.velocity_m_s, time_s)) +
              distance(point, at(rx.position_m, rx.velocity_m_s, time_s))) /
             kSpeedOfLight;
    }

    // The first and last transmission times of the collection, from the epoch.
    std::array<double, 2> collection_times(const Scenario& scenario,
                                           const PlausibilityOptions& options) {
      if (options.transmit_times_s) return *options.transmit_times_s;
      const Radar& radar = scenario.radar;
      double origin_s = 0;
      if (scenario.mode == Mode::fmcw) {
        origin_s = number_at(radar.ramp.schedule, "origin_s").value_or(0);
        // A triangle's pairs start every 2 / prf_hz; the last ramp is the down ramp of the
        // last pair, one ramp after that pair's start.
        if (radar.ramp.sweep == "triangle" && radar.pulses >= 2)
          return {origin_s,
                  origin_s + static_cast<double>(radar.pulses - 2) / radar.prf_hz +
                      radar.ramp.duration_s};
      }
      return {origin_s, origin_s + static_cast<double>(radar.pulses - 1) / radar.prf_hz};
    }

    // ---- 1. Carrier ----------------------------------------------------------------------------

    void check_carrier(const Scenario& scenario, const PlausibilityOptions& options) {
      const double carrier_hz = scenario.radar.carrier_hz;
      if (carrier_hz >= kLowestCarrierHz) return;
      warn(options,
           "$.radar.carrier_hz",
           format("%g Hz is below 1 MHz (a wavelength of %.3g m); carrier_hz is in Hz, so "
                  "10 GHz is 10e9 or 1.0e10",
                  carrier_hz,
                  kSpeedOfLight / carrier_hz));
    }

    // ---- 2. Zero-length legs -------------------------------------------------------------------

    // Whether `target` sits on `platform`'s origin for the whole collection: both move
    // linearly with the same velocity from the same position, or the target rides the
    // platform's own kinematics model at its body origin without moving on it.
    bool on_platform(const Target& target, const Platform& platform) {
      if (target.kinematics.empty() && platform.kinematics.empty())
        return target.position_m == platform.position_m &&
               target.velocity_m_s == platform.velocity_m_s;
      constexpr Vector3 zero{0, 0, 0};
      return !target.kinematics.empty() && target.kinematics == platform.kinematics &&
             target.position_m == zero && target.velocity_m_s == zero;
    }

    // Refuses, at the target, a target on the transmitting or receiving phase center for the
    // whole collection: every pulse then has a zero-length leg, which the run refuses
    // ("point physical legs must be positive finite"). An array offsets the phase centers from
    // the platform origin, so a scenario with `radar.array` is left to the run.
    void check_zero_legs(const Scenario& scenario, const PlausibilityOptions& options) {
      if (scenario.radar.array || !options.targets || !options.platforms) return;
      const std::vector<Target>& targets = scenario.scene.targets;
      for (std::size_t i = 0; i < targets.size(); ++i) {
        const bool tx = on_platform(targets[i], scenario.platform);
        const bool rx =
            scenario.receiver_platform && on_platform(targets[i], *scenario.receiver_platform);
        if (!tx && !rx) continue;
        const std::string where = tx && scenario.receiver_platform ? "at the transmitting platform"
                                  : tx                             ? "at the radar"
                                                                   : "at the receiving platform";
        reject(target_path(i),
               "the target is " + where +
                   " for the whole collection (a zero-length leg, which synthesis cannot "
                   "scatter); move it away from the platform's position");
      }
    }

    // ---- 3. FMCW beat above Nyquist ------------------------------------------------------------

    // A dechirped echo beats at |slope| x delay; above the complex ADC's Nyquist, sample_rate_hz
    // / 2, it aliases onto a wrong range. Checked at the first and last ramp.
    void check_fmcw_beat(const Scenario& scenario, const PlausibilityOptions& options) {
      if (scenario.mode != Mode::fmcw || !linear_radar(scenario) || !options.targets ||
          !options.platforms)
        return;
      const Radar& radar = scenario.radar;
      const double nyquist_hz = radar.sample_rate_hz / 2;
      const double slope = std::abs(radar.ramp.slope_hz_per_s);
      const std::array<double, 2> times = collection_times(scenario, options);
      std::size_t count = 0, first = 0;
      double first_beat = 0, first_range = 0;
      for (std::size_t i = 0; i < scenario.scene.targets.size(); ++i) {
        const Target& target = scenario.scene.targets[i];
        if (!target.kinematics.empty()) continue;
        double beat = 0, range = 0;
        for (const double time_s : times) {
          const double delay = delay_s(scenario, target, time_s);
          if (slope * delay > beat) {
            beat = slope * delay;
            range = kSpeedOfLight * delay / 2;
          }
        }
        if (!(beat > nyquist_hz)) continue;
        if (count++ == 0) {
          first = i;
          first_beat = beat;
          first_range = range;
        }
      }
      if (!count) return;
      warn(options,
           target_path(first),
           format("at %.6g m its dechirped beat, |%s| x delay = %.6g Hz, is above the ADC's "
                  "Nyquist frequency %s / 2 = %.6g Hz%s, so it aliases to a wrong range; raise "
                  "sample_rate_hz, lower the slope or bring the target within %.6g m",
                  first_range,
                  name(options, "$.radar.ramp.slope_hz_per_s").c_str(),
                  first_beat,
                  name(options, "$.radar.sample_rate_hz").c_str(),
                  nyquist_hz,
                  others(count).c_str(),
                  kSpeedOfLight * nyquist_hz / slope / 2));
    }

    // ---- 4. SAR without an aperture ------------------------------------------------------------

    void check_sar_aperture(const Scenario& scenario, const PlausibilityOptions& options) {
      if (scenario.mode != Mode::sar || !scenario.platform.kinematics.empty() || !options.platforms)
        return;
      if (scenario.platform.velocity_m_s != Vector3{0, 0, 0}) return;
      warn(options,
           scenario.platform.path + ".velocity_m_s",
           "the SAR platform does not move, so the collection has no synthetic aperture and "
           "the image no cross-range resolution; give the platform a velocity");
    }

    // ---- 5. PD receive window and range ambiguity ----------------------------------------------

    // The pulse support [begin, end) in s from the transmission time, for the families whose
    // support the scenario can read; none for others (sampled, or keys left to the model).
    std::optional<std::pair<double, double>> pulse_support(const Node& waveform) {
      const Node* family_node = waveform.is_map() ? waveform.find("family") : nullptr;
      if (!family_node || family_node->kind() != Node::Kind::string) return std::nullopt;
      const std::string& family = family_node->string();
      if (family == "lfm") {
        const std::optional<double> duration = number_at(waveform, "duration");
        if (duration) return std::pair{0.0, *duration};
      } else if (family == "gaussian") {
        const std::optional<double> sigma = number_at(waveform, "sigma");
        const std::optional<double> k = number_at(waveform, "support_sigma");
        if (sigma && k) return std::pair{-*sigma * *k, *sigma * *k};
      } else if (family == "stepped_fm") {
        const std::optional<double> steps = number_at(waveform, "num_steps");
        const std::optional<double> step = number_at(waveform, "step_duration_s");
        const std::optional<double> rate = number_at(waveform, "sample_rate_hz");
        // Each step is rounded to whole samples: allow one sample per step either way.
        if (steps && step && rate) return std::pair{0.0, *steps * (*step + 1 / *rate)};
      } else {
        const std::optional<double> origin = number_at(waveform, "support_origin");
        std::optional<double> duration;
        if (family == "rectangular") {
          duration = number_at(waveform, "duration");
        } else if (const std::optional<double> chip = number_at(waveform, "chip_duration")) {
          std::optional<double> chips;
          if (family == "barker13")
            chips = 13;
          else if (family == "barker" || family == "polyphase")
            chips = number_at(waveform, "chip_count");
          else if (family == "phase_code") {
            const Node* list = waveform.find("chips");
            if (list && list->kind() == Node::Kind::list)
              chips = static_cast<double>(list->items().size());
          }
          if (chips) duration = *chips * *chip;
        }
        if (origin && duration) return std::pair{*origin, *origin + *duration};
      }
      return std::nullopt;
    }

    struct Finding {
      std::size_t count = 0, index = 0;
      double range_m = 0;
      const char* when = "";
    };

    void note(Finding& finding, std::size_t index, double range_m, const char* when) {
      if (finding.count++ == 0) {
        finding.index = index;
        finding.range_m = range_m;
        finding.when = when;
      }
    }

    // `radar.receiver.gate_s` as [begin, end) s from each pulse's receive reference, when the
    // scenario has a gate with two numbers.
    std::optional<std::pair<double, double>> receive_gate(const Radar& radar) {
      for (const ReceiverEffect& effect : radar.receiver) {
        if (effect.name != "receiver_gate") continue;
        const Node* gate = effect.params.find("receive_gate_s");
        if (!gate || gate->kind() != Node::Kind::list || gate->items().size() != 2) break;
        const Node& begin = gate->items()[0];
        const Node& end = gate->items()[1];
        for (const Node* value : {&begin, &end})
          if (value->kind() != Node::Kind::integer && value->kind() != Node::Kind::real)
            return std::nullopt;
        return std::pair{number(begin), number(end)};
      }
      return std::nullopt;
    }

    // PD receive windows against the PRI. With history_pulses 0 each window hears only its own
    // pulse, at the echo's true delay, and nothing bounds it by the PRI: a window that runs past
    // the next pulse keeps listening through that transmission and hears targets beyond the
    // unambiguous range c / (2 PRF) unfolded, which no real radar can record. Warns of such a
    // window (after radar.receiver.gate_s), of targets whose echo misses the window (they vanish
    // from the data) and, with history_pulses 0, of targets beyond the unambiguous range that the
    // window hears. Targets are checked at the first and last pulse, from the platform origins.
    void check_pd_ranges(const Scenario& scenario, const PlausibilityOptions& options) {
      if (scenario.mode != Mode::pd || scenario.domain != Domain::td) return;
      const Radar& radar = scenario.radar;
      const std::optional<std::pair<double, double>> support = pulse_support(radar.waveform);
      const std::optional<std::pair<double, double>> gate = receive_gate(radar);
      // The shortest interval to the next pulse: the PRI, or the Simulator's shortest
      // staggered or explicit interval.
      const double pri_s = options.shortest_pri_s.value_or(1 / radar.prf_hz);
      const std::string pri_name =
          options.shortest_pri_s ? options.pri_name : "1 / " + name(options, "$.radar.prf_hz");
      const std::string unambiguous_name = options.shortest_pri_s
                                               ? "c x " + options.pri_name + " / 2"
                                               : "c / (2 " + name(options, "$.radar.prf_hz") + ")";
      const std::string history = name(options, "$.radar.history_pulses");
      const std::string gate_name = name(options, "$.radar.receiver.gate_s");
      double window_begin_s = radar.sample_delay_s;
      double window_end_s =
          radar.sample_delay_s + static_cast<double>(radar.samples) / radar.sample_rate_hz;
      if (gate) {
        window_begin_s = std::max(window_begin_s, gate->first);
        window_end_s = std::min(window_end_s, gate->second);
      }
      std::string window_keys =
          name(options, "$.radar.sample_delay_s") + " to sample_delay_s + samples / sample_rate_hz";
      if (gate) window_keys += ", within " + gate_name;
      const double unambiguous_m = kSpeedOfLight * pri_s / 2;
      // What folds a far target in: history pulses, where the collection allows them.
      const std::string fold_hint =
          options.history ? " or set " + history + " with a window within the PRI (they then fold)"
                          : "";

      // A part in 1e6 of slack, so a gate written as the PRI rounded to a few digits passes.
      if (radar.history_pulses == 0 && window_end_s > pri_s * (1 + 1e-6))
        warn(options,
             "$.radar.samples",
             format("the receive window runs to %.6g m (%s), past the next pulse at %s = %.6g s "
                    "(the unambiguous range, %.6g m); with %s 0 it keeps listening through "
                    "that transmission and hears only its own pulse, so a target beyond %.6g m "
                    "appears unfolded at its true range, which no real radar can record; gate "
                    "the window to the PRI with %s: [0, %.6g] (such targets then vanish)%s",
                    kSpeedOfLight * window_end_s / 2,
                    window_keys.c_str(),
                    pri_name.c_str(),
                    pri_s,
                    unambiguous_m,
                    history.c_str(),
                    unambiguous_m,
                    gate_name.c_str(),
                    pri_s,
                    fold_hint.c_str()));

      // Target positions need the platforms' own linear motion.
      if (!options.targets || !options.platforms || !linear_radar(scenario)) return;

      const std::array<double, 2> times = collection_times(scenario, options);
      const char* const names[2] = {"at the first pulse", "at the last pulse"};
      Finding missed, folded;
      for (std::size_t i = 0; i < scenario.scene.targets.size(); ++i) {
        const Target& target = scenario.scene.targets[i];
        if (!target.kinematics.empty()) continue;
        bool target_missed = false, target_folded = false;
        for (std::size_t t = 0; t < times.size(); ++t) {
          const double delay = delay_s(scenario, target, times[t]);
          const double range_m = kSpeedOfLight * delay / 2;
          // Echoes of this pulse and, with history, of the history_pulses before it reach the
          // window, each history_pulses PRIs earlier in it.
          bool heard = !support;  // An unknown support is not judged.
          for (std::int64_t back = 0; support && !heard && back <= radar.history_pulses; ++back) {
            const double arrival = delay - static_cast<double>(back) * pri_s;
            heard = arrival + support->second > window_begin_s &&
                    arrival + support->first < window_end_s;
          }
          if (!heard && !target_missed) {
            target_missed = true;
            note(missed, i, range_m, names[t]);
          }
          // A missed echo is not also folded: it is not in the data at all.
          if (heard && radar.history_pulses == 0 && delay > pri_s && !target_folded) {
            target_folded = true;
            note(folded, i, range_m, names[t]);
          }
        }
      }
      if (missed.count)
        warn(options,
             target_path(missed.index),
             format("its echo %s, from %.6g m, falls outside the receive window, %.6g to %.6g m "
                    "(%s)%s, so it is missing from the data; move the window with %s or widen "
                    "it with %s",
                    missed.when,
                    missed.range_m,
                    kSpeedOfLight * window_begin_s / 2,
                    kSpeedOfLight * window_end_s / 2,
                    window_keys.c_str(),
                    others(missed.count).c_str(),
                    name(options, "$.radar.sample_delay_s").c_str(),
                    name(options, "$.radar.samples").c_str()));
      const std::string fold_target_hint =
          options.history ? "set " + history + " to fold the earlier pulses' echoes in, or " : "";
      if (folded.count)
        warn(options,
             target_path(folded.index),
             format("%s it is at %.6g m, beyond the unambiguous range %s = %.6g m%s; with %s 0 "
                    "each window hears only its own pulse, so it appears unfolded at its true "
                    "range, which no real radar can record (a real radar sees it folded onto a "
                    "nearer range); %sgate the window to the PRI with %s: [0, %.6g] to drop it",
                    folded.when,
                    folded.range_m,
                    unambiguous_name.c_str(),
                    unambiguous_m,
                    others(folded.count).c_str(),
                    history.c_str(),
                    fold_target_hint.c_str(),
                    gate_name.c_str(),
                    pri_s));
    }
  }  // namespace

  void check_plausibility(const Scenario& scenario, const PlausibilityOptions& options) {
    check_zero_legs(scenario, options);
    check_carrier(scenario, options);
    check_fmcw_beat(scenario, options);
    check_sar_aperture(scenario, options);
    check_pd_ranges(scenario, options);
  }
}  // namespace curf::scenario_detail
