// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Radar models: timeline, waveform, antennas, array, propagation and receiver
 * effects, plus the synthesize stage's params.
 *
 * The timeline carries the collection: PD and SAR generate fixed-PRF pulses
 * and FMCW schedules its ramps, whose law (radar.ramp) is the FMCW waveform
 * model the timeline binds. Contiguous ascending transmission IDs are written
 * as the rule timing.first_transmission_id, other IDs as a list, so the
 * expansion does not grow with the pulse count. Stepped-FD SAR also declares
 * the SRP and its per-pulse Doppler and delay support.
 */
#include <algorithm>
#include <cmath>
#include <curf/core/constants.hpp>
#include <limits>
#include <numbers>
#include <optional>
#include <string>

#include "radio/triangle_grid.hpp"
#include "spec.hpp"

namespace curf::scenario_detail {
  namespace {
    // Refuses `seconds` at `path` unless it is a whole number of authoring samples
    // (radio/triangle_grid.hpp: the rule and message the Simulator shares).
    void require_grid(const std::string& path,
                      const char* what,
                      const char* key,
                      bool as_rate,
                      double seconds,
                      double rate_hz) {
      char message[512];
      if (!radio::detail::triangle_grid(what,
                                        key,
                                        "radar.ramp.author_sample_rate_hz",
                                        as_rate,
                                        seconds,
                                        rate_hz,
                                        message,
                                        sizeof(message)))
        reject(path, message);
    }

    // The triangle's authoring rate as written, or 0 when it is absent or not a number (the
    // FMCW waveform then refuses it).
    double author_rate_hz(const Ramp& ramp) {
      const Node* rate = ramp.law.find("author_sample_rate_hz");
      if (rate == nullptr) return 0;
      if (rate->kind() == Node::Kind::real) return rate->real();
      if (rate->kind() == Node::Kind::integer) return static_cast<double>(rate->integer());
      return 0;
    }

    // Fixed-PRF timing for PD and SAR pulses from the scenario epoch.
    Node pulse_timing(const Radar& radar) {
      Node timing = Node::map();
      timing.set("mode", "fixed_prf");
      timing.set("pulse_count", authored(radar.pulses, "$.radar.pulses"));
      timing.set("start_time_s", 0.0);
      timing.set("prf_hz", authored(radar.prf_hz, "$.radar.prf_hz"));
      return timing;
    }

    // Pulse k is sent at k / PRF; the product uses the rounded PRI, as the
    // timeline's own fixed-PRF timing does.
    double pulse_time_s(const Radar& radar, std::int64_t pulse) {
      const double pri_s = 1 / radar.prf_hz;
      return static_cast<double>(pulse) * pri_s;
    }

    // The SRP Doppler of pulse `pulse` for a monostatic platform on its linear
    // path (srp_doppler_value at its position at the pulse time).
    double srp_doppler(const Scenario& scenario, std::int64_t pulse) {
      const Platform& platform = scenario.platform;
      const double time_s = pulse_time_s(scenario.radar, pulse);
      Vector3 position_m{};
      for (std::size_t i = 0; i < 3; ++i)
        position_m[i] = platform.position_m[i] + platform.velocity_m_s[i] * time_s;
      double doppler = 0;
      if (!srp_doppler_value(position_m,
                             platform.velocity_m_s,
                             scenario.processing.image.center_m,
                             doppler))
        reject("$.processing.image.center_m", "the platform passes through the SRP");
      return doppler;
    }

    // PD with history: the N = history_pulses previous transmissions reach each
    // window. The timeline keeps the rows with t >= t_w - lookback, and synthesis
    // hears an echo of delay d when d + pulse length - axis0 <= lookback. A
    // look-back of (N + 1 - eps) PRIs keeps rows w - N .. w for every window w
    // (row w - N - 1 lies (N + 1) PRIs back, eps = 1e-6 PRI clear of any rounding)
    // and hears delays up to almost (N + 1) PRIs + axis0 - pulse length. The
    // timeline refuses a window whose look-back start precedes its earliest row,
    // so window 0 needs a row at least (N + 1 - eps) PRIs back: N + 1 fills. The
    // earliest fill, (N + 1) PRIs before window 0, is outside every window's
    // look-back and is never heard.
    constexpr double kLookbackMargin = 1.0e-6;

    Node history_timing(const Radar& radar) {
      Node timing = pulse_timing(radar);
      timing.set("fill_count", radar.history_pulses + 1);
      timing.set(
          "lookback_s",
          (static_cast<double>(radar.history_pulses) + 1.0 - kLookbackMargin) / radar.prf_hz);
      return timing;
    }

    // Transmission IDs in time order: the fills take the IDs after the largest
    // receive ID, then the receive pulses keep theirs.
    Node history_ids(const Radar& radar) {
      std::int64_t largest = 0;
      for (const std::int64_t id : radar.transmission_ids) largest = std::max(largest, id);
      Node ids = Node::list();
      for (std::int64_t fill = 1; fill <= radar.history_pulses + 1; ++fill)
        ids.push(largest + fill);
      for (const std::int64_t id : radar.transmission_ids) ids.push(id);
      return ids;
    }

    constexpr const char* kPolarizedAntenna = "curf.simulation.antenna.polarized";

    Node jones_pair(double h_real, double h_imaginary, double v_real, double v_imaginary) {
      return Node::list({Node::list({h_real, h_imaginary}), Node::list({v_real, v_imaginary})});
    }

    // The timeline's nominal receive reference when an antenna is polarized (the scatter stage
    // requires one): radar.nominal_rx_jones when authored, else the receive antenna's own
    // polarization, as the antenna reads it, or H for a scalar receive antenna. A tilted
    // analytic antenna without a polarized one also gets H, its pattern-frame polarization. A
    // null node leaves it to the stage's refusal (a polarization the scenario cannot read, such
    // as a slant angle with a unit).
    Node nominal_receive_jones(const Radar& radar) {
      if (radar.nominal_rx_jones) return *radar.nominal_rx_jones;
      if (radar.tx_antenna.type != kPolarizedAntenna && radar.rx_antenna.type != kPolarizedAntenna)
        return tilted_antenna(radar.tx_antenna) || tilted_antenna(radar.rx_antenna)
                   ? jones_pair(1, 0, 0, 0)
                   : Node();
      if (radar.rx_antenna.type != kPolarizedAntenna) return jones_pair(1, 0, 0, 0);
      const Node* polarization = radar.rx_antenna.params.find("polarization");
      const Node* kind =
          polarization && polarization->is_map() ? polarization->find("kind") : nullptr;
      if (!kind || kind->kind() != Node::Kind::string) return {};
      const std::string& name = kind->string();
      const double half = 1 / std::numbers::sqrt2;
      if (name == "H") return jones_pair(1, 0, 0, 0);
      if (name == "V") return jones_pair(0, 0, 1, 0);
      if (name == "RHC") return jones_pair(half, 0, 0, -half);
      if (name == "LHC") return jones_pair(half, 0, 0, half);
      if (name == "explicit") {
        const Node* jones = polarization->find("jones");
        return jones ? *jones : Node();
      }
      if (name == "slant") {
        const Node* angle = polarization->find("angle_rad");
        if (!angle || (angle->kind() != Node::Kind::real && angle->kind() != Node::Kind::integer))
          return {};
        const double angle_rad = angle->kind() == Node::Kind::real
                                     ? angle->real()
                                     : static_cast<double>(angle->integer());
        return jones_pair(std::cos(angle_rad), 0, std::sin(angle_rad), 0);
      }
      return {};
    }

    Node timeline_params(const Scenario& scenario) {
      const Radar& radar = scenario.radar;
      Node params = Node::map();
      params.set("domain",
                 scenario.mode == Mode::fmcw     ? "dechirped"
                 : scenario.domain == Domain::fd ? "fd_stepped"
                                                 : "fast_time");
      params.set("collection_id", authored(radar.collection_id, "$.radar.collection_id"));
      params.set("first_window", authored(radar.first_window, "$.radar.first_window"));
      params.set("epoch_gps_ns", authored(scenario.epoch_gps_ns, "$.epoch_gps_ns"));
      params.set("carrier_hz", authored(radar.carrier_hz, "$.radar.carrier_hz"));
      params.set("peak_power_w", authored(radar.peak_power_w, "$.radar.peak_power_w"));
      params.set("sample_count", authored(radar.samples, "$.radar.samples"));

      // Fast time samples from the delay after each pulse or ramp start.
      // Stepped FD samples frequencies centered on the carrier.
      if (scenario.domain == Domain::td) {
        params.set("axis0", authored(radar.sample_delay_s, "$.radar.sample_delay_s"));
        params.set("axis_step", authored(1 / radar.sample_rate_hz, "$.radar.sample_rate_hz"));
      } else {
        const double half_span_hz =
            static_cast<double>(radar.samples - 1) / 2 * radar.frequency_step_hz;
        params.set("axis0", radar.carrier_hz - half_span_hz);
        params.set("axis_step", authored(radar.frequency_step_hz, "$.radar.frequency_step_hz"));
      }
      params.set("receiver_id", authored(radar.radar_id, "$.radar.id"));
      params.set("transmitter_id", authored(radar.radar_id, "$.radar.id"));
      // A receiver on its own platform: the schedule binds receiver_platform.
      if (scenario.receiver_platform) params.set("geometry", "bistatic");
      params.set("tx_phase_ref_id", 1);
      params.set("rx_phase_ref_id", 1);
      const Node jones = nominal_receive_jones(radar);
      if (jones.kind() != Node::Kind::null) params.set("nominal_rx_jones", jones);

      if (scenario.mode == Mode::fmcw) {
        Node fmcw = Node::map();
        fmcw.set("first_ramp_id", radar.first_window);
        fmcw.set("ramp_count", authored(radar.pulses, "$.radar.pulses"));
        fmcw.set("origin_s", 0.0);
        // prf_hz is the ramp rate: a sawtooth ramp every 1 / prf_hz, a triangle's up/down
        // pair every 2 / prf_hz, both whole numbers of authoring samples (checked here).
        if (radar.ramp.sweep == "triangle") {
          const double rate_hz = author_rate_hz(radar.ramp);
          // The pair is shorter than two ramps when the ramp interval is shorter than the
          // ramp. On the grid this compares the whole sample counts, not the seconds, which
          // can differ by rounding error when the counts are equal (prf_hz = 1 / duration_s).
          bool short_pair = 1 / radar.prf_hz < radar.ramp.duration_s;
          if (rate_hz > 0) {
            require_grid("$.radar.ramp.duration_s",
                         "a ramp",
                         "duration_s",
                         false,
                         radar.ramp.duration_s,
                         rate_hz);
            require_grid("$.radar.prf_hz",
                         "a ramp interval 1 / prf_hz",
                         "prf_hz",
                         true,
                         1 / radar.prf_hz,
                         rate_hz);
            short_pair = radio::detail::triangle_grid_samples(1 / radar.prf_hz, rate_hz) <
                         radio::detail::triangle_grid_samples(radar.ramp.duration_s, rate_hz);
          }
          if (short_pair)
            reject("$.radar.prf_hz",
                   "gives a triangle pair interval 2 / prf_hz shorter than its two ramps: "
                   "prf_hz is the ramp rate, at most 1 / radar.ramp.duration_s");
          fmcw.set("sweep_interval_s", authored(2 / radar.prf_hz, "$.radar.prf_hz"));
        } else {
          fmcw.set("interval_s", authored(1 / radar.prf_hz, "$.radar.prf_hz"));
        }
        fmcw.set("history_ramps", 0);
        fmcw.merge(radar.ramp.schedule);
        params.set("fmcw", fmcw);
        return params;
      }

      // Contiguous IDs F, F + 1, ... are the generated rule, under which the
      // fills follow the largest receive ID as history_ids lists them.
      const bool history = scenario.mode == Mode::pd && radar.history_pulses > 0;
      Node timing = history ? history_timing(radar) : pulse_timing(radar);
      if (const std::optional<std::int64_t> first = first_of_run(radar.transmission_ids);
          first && *first > 0)
        timing.set("first_transmission_id", *first);
      else
        params.set("transmission_ids",
                   history ? history_ids(radar) : id_list(radar.transmission_ids));
      params.set("timing", timing);

      if (scenario.domain == Domain::fd) {
        const Image& image = scenario.processing.image;
        const Vector3& srp = image.center_m;
        Node doppler = Node::list();
        for (std::int64_t pulse = 0; pulse < radar.pulses; ++pulse)
          doppler.push(srp_doppler(scenario, pulse));
        params.set("srp_scene_m", Node::list({Node::list({srp[0], srp[1], srp[2]})}));
        params.set("sar_afdop", doppler);
        params.set("sar_toa1_s", Node::list({image.delay_support_s[0]}));
        params.set("sar_toa2_s", Node::list({image.delay_support_s[1]}));
      }
      return params;
    }

    // The FMCW ramp law: sweep, signed slope and nominal duration.
    Node ramp_params(const Ramp& ramp) {
      Node params = Node::map();
      params.set("sweep", authored(ramp.sweep, "$.radar.ramp.sweep"));
      params.set("slope_hz_per_s", authored(ramp.slope_hz_per_s, "$.radar.ramp.slope_hz_per_s"));
      params.set("ramp_duration_s", authored(ramp.duration_s, "$.radar.ramp.duration_s"));
      params.merge(ramp.law);
      return params;
    }

  }  // namespace

  // The antenna model's own test: pattern_to_body normalized, then a rotation other than the
  // identity with an x or y component. A malformed quaternion is the model's to refuse.
  bool tilted_antenna(const ModelBlock& antenna) {
    if (antenna.type != "curf.simulation.antenna.analytic") return false;
    const Node* mounting = antenna.params.find("pattern_to_body");
    if (!mounting || mounting->kind() != Node::Kind::list || mounting->items().size() != 4)
      return false;
    double quaternion[4]{}, norm = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      const Node& value = mounting->items()[i];
      if (value.kind() == Node::Kind::real)
        quaternion[i] = value.real();
      else if (value.kind() == Node::Kind::integer)
        quaternion[i] = static_cast<double>(value.integer());
      else
        return false;
      norm += quaternion[i] * quaternion[i];
    }
    const double inverse_norm = 1 / std::sqrt(norm);
    for (double& value : quaternion) value *= inverse_norm;
    const bool mounted =
        quaternion[0] != 1 || quaternion[1] != 0 || quaternion[2] != 0 || quaternion[3] != 0;
    return mounted && (quaternion[1] != 0 || quaternion[2] != 0);
  }

  bool scalar_antenna(const ModelBlock& antenna) {
    return antenna.type == "curf.simulation.antenna.isotropic" ||
           (antenna.type == "curf.simulation.antenna.analytic" && !tilted_antenna(antenna));
  }

  namespace {
    // 'H' or 'V' for an antenna whose field is that linear axis (a scalar antenna is H, the
    // pattern-frame polarization of the documented scalar convention), else 0.
    char linear_axis(const ModelBlock& antenna) {
      if (antenna.type == "curf.simulation.antenna.isotropic" ||
          antenna.type == "curf.simulation.antenna.analytic")
        return 'H';
      if (antenna.type != kPolarizedAntenna) return 0;
      const Node* polarization = antenna.params.find("polarization");
      const Node* kind =
          polarization && polarization->is_map() ? polarization->find("kind") : nullptr;
      if (!kind || kind->kind() != Node::Kind::string) return 0;
      if (kind->string() == "H") return 'H';
      if (kind->string() == "V") return 'V';
      return 0;
    }

    std::string antenna_name(const ModelBlock& antenna) {
      if (antenna.type == kPolarizedAntenna) {
        const Node* polarization = antenna.params.find("polarization");
        const Node* kind =
            polarization && polarization->is_map() ? polarization->find("kind") : nullptr;
        if (kind && kind->kind() == Node::Kind::string) return "polarized " + kind->string();
        return "polarized";
      }
      const std::string prefix = "curf.simulation.antenna.";
      return antenna.type.starts_with(prefix) ? antenna.type.substr(prefix.size()) : antenna.type;
    }
  }  // namespace

  std::string mesh_polarization(const Radar& radar) {
    const char transmit = linear_axis(radar.tx_antenna);
    if (transmit == 0 || transmit != linear_axis(radar.rx_antenna)) return {};
    return transmit == 'H' ? "hh" : "vv";
  }

  std::string mesh_polarization_refusal(const Radar& radar) {
    return "needs H/H, V/V or scalar antennas: mesh scattering computes one co-polarized "
           "amplitude, hh or vv, from the antennas, and cannot represent a transmit antenna " +
           antenna_name(radar.tx_antenna) + " with a receive antenna " +
           antenna_name(radar.rx_antenna);
  }

  // Bistatic SRP Doppler in s/s, -(d|srp - tx|/dt + d|srp - rx|/dt) / c, with
  // the transmitter and receiver on one phase center. It is evaluated in
  // extended precision and rounded once, which reproduces the correctly
  // rounded value FD synthesis certifies against.
  bool srp_doppler_value(const Vector3& position_m,
                         const Vector3& velocity_m_s,
                         const Vector3& srp_m,
                         double& out) {
    long double dot = 0;
    long double norm_squared = 0;
    for (std::size_t i = 0; i < 3; ++i) {
      const long double offset_m =
          static_cast<long double>(position_m[i]) - static_cast<long double>(srp_m[i]);
      dot += static_cast<long double>(velocity_m_s[i]) * offset_m;
      norm_squared += offset_m * offset_m;
    }
    if (norm_squared == 0) return false;

    const long double rate_mps = 2 * dot / std::sqrt(norm_squared);
    const auto doppler = static_cast<double>(-rate_mps / kSpeedOfLight);
    // An exact zero is +0, as the certified rounding gives.
    out = doppler == 0 ? 0.0 : doppler;
    return true;
  }

  std::optional<std::int64_t> first_of_run(const std::vector<std::int64_t>& ids) {
    if (ids.empty()) return std::nullopt;
    for (std::size_t i = 1; i < ids.size(); ++i)
      if (ids[i - 1] == std::numeric_limits<std::int64_t>::max() || ids[i] != ids[i - 1] + 1)
        return std::nullopt;
    return ids.front();
  }

  Node id_list(const std::vector<std::int64_t>& ids) {
    Node list = Node::list();
    for (const std::int64_t id : ids) list.push(id);
    return list;
  }

  Node synthesis_params(const Scenario& scenario) {
    Node params = Node::map();
    params.merge(scenario.radar.synthesis);
    return params;
  }

  // A radio model block's entry: errors in it belong to the scenario key that
  // authored it, or to `$.radar` for a default.
  void add_block(Pipeline& pipeline, const std::string& name, const ModelBlock& block) {
    Node& entry = pipeline.model(name, block.type, block.params);
    entry.from(block.origin.empty() ? "$.radar" : block.origin, Node::Origin::section);
    if (block.authored_type) entry.set("type", authored(block.type, block.origin + ".type"));
  }

  void add_radar(const Scenario& scenario, Pipeline& pipeline) {
    const Radar& radar = scenario.radar;
    // The timeline's own checks relate several radar keys (timing, window,
    // waveform length), so they belong to the radar section.
    if (scenario.mode == Mode::fmcw) {
      Node timeline_models = Node::map();
      timeline_models.set("waveform", "waveform");
      pipeline
          .model("timeline", "curf.simulation.timeline", timeline_params(scenario), timeline_models)
          .from("$.radar", Node::Origin::section);
      pipeline.model("waveform", "curf.simulation.waveform.fmcw", ramp_params(radar.ramp))
          .from("$.radar.ramp", Node::Origin::section);
    } else {
      pipeline.model("timeline", "curf.simulation.timeline", timeline_params(scenario))
          .from("$.radar", Node::Origin::section);
      pipeline.model("waveform", "curf.simulation.waveform.pulsed", radar.waveform)
          .from("$.radar.waveform", Node::Origin::section);
    }
    add_block(pipeline, "tx_antenna", radar.tx_antenna);
    add_block(pipeline, "rx_antenna", radar.rx_antenna);
    if (radar.array)
      pipeline.model("array", "curf.simulation.scene.array", *radar.array)
          .from("$.radar.array", Node::Origin::section);
    if (!scenario.scene.targets.empty()) {
      Node point_models = Node::map();
      point_models.set("scene", "scene");
      point_models.set("rcs", "rcs");
      pipeline.model("points", "curf.simulation.scattering.points", Node::map(), point_models);
    }
    if (scenario.clutter) add_clutter(scenario, pipeline);
    if (scenario.terrain) add_terrain(scenario, pipeline);
    if (scenario.sea) add_sea(scenario, pipeline);
    if (!scenario.meshes.empty()) add_meshes(scenario, pipeline);
    add_block(pipeline, "propagation", radar.propagation);
    for (const ReceiverEffect& effect : radar.receiver)
      pipeline.model(effect.name, effect.type, effect.params)
          .from(effect.origin, Node::Origin::section);
  }
}  // namespace curf::scenario_detail
