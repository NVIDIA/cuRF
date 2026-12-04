// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Shared pieces of the curf::Simulator tests: the typed configuration that matches
 * tests/simulator/reference_pd.yaml, YAML text for trajectories and dwell identities, a
 * reference run of that YAML through Session (with value overrides and optional re-arms), and
 * the typed dwell read back to the host.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <curf/signal/data.hpp>
#include <curf/simulation/data.hpp>
#include <curf/simulator/config/tree.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <curf/simulator/scene/models.hpp>
#include <curf/simulator/simulator.hpp>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(CURF_SIMULATOR_RECEIVER_HW)
#include "src/registration.hpp"
#endif
// curf.land_clutter.clutter's registration, from the land clutter core the tests link, as the
// library registers it.
#include "land_clutter/stage/mechanism.hpp"
// curf.terrain.surface and curf.terrain.clutter's registrations, from the terrain core and
// mechanism the tests link, as the library registers them.
#include "mechanism/clutter_registration.hpp"
#include "model/surface_registration.hpp"
#include "placement/placement_registration.hpp"
// curf.ocean_surface.sea and curf.sea_clutter.ocean, as the Simulator registers them.
#include "mechanism/ocean_registration.hpp"
#include "model/sea_registration.hpp"

// The complex scene's registration, as the library registers it (meshes.cpp, compiled into the
// tests): the models whenever they are compiled in (with or without OptiX; without it only
// scatterer tables scatter), not_supported otherwise. The vessel wakes' registration (wakes.cpp,
// compiled into the tests).
namespace curf::simulator_detail {
  bool complex_scene_available() noexcept;
  bool scatterer_tables_available() noexcept;
  Status register_complex_scene(Registry& registry) noexcept;
  Status register_wakes(Registry& registry) noexcept;
}  // namespace curf::simulator_detail

namespace simtest {
  using namespace curf;

  inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
  }

  inline std::string describe(const Status& status, const config::Error& error) {
    return std::string(status.message ? status.message : "") + " [" + error.path + ": " +
           error.message + "]";
  }

  inline void ok(const Status& status, const Simulator& simulator, const std::string& label) {
    require(is_ok(status), label + ": " + describe(status, simulator.last_error()));
  }

  constexpr std::int64_t kEpoch = 1400000000000000000;

  // A double as YAML text that reads back as the same value.
  inline std::string real(double value) {
    char text[40];
    std::snprintf(text, sizeof(text), "%.17g", value);
    std::string result(text);
    if (result.find_first_of(".en") == std::string::npos) result += ".0";
    return result;
  }

  inline std::string list3(std::span<const std::array<double, 3>> rows) {
    std::string text = "[";
    for (std::size_t i = 0; i < rows.size(); ++i)
      text += (i ? ", [" : "[") + real(rows[i][0]) + ", " + real(rows[i][1]) + ", " +
              real(rows[i][2]) + "]";
    return text + "]";
  }

  inline std::string reals_text(std::span<const double> values) {
    std::string text = "[";
    for (std::size_t i = 0; i < values.size(); ++i) text += (i ? ", " : "") + real(values[i]);
    return text + "]";
  }

  /**
   * models.scene.params.trajectory of a trajectory point scene holding `update`, written
   * independently of the Simulator: one knot at 0 s and no target list for no target.
   */
  inline std::string trajectory_yaml(const sim::TargetUpdate& update, std::int64_t capacity = 8) {
    const std::vector<double> none{0.0};
    std::string text =
        "{epoch_gps_ns: " + std::to_string(update.times.reference.gps_ns) + ", times_s: " +
        reals_text(update.targets.empty() ? std::span<const double>(none) : update.times.times_s) +
        ", knot_capacity: " + std::to_string(capacity);
    if (!update.targets.empty()) {
      text += ", targets: [";
      for (std::size_t i = 0; i < update.targets.size(); ++i) {
        const sim::TargetTrajectory& t = update.targets[i];
        text += std::string(i ? ", " : "") + "{id: " + std::to_string(t.id) +
                ", rcs_sqm: " + real(t.rcs_sqm) + ", coefficient: [" + real(t.coefficient[0]) +
                ", " + real(t.coefficient[1]) + "], fluctuation_model: swerling_" +
                std::to_string(static_cast<int>(t.fluctuation)) +
                ", positions_m: " + list3(t.position_m);
        if (!t.velocity_m_s.empty()) text += ", velocities_m_s: " + list3(t.velocity_m_s);
        text += "}";
      }
      text += "]";
    }
    return text + "}";
  }

  /** models.platform of a sampled platform on `path` (entity 1). */
  inline std::string platform_yaml(const sim::PlatformTrajectory& path, std::int64_t capacity = 8) {
    std::string text =
        "{type: curf.simulation.platform.sampled, params: {entity_id: 1, "
        "epoch_gps_ns: " +
        std::to_string(path.times.reference.gps_ns) +
        ", times_s: " + reals_text(path.times.times_s) + ", positions_m: " + list3(path.position_m);
    if (!path.velocity_m_s.empty()) text += ", velocities_m_s: " + list3(path.velocity_m_s);
    if (!path.attitude.empty()) {
      text += ", attitudes: [";
      for (std::size_t i = 0; i < path.attitude.size(); ++i)
        text += std::string(i ? ", [" : "[") + real(path.attitude[i][0]) + ", " +
                real(path.attitude[i][1]) + ", " + real(path.attitude[i][2]) + ", " +
                real(path.attitude[i][3]) + "]";
      text += "]";
    }
    return text + ", knot_capacity: " + std::to_string(capacity) + "}}";
  }

  /**
   * models.platform of the static platform the Simulator builds when the platform has no
   * trajectory (entity 1 at the origin with the identity attitude).
   */
  inline std::string static_platform_yaml() {
    return "{type: curf.simulation.platform.linear, params: {entity_id: 1, "
           "reference_epoch_gps_ns: " +
           std::to_string(kEpoch) +
           ", position_m: [0.0, 0.0, 0.0], velocity_m_s: [0.0, 0.0, 0.0], attitude: [1.0, 0.0, "
           "0.0, 0.0]}}";
  }

  /** The typed configuration of reference_pd.yaml, with storage for its spans. */
  struct Base {
    std::vector<double> times{-0.01, 0.0, 0.01, 0.02, 0.03};
    std::vector<std::array<double, 3>> t0_position{{599.7, 0.5, 10.0},
                                                   {600.0, 0.0, 10.0},
                                                   {600.3, 0.5, 10.0},
                                                   {600.6, 2.0, 10.0},
                                                   {600.9, 4.5, 10.0}};
    std::vector<std::array<double, 3>> t0_velocity{{30.0, -100.0, 0.0},
                                                   {30.0, 0.0, 0.0},
                                                   {30.0, 100.0, 0.0},
                                                   {30.0, 200.0, 0.0},
                                                   {30.0, 300.0, 0.0}};
    std::vector<std::array<double, 3>> t1_position{{1200.5, 0.0, 20.0},
                                                   {1200.0, 0.0, 20.0},
                                                   {1199.5, 0.0, 20.0},
                                                   {1199.0, 0.0, 20.0},
                                                   {1198.5, 0.0, 20.0}};
    std::vector<std::array<double, 3>> t2_position{{1699.9, 300.2, 0.0},
                                                   {1700.0, 300.0, 0.0},
                                                   {1700.1, 299.8, 0.0},
                                                   {1700.2, 299.6, 0.0},
                                                   {1700.3, 299.4, 0.0}};
    std::vector<std::array<double, 3>> t2_velocity{{10.0, -20.0, 0.0},
                                                   {10.0, -20.0, 0.0},
                                                   {10.0, -20.0, 0.0},
                                                   {10.0, -20.0, 0.0},
                                                   {10.0, -20.0, 0.0}};
    std::vector<std::array<double, 3>> platform_position{{-0.05, 0.0, 0.0},
                                                         {0.0, 0.0, 0.0},
                                                         {0.05, 0.0, 0.0},
                                                         {0.1, 0.0, 0.0},
                                                         {0.15, 0.0, 0.0}};
    std::vector<std::array<double, 3>> platform_velocity =
        std::vector<std::array<double, 3>>(5, {5.0, 0.0, 0.0});
    std::vector<std::array<double, 4>> platform_attitude =
        std::vector<std::array<double, 4>>(5, {0.9999875000260416, 0.0, 0.0, 0.004999979166692708});
    std::vector<std::array<double, 2>> chips{{1.0, 0.0},
                                             {1.0, 0.0},
                                             {1.0, 0.0},
                                             {1.0, 0.0},
                                             {1.0, 0.0},
                                             {-1.0, 0.0},
                                             {-1.0, 0.0},
                                             {1.0, 0.0},
                                             {1.0, 0.0},
                                             {-1.0, 0.0},
                                             {1.0, 0.0},
                                             {-1.0, 0.0},
                                             {1.0, 0.0}};
    std::vector<sim::TargetTrajectory> target_list;
    std::vector<sim::Platform> platforms;

    Base() {
      sim::TargetTrajectory t0;
      t0.id = 1;
      t0.rcs_sqm = 10.0;
      t0.fluctuation = sim::Fluctuation::swerling_0;
      t0.position_m = t0_position;
      t0.velocity_m_s = t0_velocity;
      sim::TargetTrajectory t1;
      t1.id = 2;
      t1.rcs_sqm = 5.0;
      t1.fluctuation = sim::Fluctuation::swerling_1;
      t1.position_m = t1_position;
      sim::TargetTrajectory t2;
      t2.id = 3;
      t2.rcs_sqm = 20.0;
      t2.fluctuation = sim::Fluctuation::swerling_2;
      t2.coefficient = {0.8, 0.6};
      t2.position_m = t2_position;
      t2.velocity_m_s = t2_velocity;
      target_list = {t0, t1, t2};
      sim::Platform platform;
      platform.entity_id = 1;
      platform.trajectory.times = {Epoch{kEpoch}, times};
      platform.trajectory.position_m = platform_position;
      platform.trajectory.velocity_m_s = platform_velocity;
      platform.trajectory.attitude = platform_attitude;
      platforms = {platform};
    }
    Base(const Base&) = delete;
    Base& operator=(const Base&) = delete;

    sim::Timing timing() const {
      sim::Timing value;
      value.prf_hz = 10000.0;
      value.pulses = 64;
      value.samples = 256;
      value.sample_rate_hz = 20.0e6;
      value.sample_delay_s = 2.0e-6;
      return value;
    }
    sim::Waveform waveform() const {
      sim::Waveform value;
      value.carrier_hz = 9.5e9;
      value.peak_power_w = 100.0;
      value.family = sim::WaveformFamily::phase_code;
      value.chip_duration_s = 1.0e-7;
      value.support_origin_s = 0.0;
      value.chips = chips;
      return value;
    }
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.timing = timing();
      value.waveform = waveform();
      value.antenna.transmit.power_gain = 1000.0;
      value.antenna.receive.power_gain = 1000.0;
      value.receiver.noise = sim::Noise{};
      value.platforms = platforms;
      value.scene.max_targets = 4;
      value.scene.max_knots = 8;
      value.epoch = Epoch{kEpoch};
      return value;
    }
    sim::TargetUpdate targets() const { return {{Epoch{kEpoch}, times}, target_list}; }
  };

  /**
   * Another value in every field of `w` its family does not read (sequence_index stays: the
   * pipeline carries it for every polyphase code). The pipeline built from `w` must not change.
   */
  inline void change_unread(sim::Waveform& w) {
    static const std::vector<std::array<double, 2>> kChips{{0.0, 1.0}, {1.0, 0.0}, {0.0, -1.0}};
    using F = sim::WaveformFamily;
    const F f = w.family;
    const bool coded =
        f == F::barker13 || f == F::phase_code || f == F::barker || f == F::polyphase;
    if (f != F::lfm && f != F::rectangular) w.duration_s = 3.3e-6;
    if (f != F::lfm) w.bandwidth_hz = 7.0e5;
    if (f != F::gaussian) {
      w.sigma_s = 4.4e-7;
      w.support_sigma = 2.5;
    }
    if (!coded && f != F::rectangular) w.support_origin_s = 1.0e-8;
    if (!coded) w.chip_duration_s = 3.0e-7;
    if (f != F::phase_code) w.chips = kChips;
    if (f != F::barker && f != F::polyphase) {
      w.chip_count = 5;
      w.code = sim::PolyphaseCode::p3;
      w.sequence_index = 7;
    }
    if (f != F::stepped_fm) {
      w.sample_rate_hz = 1.0e6;
      w.num_steps = 3;
      w.step_duration_s = 1.0e-6;
      w.frequency_step_hz = 2.0e3;
      w.start_frequency_hz = 1.0e3;
      w.frequency_offset_hz = 5.0;
    }
    if (f != F::barker && f != F::polyphase && f != F::stepped_fm) w.maximum_setup_bytes = 12345;
  }

  /** Another value in every noise and phase-error field of `r` its mode does not read. */
  inline void change_unread(sim::Receiver& r) {
    static const std::vector<double> kPhases{0.1, 0.2, 0.3};
    if (r.noise) {
      sim::Noise& n = *r.noise;
      if (n.mode != sim::NoiseMode::hardware) {
        n.temperature_k = 100.0;
        n.noise_factor = 3.0;
        n.bandwidth_hz = 1.0e6;
      }
      if (n.mode != sim::NoiseMode::rms) n.rms_sqrt_w = 5.0e-6;
    }
    if (r.phase_error) {
      sim::PhaseError& e = *r.phase_error;
      if (e.mode == sim::PhaseErrorMode::polynomial) {
        e.phase_rad = kPhases;
        e.source_id = "unread";
      } else {
        e.quadratic_rad = 0.7;
        e.cubic_rad = -0.2;
      }
    }
  }

  /**
   * The parameters of curf.simulation.waveform.pulsed that the scenario builder writes for
   * `w` (the family's fields only), written independently of the Simulator; `capacity` above 0
   * adds chip_capacity.
   */
  inline ParamTree waveform_params(const sim::Waveform& w, std::int64_t capacity = 0) {
    using F = sim::WaveformFamily;
    static constexpr const char* kFamilies[] = {"lfm",
                                                "gaussian",
                                                "rectangular",
                                                "barker13",
                                                "phase_code",
                                                "barker",
                                                "polyphase",
                                                "stepped_fm"};
    static constexpr const char* kCodes[] = {"frank", "p1", "p2", "p3", "p4", "zadoff_chu"};
    ParamTree tree = ParamTree::object();
    tree.set("family", kFamilies[static_cast<int>(w.family)]);
    const bool coded = w.family == F::barker13 || w.family == F::phase_code ||
                       w.family == F::barker || w.family == F::polyphase;
    switch (w.family) {
      case F::lfm:
        tree.set("duration", w.duration_s);
        tree.set("bandwidth", w.bandwidth_hz);
        break;
      case F::gaussian:
        tree.set("sigma", w.sigma_s);
        tree.set("support_sigma", w.support_sigma);
        break;
      case F::rectangular:
        tree.set("duration", w.duration_s);
        tree.set("support_origin", w.support_origin_s);
        break;
      case F::stepped_fm:
        tree.set("sample_rate_hz", w.sample_rate_hz);
        tree.set("num_steps", w.num_steps);
        tree.set("step_duration_s", w.step_duration_s);
        tree.set("frequency_step_hz", w.frequency_step_hz);
        tree.set("start_frequency_hz", w.start_frequency_hz);
        tree.set("frequency_offset_hz", w.frequency_offset_hz);
        break;
      default:
        break;
    }
    if (w.family == F::barker || w.family == F::polyphase) {
      if (w.family == F::polyphase) tree.set("code", kCodes[static_cast<int>(w.code)]);
      tree.set("chip_count", w.chip_count);
    }
    if (coded) {
      tree.set("chip_duration", w.chip_duration_s);
      tree.set("support_origin", w.support_origin_s);
    }
    if (w.family == F::phase_code) {
      ParamTree chips = ParamTree::list();
      for (const auto& chip : w.chips) chips.push(ParamTree::list({chip[0], chip[1]}));
      tree.set("chips", std::move(chips));
    }
    if (w.family == F::polyphase) tree.set("sequence_index", w.sequence_index);
    if ((w.family == F::barker || w.family == F::polyphase || w.family == F::stepped_fm) &&
        w.maximum_setup_bytes != std::numeric_limits<std::int64_t>::max())
      tree.set("maximum_setup_bytes", w.maximum_setup_bytes);
    if (capacity > 0) tree.set("chip_capacity", capacity);
    return tree;
  }

  /** `value` as YAML flow text that reads back as the same values. */
  inline std::string yaml_text(const Params& value) {
    switch (value.kind) {
      case ParamKind::boolean:
        return value.value.boolean ? "true" : "false";
      case ParamKind::integer:
        return std::to_string(value.value.integer);
      case ParamKind::real:
        return real(value.value.real);
      case ParamKind::string:
        return "\"" + std::string(value.value.string.data, value.value.string.size) + "\"";
      case ParamKind::list: {
        std::string text = "[";
        for (std::size_t i = 0; i < value.value.list.size; ++i)
          text += (i ? ", " : "") + yaml_text(value.value.list.data[i]);
        return text + "]";
      }
      case ParamKind::object: {
        std::string text = "{";
        for (std::size_t i = 0; i < value.value.object.size; ++i) {
          const ParamEntry& entry = value.value.object.data[i];
          text += (i ? ", " : "") + std::string(entry.name.data, entry.name.size) + ": " +
                  yaml_text(entry.value);
        }
        return text + "}";
      }
      default:
        return "null";
    }
  }

  /** The override of reference_pd.yaml's waveform parameters for `w`. */
  inline std::pair<std::string, std::string> waveform_override(const sim::Waveform& w,
                                                               std::int64_t capacity = 0) {
    const ParamTree tree = waveform_params(w, capacity);
    return {"models.waveform.params", yaml_text(tree.view())};
  }

  inline int builtins(curf_registry* registry, const curf_host_info*) {
    if (!is_ok(scene::register_types(*registry))) return 1;
    if (!is_ok(land_clutter::register_clutter(*registry))) return 1;
    if (!is_ok(terrain::register_models(*registry))) return 1;
    if (!is_ok(terrain::register_placement_model(*registry))) return 1;
    if (!is_ok(terrain::register_clutter_model(*registry))) return 1;
    if (simulator_detail::scatterer_tables_available() &&
        !is_ok(simulator_detail::register_complex_scene(*registry)))
      return 1;
    if (!is_ok(ocean_surface::register_models(*registry))) return 1;
    if (!is_ok(sea_clutter::register_ocean_mechanism(*registry))) return 1;
    if (!is_ok(simulator_detail::register_wakes(*registry))) return 1;
#if defined(CURF_SIMULATOR_RECEIVER_HW)
    if (!is_ok(receiver_hw::register_effects(*registry))) return 1;
#endif
    return 0;
  }

  inline std::string read_file(const std::string& path) {
    std::ifstream file(path);
    require(file.good(), "cannot read " + path);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
  }

  inline std::string reference_yaml() {
    return read_file(std::string(CURF_SIMULATOR_TEST_DIR) + "/reference_pd.yaml");
  }

  // The run context the Simulator builds: run 1, scenario 1, scene version 1, one clock and
  // one phase reference at the first dwell's epoch.
  inline std::string context_yaml(std::int64_t origin = kEpoch) {
    const std::string epoch = std::to_string(origin);
    return "curf_run_context: {schema: 1}\nrun_id: 1\ndevice: 0\nscenario_id: 1\n"
           "scene_version: 1\nframe: {crs: \"\", reference_anchor: [0.0, 0.0, 0.0], "
           "recenter_origin: [0.0, 0.0, 0.0]}\nclocks:\n  - {id: 1, origin_gps_ns: " +
           epoch + "}\nphases:\n  - {id: 1, clock_id: 1, origin_gps_ns: " + epoch +
           ", phase_cycles: 0.0}\n";
  }

  /** One dwell's samples [channels, pulses, samples] on the host, with what describes it. */
  struct Dwell {
    std::vector<unsigned char> iq;
    std::int64_t channels = 0, pulses = 0, samples = 0;
    std::int64_t first_window = 0;         ///< reference runs: window index of the first pulse
    std::vector<BlockHeader> headers;      ///< reference runs only
    std::vector<std::int64_t> window_ids;  ///< reference runs: each pulse's transmission ID
    std::vector<double> pulse_times_s;
    double noise_power = 0;
    Epoch start{};
    /// Each pulse's transmit row: Simulator::pulse_info() for a typed dwell, the schedule's
    /// pulse block for an example run (example.hpp); empty for the other reference runs.
    std::vector<sim::PulseInfo> pulse_info;
  };

  using Overrides = std::vector<std::pair<std::string, std::string>>;

  /**
   * Overrides that configure the reference for one dwell of a sequence: its epoch (timeline
   * and `blocks` authored block epochs), collection ID and transmission_id_offset.
   */
  inline Overrides identity_overrides(std::int64_t collection_id,
                                      std::int64_t offset,
                                      std::int64_t epoch,
                                      std::size_t blocks = 1) {
    Overrides edits{{"models.timeline.params.epoch_gps_ns", std::to_string(epoch)},
                    {"models.timeline.params.collection_id", std::to_string(collection_id)},
                    {"models.timeline.params.transmission_id_offset", std::to_string(offset)}};
    for (std::size_t b = 0; b < blocks; ++b)
      edits.push_back(
          {"execution.blocks." + std::to_string(b) + ".epoch_gps_ns", std::to_string(epoch)});
    return edits;
  }

  /** Dwell k of a timing with max(T) = `largest`, unchanged since the first dwell. */
  inline Overrides dwell_overrides(std::int64_t k,
                                   std::int64_t epoch,
                                   std::int64_t largest,
                                   std::size_t blocks = 1) {
    return identity_overrides(1 + k, k * largest, epoch, blocks);
  }

  /** A re-arm before a later dwell of a reference run. */
  struct Rearm {
    std::optional<Epoch> start;
    std::vector<c128> chips;                          ///< empty: the code stays
    std::optional<sim::TargetUpdate> targets;         ///< absent: the targets stay
    std::optional<sim::PlatformTrajectory> platform;  ///< absent: the platform stays
  };

  // Centered-difference knot velocities, as the trajectory scene derives them.
  inline std::vector<double> derived_velocities(std::span<const double> times,
                                                std::span<const std::array<double, 3>> rows) {
    std::vector<double> out(3 * rows.size(), 0.0);
    if (rows.size() < 2) return out;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const std::size_t before = i ? i - 1 : 0, after = i + 1 < rows.size() ? i + 1 : i;
      for (std::size_t j = 0; j < 3; ++j)
        out[3 * i + j] = (rows[after][j] - rows[before][j]) / (times[after] - times[before]);
    }
    return out;
  }

  // Gather one completed block of a reference run, as the Simulator lays a dwell out.
  inline void gather(const CompletedBlock& frame,
                     std::size_t signal_node,
                     std::size_t signal_port,
                     std::size_t pulse_node,
                     std::size_t pulse_port,
                     Dwell& dwell) {
    const BlockHeader header = frame.header();
    dwell.headers.push_back(header);
    OutputLease lease;
    require(is_ok(frame.output(signal_node, signal_port, lease)), "receive.signal lease");
    const auto& block = *static_cast<const SignalBlock*>(lease.view().data);
    require(block.header.dtype == DType::c64, "receive.signal is not c64");
    const std::int64_t channels = block.header.n_ch, windows = block.header.n_win,
                       samples = block.header.n_samp;
    require(dwell.channels == channels && dwell.samples == samples, "block shape differs");
    require(cudaDeviceSynchronize() == cudaSuccess, "device synchronize");
    const std::size_t row = static_cast<std::size_t>(samples) * 8;
    const std::int64_t first = header.window_begin - dwell.first_window;
    for (std::int64_t channel = 0; channel < channels; ++channel)
      require(cudaMemcpy(
                  dwell.iq.data() + static_cast<std::size_t>(channel * dwell.pulses + first) * row,
                  static_cast<const unsigned char*>(block.data.data) +
                      static_cast<std::size_t>(channel * windows) * row,
                  static_cast<std::size_t>(windows) * row,
                  cudaMemcpyDeviceToHost) == cudaSuccess,
              "receive.signal copy");
    dwell.noise_power = block.header.noise_power;
    lease.reset();
    OutputLease pulse;
    require(is_ok(frame.output(pulse_node, pulse_port, pulse)), "schedule.pulse lease");
    const auto& rows = *static_cast<const PulseBlock*>(pulse.view().data);
    const auto* ids = static_cast<const std::int64_t*>(rows.tx.transmission_id.data);
    const auto* times = static_cast<const double*>(rows.tx.TxTime.data);
    const auto* nominal = static_cast<const std::int64_t*>(rows.windows.NominalTx.data);
    for (std::int64_t window = 0; window < windows; ++window)
      dwell.window_ids[static_cast<std::size_t>(first + window)] = nominal[window];
    for (std::int64_t window = 0; window < windows; ++window)
      for (std::int32_t r = 0; r < rows.tx.count; ++r)
        if (ids[r] == nominal[window]) {
          dwell.pulse_times_s[static_cast<std::size_t>(first + window)] = times[r];
          break;
        }
  }

  inline void run_reference_dwell(Session& session,
                                  std::int64_t pulses,
                                  std::int64_t channels,
                                  std::int64_t samples,
                                  std::int64_t first_window,
                                  Dwell& dwell) {
    dwell.first_window = first_window;
    std::size_t signal_node = 0, signal_port = 0, pulse_node = 0, pulse_port = 0;
    require(is_ok(session.output_endpoint({"receive", 7}, {"signal", 6}, signal_node, signal_port)),
            "receive.signal endpoint");
    require(is_ok(session.output_endpoint({"schedule", 8}, {"pulse", 5}, pulse_node, pulse_port)),
            "schedule.pulse endpoint");
    dwell.channels = channels;
    dwell.pulses = pulses;
    dwell.samples = samples;
    dwell.iq.assign(static_cast<std::size_t>(channels * pulses * samples) * 8, 0);
    dwell.pulse_times_s.assign(static_cast<std::size_t>(pulses), 0.0);
    dwell.window_ids.assign(static_cast<std::size_t>(pulses), 0);
    const std::size_t blocks = session.block_count();
    std::size_t next = 0, done = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
    while (done < blocks) {
      while (next < blocks) {
        BlockHeader header{};
        require(is_ok(session.block_at(next, header)), "block header");
        const StepResult pushed = session.push(header);
        if (pushed.state == StepState::back_pressure) break;
        require(pushed.state != StepState::failed, "push failed");
        ++next;
      }
      require(session.step().state != StepState::failed, "step failed");
      for (;;) {
        CompletedBlock frame;
        const Status status = session.pull(frame);
        if (status.code == StatusCode::work_limit) break;
        require(is_ok(status), "pull failed");
        gather(frame, signal_node, signal_port, pulse_node, pulse_port, dwell);
        ++done;
      }
      require(std::chrono::steady_clock::now() < deadline, "reference dwell timed out");
    }
    require(!dwell.headers.empty(), "the reference dwell has no block");
    dwell.start = dwell.headers.front().epoch;
  }

  inline std::vector<Dwell> run_reference_text(const std::string& text,
                                               const Overrides& overrides,
                                               std::int64_t pulses,
                                               std::int64_t channels,
                                               std::int64_t samples,
                                               const std::vector<Rearm>& rearms = {},
                                               std::int64_t origin = kEpoch,
                                               std::int64_t first_window = 0);

  /** reference_pd.yaml with `overrides`, as run_reference_text runs it. */
  inline std::vector<Dwell> run_reference(const Overrides& overrides,
                                          std::int64_t pulses,
                                          std::int64_t channels,
                                          std::int64_t samples,
                                          const std::vector<Rearm>& rearms = {},
                                          std::int64_t origin = kEpoch,
                                          std::int64_t first_window = 0) {
    return run_reference_text(reference_yaml(),
                              overrides,
                              pulses,
                              channels,
                              samples,
                              rearms,
                              origin,
                              first_window);
  }

  /**
   * reference_pd.yaml with the execution section the Simulator gives authored blocks (history
   * pulses): no memory plan, two blocks in flight.
   */
  inline std::string reference_without_plan() {
    std::string text = reference_yaml();
    const std::string plan =
        "  memory_plan:\n    pulses_per_block: 0\n    memory_budget_bytes: 268435456\n";
    const std::size_t at = text.find(plan);
    require(at != std::string::npos, "reference_pd.yaml has no memory plan");
    text.replace(at, plan.size(), "  blocks_in_flight: 2\n");
    return text;
  }

  /** The arrays a DwellUpdate made by update_of points into. */
  struct UpdateArrays {
    std::vector<c128> chip_values;
    std::optional<DwellChips> chips;
    std::vector<PointTarget> points;
    std::vector<double> times, positions, velocities;
    std::optional<DwellTargets> targets;
    std::vector<double> knot_positions, knot_velocities, knot_attitudes;
    std::optional<DwellMotion> motion;
    UpdateArrays() = default;
    UpdateArrays(const UpdateArrays&) = delete;
    UpdateArrays& operator=(const UpdateArrays&) = delete;
  };

  /**
   * The DwellUpdate of `step` for Session::rearm or Session::restage, its arrays in `arrays`:
   * trajectory targets with velocities for all (derived where a target gives none) or none.
   */
  inline DwellUpdate update_of(const Rearm& step, UpdateArrays& arrays) {
    DwellUpdate update;
    update.start = step.start;
    if (!step.chips.empty()) {
      arrays.chip_values = step.chips;
      arrays.chips = DwellChips{{"waveform", 8}, arrays.chip_values};
      update.chips = {&*arrays.chips, 1};
    }
    if (step.targets) {
      const sim::TargetUpdate& u = *step.targets;
      arrays.times.assign(u.times.times_s.begin(), u.times.times_s.end());
      if (u.targets.empty()) arrays.times = {0.0};
      bool any = false;
      for (const auto& t : u.targets) any = any || !t.velocity_m_s.empty();
      for (const auto& t : u.targets) {
        PointTarget p{};
        p.target_id = static_cast<std::uint64_t>(t.id);
        p.fluctuation_model = static_cast<std::uint32_t>(t.fluctuation);
        p.state.effective_rcs_sqm = t.rcs_sqm;
        p.state.coefficient = t.coefficient;
        arrays.points.push_back(p);
        for (const auto& row : t.position_m)
          arrays.positions.insert(arrays.positions.end(), row.begin(), row.end());
        if (!any) continue;
        if (t.velocity_m_s.empty()) {
          const std::vector<double> d = derived_velocities(u.times.times_s, t.position_m);
          arrays.velocities.insert(arrays.velocities.end(), d.begin(), d.end());
        } else
          for (const auto& row : t.velocity_m_s)
            arrays.velocities.insert(arrays.velocities.end(), row.begin(), row.end());
      }
      arrays.targets = DwellTargets{
          {"scene", 5},
          Epoch{},
          arrays.points,
          TrajectoryKnots{u.times.reference, arrays.times, arrays.positions, arrays.velocities}};
      update.targets = {&*arrays.targets, 1};
    }
    if (step.platform) {
      const sim::PlatformTrajectory& path = *step.platform;
      for (const auto& row : path.position_m)
        arrays.knot_positions.insert(arrays.knot_positions.end(), row.begin(), row.end());
      for (const auto& row : path.velocity_m_s)
        arrays.knot_velocities.insert(arrays.knot_velocities.end(), row.begin(), row.end());
      for (const auto& row : path.attitude)
        arrays.knot_attitudes.insert(arrays.knot_attitudes.end(), row.begin(), row.end());
      arrays.motion = DwellMotion{{"platform", 8},
                                  MotionKnots{path.times.reference,
                                              path.times.times_s,
                                              arrays.knot_positions,
                                              arrays.knot_velocities,
                                              arrays.knot_attitudes}};
      update.motions = {&*arrays.motion, 1};
    }
    return update;
  }

  /**
   * `text` (a pipeline document) with `overrides` through Session::configure_yaml, the same
   * built-ins and an equal run context; dwell 0, then one dwell per re-arm.
   */
  inline std::vector<Dwell> run_reference_text(const std::string& text,
                                               const Overrides& overrides,
                                               std::int64_t pulses,
                                               std::int64_t channels,
                                               std::int64_t samples,
                                               const std::vector<Rearm>& rearms,
                                               std::int64_t origin,
                                               std::int64_t first_window) {
    std::vector<CompositionOverride> edits;
    for (const auto& [path, value] : overrides)
      edits.push_back({{path.data(), path.size()}, {value.data(), value.size()}});
    const std::string context_text = context_yaml(origin);
    Stream stream;
    require(is_ok(Stream::create(0, stream)), "stream");
    std::vector<Dwell> dwells;
    RunContextOwner context;
    {
      ComposerOptions options;
      options.builtins = builtins;
      Session session(options);
      config::Error error{};
      Status status =
          session.configure_yaml({text.data(), text.size()}, edits.data(), edits.size(), error);
      require(is_ok(status),
              std::string("reference configure: ") + error.path + ": " + error.message);
      status =
          RunContextOwner::from_yaml({context_text.data(), context_text.size()}, context, error);
      require(is_ok(status), std::string("reference context: ") + error.message);
      require(is_ok(session.set_consumer_streams({&stream, 1})), "consumer streams");
      RunContext run{};
      require(is_ok(context.context(run)), "context view");
      status = session.prepare(run, context.owner(), error);
      require(is_ok(status),
              std::string("reference prepare: ") + error.path + ": " + error.message);
      run_reference_dwell(session, pulses, channels, samples, first_window, dwells.emplace_back());
      for (const Rearm& step : rearms) {
        UpdateArrays arrays;
        const DwellUpdate update = update_of(step, arrays);
        const Status rearmed = session.rearm(update);
        require(is_ok(rearmed),
                std::string("reference rearm: ") + (rearmed.message ? rearmed.message : ""));
        run_reference_dwell(session,
                            pulses,
                            channels,
                            samples,
                            first_window,
                            dwells.emplace_back());
      }
      require(is_ok(session.close()), "reference close");
      require(is_ok(context.drain()), "reference drain");
    }
    return dwells;
  }

  /** The Simulator's last dwell, read back to the host. */
  inline Dwell typed_dwell(Simulator& simulator) {
    Dwell dwell;
    sim::DwellOutput output;
    ok(simulator.device_output(output), simulator, "device_output");
    dwell.channels = output.channels;
    dwell.pulses = output.pulses;
    dwell.samples = output.samples;
    require(output.bytes ==
                static_cast<std::size_t>(output.channels * output.pulses * output.samples) * 8,
            "output size");
    dwell.iq.resize(output.bytes);
    require(
        cudaMemcpy(dwell.iq.data(), output.data, output.bytes, cudaMemcpyDefault) == cudaSuccess,
        "device output copy");
    std::size_t count = 0;
    dwell.pulse_times_s.resize(static_cast<std::size_t>(output.pulses));
    ok(simulator.pulse_times(dwell.pulse_times_s, count), simulator, "pulse_times");
    require(count == dwell.pulse_times_s.size(), "pulse count");
    ok(simulator.noise_power(dwell.noise_power), simulator, "noise_power");
    ok(simulator.dwell_start(dwell.start), simulator, "dwell_start");
    dwell.pulse_info.resize(static_cast<std::size_t>(output.pulses));
    ok(simulator.pulse_info(dwell.pulse_info, count), simulator, "pulse_info");
    require(count == dwell.pulse_info.size(), "pulse_info count");
    return dwell;
  }

  inline bool nontrivial(const Dwell& dwell) {
    for (const unsigned char byte : dwell.iq)
      if (byte) return true;
    return false;
  }

  /** Mean power of the dwell's complex samples, W (the mean of |IQ|^2). */
  inline double mean_power(const Dwell& dwell) {
    std::vector<float> values(dwell.iq.size() / sizeof(float));
    std::memcpy(values.data(), dwell.iq.data(), values.size() * sizeof(float));
    double sum = 0;
    for (const float value : values) sum += static_cast<double>(value) * value;
    return values.empty() ? 0.0 : sum / static_cast<double>(values.size() / 2);
  }

  /**
   * How far the targets' echoes must lift a dwell's mean sample power above its declared
   * noise power. Noise alone gives a ratio near 1; the targets of these tests give ratios of
   * hundreds or more.
   */
  constexpr double kSignalFactor = 10.0;

  /**
   * The targets contributed to `dwell`: its mean sample power is above kSignalFactor times
   * its declared noise power (above zero without noise).
   */
  inline void signal_present(const Dwell& dwell, const std::string& label) {
    const double power = mean_power(dwell);
    require(power > kSignalFactor * dwell.noise_power && power > 0,
            label + ": the mean sample power " + std::to_string(power) + " W is not above " +
                std::to_string(kSignalFactor) + " times the noise power " +
                std::to_string(dwell.noise_power) + " W (no target signal)");
  }

  /** Byte equality of the samples and the accessors' values. */
  inline void same(const Dwell& typed, const Dwell& reference, const std::string& label) {
    require(typed.channels == reference.channels && typed.pulses == reference.pulses &&
                typed.samples == reference.samples,
            label + ": shapes differ");
    require(nontrivial(reference), label + ": the reference dwell is all zero");
    if (typed.iq != reference.iq) {
      std::size_t first = 0;
      while (typed.iq[first] == reference.iq[first]) ++first;
      throw std::runtime_error(label + ": IQ differs from byte " + std::to_string(first) + " of " +
                               std::to_string(typed.iq.size()));
    }
    require(typed.start.gps_ns == reference.start.gps_ns, label + ": dwell start differs");
    require(std::memcmp(typed.pulse_times_s.data(),
                        reference.pulse_times_s.data(),
                        typed.pulse_times_s.size() * sizeof(double)) == 0,
            label + ": pulse times differ");
    require(std::memcmp(&typed.noise_power, &reference.noise_power, sizeof(double)) == 0,
            label + ": noise power differs");
  }

  /** Requires `status` to carry `code` and the simulator's last error to name `path`. */
  inline void expect(const Status& status,
                     StatusCode code,
                     const Simulator& simulator,
                     const std::string& path,
                     const std::string& label) {
    require(status.code == code && std::string(simulator.last_error().path) == path,
            label + ": expected code " + std::to_string(static_cast<int>(code)) + " at '" + path +
                "', got code " + std::to_string(static_cast<int>(status.code)) + " " +
                describe(status, simulator.last_error()));
  }

  inline double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  /** `text` with the first occurrence of `from` replaced by `to`; throws when there is none. */
  inline std::string replaced(std::string text, const std::string& from, const std::string& to) {
    const std::size_t at = text.find(from);
    require(at != std::string::npos, "the text has no '" + from + "'");
    return text.replace(at, from.size(), to);
  }

  /** Thrown by a check that cannot run in this build; run_checks reports it as skipped. */
  struct Skip : std::runtime_error {
    using std::runtime_error::runtime_error;
  };

  /**
   * The main() of a simulator test program: runs the check named by argv[1]. Returns 0 on
   * success, 1 on failure, 2 for a bad command line and 77 (CTest's skip code) for a Skip.
   */
  inline int run_checks(int argc,
                        char** argv,
                        const std::map<std::string, std::function<void()>>& checks) {
    if (argc != 2 || !checks.count(argv[1])) {
      std::fprintf(stderr, "usage: %s CHECK\n", argv[0]);
      return 2;
    }
    try {
      checks.at(argv[1])();
      std::printf("simulator.%s: PASS\n", argv[1]);
      return 0;
    } catch (const Skip& skip) {
      std::printf("simulator.%s: SKIPPED: %s\n", argv[1], skip.what());
      return 77;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "simulator.%s: FAIL: %s\n", argv[1], error.what());
      return 1;
    }
  }
}  // namespace simtest
