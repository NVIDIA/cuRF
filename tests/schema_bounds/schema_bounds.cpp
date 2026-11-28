// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Schema bounds of the simulation types match their constructors.
 *
 * Each case parses YAML params against a registered type's schema, as the composer does.
 * A value the constructor refuses must fail at the key's path (zero where the constructor
 * requires a positive value, a waveform ID other than 0, a bistatic link outside fast time, a
 * Swerling model above 4, a negative target capacity); the boundary value it accepts must pass.
 *
 * Usage: curf_schema_bounds_test
 */
#include <cstdio>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/scene/models.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
  using namespace curf;

  void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
  }

  constexpr char kFastCommon[] =
      "domain: fast_time\ncollection_id: 11\nfirst_window: 0\nepoch_gps_ns: 1400000000000000000\n"
      "carrier_hz: 1.0e10\npeak_power_w: 1000.0\nreceiver_id: 1\ntransmitter_id: 1\n"
      "tx_phase_ref_id: 1\nrx_phase_ref_id: 1\nsample_count: 64\naxis0: 1.0e-6\n"
      "axis_step: 1.0e-8\npulse_times_s: [0.0, 1.0e-3]\ntransmission_ids: [1, 2]\n";
  constexpr char kFdCommon[] =
      "domain: fd_stepped\ncollection_id: 11\nfirst_window: 0\nepoch_gps_ns: 1400000000000000000\n"
      "carrier_hz: 1.0e10\npeak_power_w: 1000.0\nreceiver_id: 1\ntransmitter_id: 1\n"
      "tx_phase_ref_id: 1\nrx_phase_ref_id: 1\nsample_count: 16\naxis0: 9.9e9\naxis_step: 1.0e6\n"
      "srp_scene_m: [[0, 0, 0]]\nsar_afdop: [1.0]\nsar_toa1_s: [-1.0e-7]\nsar_toa2_s: [1.0e-7]\n"
      "pulse_times_s: [0.0, 1.0e-3]\ntransmission_ids: [1, 2]\n";

  class Schemas {
   public:
    Schemas() {
      const Status status = scene::register_types(registry_);
      require(is_ok(status), "register simulation types");
    }
    ~Schemas() {
      for (config::Document* document : documents_) config::destroy_document(document);
    }

    // Validate `yaml` against `type`'s schema. An empty `refused_path` expects acceptance;
    // otherwise validation must fail with that text in the error path.
    void check(const char* type, const std::string& yaml, const std::string& refused_path = {}) {
      RegisteredType registered{};
      require(is_ok(registry_.find(type, registered)), std::string("unknown type ") + type);
      config::Document* tree = nullptr;
      config::Error error{};
      Status status = config::parse_yaml_tree(param_string(yaml), tree, error);
      require(is_ok(status), std::string(type) + ": YAML does not parse: " + error.message);
      documents_.push_back(tree);
      config::Document* normalized = nullptr;
      status =
          config::normalize_params(*registered.schema, config::params(*tree), normalized, error);
      if (is_ok(status)) documents_.push_back(normalized);
      const std::string where = std::string(type) + " " + refused_path + ":\n" + yaml;
      if (refused_path.empty()) {
        require(is_ok(status),
                where + "accepted value refused at " + error.path + ": " + error.message);
        return;
      }
      require(!is_ok(status), where + "refused value accepted");
      require(std::string(error.path).find(refused_path) != std::string::npos,
              where + "refused at " + error.path + ": " + error.message);
    }

   private:
    Registry registry_;
    std::vector<config::Document*> documents_;
  };

  std::string with(const char* common, const std::string& line) {
    return std::string(common) + line + "\n";
  }
}  // namespace

int main() {
  try {
    Schemas schemas;

    // Receiver effects: positive gains.
    schemas.check("curf.simulation.receiver.gain", "gain: 0", "gain");
    schemas.check("curf.simulation.receiver.gain", "gain: 0.5");
    schemas.check("curf.simulation.receiver.iq_imbalance", "gain_i: 0", "gain_i");
    schemas.check("curf.simulation.receiver.iq_imbalance", "gain_q: 0", "gain_q");
    schemas.check("curf.simulation.receiver.iq_imbalance", "gain_i: 1.1\ngain_q: 0.9");
    schemas.check("curf.simulation.receiver.thermal_noise",
                  "noise: {mode: hardware, noise_bandwidth_hz: 0}",
                  "noise_bandwidth_hz");
    schemas.check("curf.simulation.receiver.thermal_noise",
                  "noise: {mode: hardware, noise_bandwidth_hz: 1.0e6}");

    // Analytic antenna widths.
    schemas.check("curf.simulation.antenna.analytic",
                  "family: gaussian\naz_beamwidth_rad: 0\nel_beamwidth_rad: 0.1",
                  "az_beamwidth_rad");
    schemas.check("curf.simulation.antenna.analytic",
                  "family: sinc\naz_null_rad: 0.1\nel_null_rad: 0",
                  "el_null_rad");
    schemas.check("curf.simulation.antenna.analytic",
                  "family: gaussian\naz_beamwidth_rad: 0.1\nel_beamwidth_rad: 0.1");

    // Analytic tracks and oscillation periods.
    const std::string serpentine =
        "kind: serpentine\nposition_m: [0, 0, 0]\nlateral_amplitude_m: 1\n";
    schemas.check("curf.simulation.platform.track",
                  serpentine + "speed_m_s: 0\nwavelength_m: 10",
                  "speed_m_s");
    schemas.check("curf.simulation.platform.track",
                  serpentine + "speed_m_s: 5\nwavelength_m: 0",
                  "wavelength_m");
    schemas.check("curf.simulation.platform.track", serpentine + "speed_m_s: 5\nwavelength_m: 10");
    schemas.check("curf.simulation.platform.oscillation",
                  "heave: [{amplitude_m: 1, period_s: 0}]",
                  "period_s");
    schemas.check("curf.simulation.platform.oscillation", "heave: [{amplitude_m: 1, period_s: 8}]");

    // Timeline: carrier range, waveform ID, positive sampling axes, bistatic only in fast time.
    schemas.check("curf.simulation.timeline", kFastCommon);
    for (const char* common : {kFastCommon, kFdCommon}) {
      const std::string base = common;
      const auto replaced = [&](const std::string& key, const std::string& value) {
        std::string yaml = base;
        const std::size_t begin = yaml.find(key + ":");
        require(begin != std::string::npos, "timeline fixture lacks " + key);
        const std::size_t end = yaml.find('\n', begin);
        yaml.replace(begin, end - begin, key + ": " + value);
        return yaml;
      };
      schemas.check("curf.simulation.timeline", replaced("carrier_hz", "0"), "carrier_hz");
      schemas.check("curf.simulation.timeline", replaced("carrier_hz", "2.0e12"), "carrier_hz");
      schemas.check("curf.simulation.timeline", replaced("carrier_hz", "1.0e12"));
      schemas.check("curf.simulation.timeline", replaced("axis_step", "0"), "axis_step");
      schemas.check("curf.simulation.timeline", with(common, "waveform_id: 1"), "waveform_id");
      schemas.check("curf.simulation.timeline", with(common, "waveform_id: 0"));
    }
    {
      std::string yaml = kFdCommon;
      yaml.replace(yaml.find("axis0: 9.9e9"), 12, "axis0: 0");
      schemas.check("curf.simulation.timeline", yaml, "axis0");
    }
    schemas.check("curf.simulation.timeline", with(kFastCommon, "geometry: bistatic"));
    schemas.check("curf.simulation.timeline", with(kFdCommon, "geometry: bistatic"), "geometry");

    // Waveforms: positive durations and rates, the Gaussian support limit.
    schemas.check("curf.simulation.waveform.pulsed",
                  "family: stepped_fm\nsample_rate_hz: 0\nnum_steps: 4\nstep_duration_s: 1.0e-6\n"
                  "frequency_step_hz: 1.0e5",
                  "sample_rate_hz");
    schemas.check("curf.simulation.waveform.pulsed",
                  "family: stepped_fm\nsample_rate_hz: 1.0e7\nnum_steps: 4\nstep_duration_s: 0\n"
                  "frequency_step_hz: 1.0e5",
                  "step_duration_s");
    schemas.check("curf.simulation.waveform.pulsed",
                  "family: gaussian\nsigma: 1.0e-6\nsupport_sigma: 9",
                  "support_sigma");
    schemas.check("curf.simulation.waveform.pulsed",
                  "family: gaussian\nsigma: 1.0e-6\nsupport_sigma: 8");
    schemas.check("curf.simulation.waveform.fmcw",
                  "sweep: up\nslope_hz_per_s: 3.0e12\nramp_duration_s: 0",
                  "ramp_duration_s");
    schemas.check("curf.simulation.waveform.fmcw",
                  "sweep: up\nslope_hz_per_s: 3.0e12\nramp_duration_s: 2.0e-5");

    // Point scene and forward scatter.
    schemas.check("curf.simulation.scene.points", "target_capacity: -1", "target_capacity");
    schemas.check("curf.simulation.scene.points", "target_capacity: 0");
    const std::string target = "targets: [{position_m: [0, 0, 0], rcs_sqm: 1, ";
    schemas.check("curf.simulation.scene.points", target + "id: -1}]", "id");
    schemas.check("curf.simulation.scene.points",
                  target + "kinematics_entity: 0}]",
                  "kinematics_entity");
    schemas.check("curf.simulation.scene.points",
                  target + "fluctuation_model: swerling_5}]",
                  "fluctuation_model");
    schemas.check("curf.simulation.scene.points", target + "fluctuation_model: swerling_4}]");
    schemas.check("curf.simulation.rcs.forward_scatter",
                  "targets: [{id: 1, silhouette_area_m2: 0}]",
                  "silhouette_area_m2");
    schemas.check("curf.simulation.rcs.forward_scatter",
                  "targets: [{id: 1, silhouette_area_m2: 2}]");

    std::printf("schema bounds ok\n");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
