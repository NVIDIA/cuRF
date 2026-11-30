// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Repository examples against curf::Simulator through the example-comparison harness
 * (example.hpp).
 *
 * Each check is one CTest (simulator.<unit>.<check>), selected by its name on the command line:
 * - example.pd_ideal: examples/simulation/scenarios/pulse-doppler/receiver-hardware/ideal.yaml (an
 * X-band pulse-Doppler radar, LFM pulses, isotropic antennas, thermal noise, a static platform and
 *   two constant-velocity point targets) expanded and reduced to its simulation stages,
 *   against the Simulator configured for the same radar with the targets on two knots each
 *   (their positions at the epoch and 10 ms later, with their velocities). The comparison
 *   must hold and prints which criterion did. Negative controls: one IQ value of the
 *   Simulator's dwell moved by 2e-6 of the peak, a noise power one ulp away, a dwell start 1 ns
 *   later, one pulse time one ulp away and another shape of the same size are reported; one IQ
 *   value moved by 0.5e-6 of the peak is accepted under the tolerance.
 * - example.pipeline_file: the harness's pipeline-file route on
 *   tests/simulator/reference_pd.yaml (the Simulator's own reference pipeline) against the
 *   Simulator configured as simtest::Base: byte equality.
 */
#include "example.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <map>

namespace {
  using namespace simtest;

  // examples/simulation/scenarios/pulse-doppler/receiver-hardware/ideal.yaml as a typed
  // configuration, with storage for its spans.
  struct Ideal {
    std::vector<double> times{0.0, 0.01};
    std::vector<std::array<double, 3>> near_position{{300.0, 0.0, 0.0}, {300.15, 0.0, 0.0}},
        near_velocity{{15.0, 0.0, 0.0}, {15.0, 0.0, 0.0}},
        far_position{{5000.0, 0.0, 0.0}, {4999.7, 0.0, 0.0}},
        far_velocity{{-30.0, 0.0, 0.0}, {-30.0, 0.0, 0.0}};
    std::vector<sim::TargetTrajectory> targets;

    Ideal() {
      sim::TargetTrajectory near;
      near.id = 1;
      near.rcs_sqm = 100.0;
      near.position_m = near_position;
      near.velocity_m_s = near_velocity;
      sim::TargetTrajectory far;
      far.id = 2;
      far.rcs_sqm = 1.0;
      far.position_m = far_position;
      far.velocity_m_s = far_velocity;
      targets = {near, far};
    }
    Ideal(const Ideal&) = delete;
    Ideal& operator=(const Ideal&) = delete;

    // radar: carrier, power, timing, LFM waveform, isotropic antennas of gain 1000, thermal
    // noise (290 K, noise factor 2); platform at rest at the origin (no trajectory).
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.timing.prf_hz = 10000.0;
      value.timing.pulses = 64;
      value.timing.samples = 1024;
      value.timing.sample_rate_hz = 2.0e7;
      value.waveform.carrier_hz = 9.5e9;
      value.waveform.peak_power_w = 1000.0;
      value.waveform.family = sim::WaveformFamily::lfm;
      value.waveform.duration_s = 1.0e-6;
      value.waveform.bandwidth_hz = 1.0e7;
      value.antenna.transmit.power_gain = 1000.0;
      value.antenna.receive.power_gain = 1000.0;
      value.receiver.noise = sim::Noise{.temperature_k = 290.0, .noise_factor = 2.0};
      value.epoch = Epoch{kEpoch};
      return value;
    }
    sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, targets}; }
  };

  // `dwell` with IQ component `i` (interleaved real and imaginary floats) moved by `delta`.
  Dwell moved(Dwell dwell, std::size_t i, double delta) {
    float value = 0;
    std::memcpy(&value, dwell.iq.data() + i * sizeof(float), sizeof(float));
    value = static_cast<float>(double(value) + delta);
    std::memcpy(dwell.iq.data() + i * sizeof(float), &value, sizeof(float));
    return dwell;
  }

  // The real component's index of the example's largest |IQ| sample.
  std::size_t peak_index(const Dwell& dwell) {
    const std::vector<float> values = components(dwell);
    std::size_t best = 0;
    double peak = -1;
    for (std::size_t i = 0; i + 1 < values.size(); i += 2) {
      const double magnitude = std::hypot(double(values[i]), double(values[i + 1]));
      if (magnitude > peak) {
        peak = magnitude;
        best = i;
      }
    }
    return best;
  }

  void pd_ideal() {
    const Example example = example_from_scenario(
        "examples/simulation/scenarios/pulse-doppler/receiver-hardware/ideal.yaml");
    std::string dropped, ignored;
    for (const std::string& stage : example.dropped) dropped += " " + stage;
    for (const std::string& key : example.ignored) ignored += " " + key;
    std::printf("dropped stages:%s; ignored keys:%s\n", dropped.c_str(), ignored.c_str());
    const Dwell reference = run_example(example);
    const Ideal ideal;
    const Dwell typed = run_simulator(ideal.config(), [&](Simulator& simulator) {
      ok(simulator.update_targets(ideal.update()), simulator, "update_targets");
    });
    signal_present(typed, "the Simulator's dwell");
    const Comparison comparison = compare(typed, reference);
    require_agreement(comparison, "ideal.yaml against the Simulator");

    // Negative controls.
    const std::size_t index = peak_index(reference);
    const double peak = comparison.peak;
    const Comparison beyond = compare(moved(typed, index, 2e-6 * peak), reference);
    require(beyond.agreement == Agreement::none,
            "an IQ value moved by 2e-6 of the peak was accepted");
    std::printf("control, an IQ value moved by 2e-6 of the peak: %s\n", beyond.detail.c_str());
    Dwell noise = typed;
    noise.noise_power = std::nextafter(noise.noise_power, 2 * noise.noise_power + 1);
    const Comparison ulp = compare(noise, reference);
    require(ulp.agreement == Agreement::none, "a noise power one ulp away was accepted");
    std::printf("control, a noise power one ulp away: %s\n", ulp.detail.c_str());
    Dwell late = typed;
    late.start.gps_ns += 1;
    const Comparison start = compare(late, reference);
    require(start.agreement == Agreement::none, "a dwell start 1 ns later was accepted");
    std::printf("control, a dwell start 1 ns later: %s\n", start.detail.c_str());
    Dwell shifted = typed;
    shifted.pulse_times_s[1] = std::nextafter(shifted.pulse_times_s[1], 1.0);
    const Comparison time = compare(shifted, reference);
    require(time.agreement == Agreement::none, "a pulse time one ulp away was accepted");
    std::printf("control, a pulse time one ulp away: %s\n", time.detail.c_str());
    Dwell reshaped = typed;
    reshaped.pulses /= 2;
    reshaped.samples *= 2;
    const Comparison shape = compare(reshaped, reference);
    require(shape.agreement == Agreement::none, "another shape of the same size was accepted");
    std::printf("control, another shape of the same size: %s\n", shape.detail.c_str());
    const Dwell within = moved(typed, index, 0.5e-6 * peak);
    require(within.iq != typed.iq && compare(within, reference).agreement == Agreement::tolerance,
            "an IQ value moved by 0.5e-6 of the peak was not accepted under the tolerance");
    std::printf("control, an IQ value moved by 0.5e-6 of the peak: %s\n",
                agreement_name(Agreement::tolerance));
  }

  void pipeline_file() {
    const Example example = example_from_pipeline("tests/simulator/reference_pd.yaml");
    require(example.dropped.empty(), "the reference pipeline has stages beyond the simulation");
    const Dwell reference = run_example(example);
    const Base base;
    const Dwell typed = run_simulator(base.config(), [&](Simulator& simulator) {
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    });
    const Comparison comparison = compare(typed, reference);
    require_agreement(comparison, "reference_pd.yaml against the Simulator");
    require(comparison.agreement == Agreement::bytes,
            "the Simulator's own reference pipeline differs from it in bytes");
  }

  const std::map<std::string, std::function<void()>> kChecks{
      {"example.pd_ideal", pd_ideal},
      {"example.pipeline_file", pipeline_file}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }
