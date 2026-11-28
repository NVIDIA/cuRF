// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The schedule stage's transmit position per ramp with several transmit antennas.
 *
 * One pipeline (dechirped timeline, FMCW waveform, a moving and turned platform, an array
 * with three transmit antennas, the schedule stage) is composed from YAML with the built
 * simulation plug-in, and the published PulseBlock rows are compared with values computed
 * here from the YAML's numbers.
 *
 * - offsets: TxPos of every transmission is position + velocity * TxTime + R(attitude) *
 *   offset[tx_config_id], and tx_config_id is tx_sequence[(ramp - first_ramp_id) mod 3]. The
 *   second block looks back two ramps, so its rows include ramps of earlier windows. Each
 *   block carries the antenna offsets as its tx_antennas table.
 * - refusals: a sequence naming an antenna the array lacks, and an array antenna that the
 *   sequence never uses, fail before the first block.
 *
 * Usage: curf_schedule_antennas_test offsets|refusals SIMULATION_PLUGIN
 */
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <curf/simulation/data.hpp>
#include <curf/simulator/runtime/composer.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <string>
#include <thread>
#include <vector>

namespace {
  using namespace curf;
  using Vector = std::array<double, 3>;

  int failures = 0;

  void check(bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }

  // The numbers the YAML below is written from.
  constexpr Vector kPosition{120.0, -45.0, 30.0};
  constexpr Vector kVelocity{35.0, 12.0, -2.0};
  // Body-to-scene rotation of 0.7 rad about (1, 2, 3) / sqrt(14), as [w, x, y, z].
  const double kHalf = 0.35, kAxis = 1 / std::sqrt(14.0);
  const std::array<double, 4> kAttitude{std::cos(kHalf),
                                        std::sin(kHalf) * kAxis,
                                        2 * std::sin(kHalf) * kAxis,
                                        3 * std::sin(kHalf) * kAxis};
  constexpr std::array<Vector, 3> kOffsets{
      {{0.02, -0.01, 0.0}, {0.5, 0.25, -0.125}, {-0.03, 0.02, 0.01}}};
  constexpr std::array<std::uint32_t, 3> kSequence{0, 2, 1};
  constexpr std::int64_t kFirstRamp = 5;
  constexpr int kRamps = 6;
  constexpr double kInterval = 5.0e-5;

  std::string number(double value) {
    char text[40];
    std::snprintf(text, sizeof text, "%.17g", value);
    return text;
  }

  std::string list(const double* values, std::size_t count) {
    std::string out = "[";
    for (std::size_t i = 0; i < count; ++i) out += (i ? ", " : "") + number(values[i]);
    return out + "]";
  }

  // The pipeline; `sequence` is the fmcw.tx_sequence line (empty: the default).
  std::string pipeline(const std::string& sequence) {
    std::string offsets = "[";
    for (std::size_t antenna = 0; antenna < kOffsets.size(); ++antenna)
      offsets += (antenna ? ", " : "") + list(kOffsets[antenna].data(), 3);
    offsets += "]";
    const std::string blocks_common =
        "epoch_gps_ns: 1400000000000000000, scenario_id: 202, receiver_id: 7, presence: 0, "
        "scene_version: 3, provenance_hash: 4660}\n";
    return "curf: {schema: 1}\n"
           "models:\n"
           "  timeline:\n"
           "    type: curf.simulation.timeline\n"
           "    params:\n"
           "      domain: dechirped\n"
           "      collection_id: 7\n"
           "      first_window: " +
           std::to_string(kFirstRamp) +
           "\n"
           "      epoch_gps_ns: 1400000000000000000\n"
           "      carrier_hz: 77.0e9\n"
           "      peak_power_w: 1.0\n"
           "      receiver_id: 7\n"
           "      transmitter_id: 7\n"
           "      tx_phase_ref_id: 1\n"
           "      rx_phase_ref_id: 1\n"
           "      sample_count: 64\n"
           "      axis0: 1.0e-6\n"
           "      axis_step: 2.5e-7\n"
           "      fmcw:\n"
           "        first_ramp_id: " +
           std::to_string(kFirstRamp) +
           "\n"
           "        ramp_count: " +
           std::to_string(kRamps) +
           "\n"
           "        interval_s: " +
           number(kInterval) +
           "\n"
           "        history_ramps: 2\n" +
           (sequence.empty() ? "" : "        tx_sequence: " + sequence + "\n") +
           "    models: {waveform: waveform}\n"
           "  waveform:\n"
           "    type: curf.simulation.waveform.fmcw\n"
           "    params: {sweep: up, slope_hz_per_s: 3.0e12, ramp_duration_s: 2.0e-5}\n"
           "  platform:\n"
           "    type: curf.simulation.platform.linear\n"
           "    params:\n"
           "      entity_id: 1\n"
           "      reference_epoch_gps_ns: 1400000000000000000\n"
           "      position_m: " +
           list(kPosition.data(), 3) +
           "\n"
           "      velocity_m_s: " +
           list(kVelocity.data(), 3) +
           "\n"
           "      attitude: " +
           list(kAttitude.data(), 4) +
           "\n"
           "  array:\n"
           "    type: curf.simulation.scene.array\n"
           "    params:\n"
           "      rx_offsets_body_m: [[0, 0, 0], [0, 0.002, 0]]\n"
           "      tx_offsets_body_m: " +
           offsets +
           "\n"
           "stages:\n"
           "  schedule:\n"
           "    type: curf.simulation.stage.schedule\n"
           "    models: {timeline: timeline, platform: platform, array: array}\n"
           "flows: []\n"
           "execution:\n"
           "  run_id: 101\n"
           "  devices: [0]\n"
           "  stream_capacity: 1\n"
           "  device_budget_bytes: 268435456\n"
           "  pinned_budget_bytes: 33554432\n"
           "  host_budget_bytes: 33554432\n"
           "  work_limits: {max_carriers: 4096, max_paths: 4096, max_bytes: 8388608}\n"
           "  rng: ['0x672fd13a5ac2114f', '0x08bb6c7399fc3bfd']\n"
           "  truth_enabled: false\n"
           "  blocks_in_flight: 1\n"
           "  cuda_graphs: false\n"
           "  outputs: [schedule.pulse]\n"
           "  blocks:\n"
           "  - {block_index: 0, window_begin: 5, window_count: 2, " +
           blocks_common + "  - {block_index: 1, window_begin: 7, window_count: 4, " +
           blocks_common;
  }

  ParamString view(const std::string& text) { return {text.data(), text.size()}; }

  // Rotate a body vector into scene axes with the unit quaternion [w, x, y, z]:
  // v + 2 w (u x v) + 2 u x (u x v).
  Vector rotate(const std::array<double, 4>& q, const Vector& v) {
    const Vector u{q[1], q[2], q[3]};
    const auto cross = [](const Vector& a, const Vector& b) {
      return Vector{a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0]};
    };
    const Vector first = cross(u, v), second = cross(u, first);
    return {v[0] + 2 * (q[0] * first[0] + second[0]),
            v[1] + 2 * (q[0] * first[1] + second[1]),
            v[2] + 2 * (q[0] * first[2] + second[2])};
  }

  // The run identity of the pipeline's blocks with an ideal clock and phase reference.
  constexpr char kRunContext[] =
      "curf_run_context: {schema: 1}\nrun_id: 101\ndevice: 0\nscenario_id: 202\n"
      "scene_version: 3\n"
      "frame: {crs: '', reference_anchor: [0, 0, 0], recenter_origin: [0, 0, 0]}\n"
      "clocks: [{id: 1, origin_gps_ns: 1400000000000000000}]\n"
      "phases: [{id: 1, clock_id: 1, origin_gps_ns: 1400000000000000000, phase_cycles: 0}]\n";

  // Load the plug-in, configure and prepare with `context`; on failure
  // `message` holds the status and error text.
  bool prepared(Composition& composition,
                RunContextOwner& context,
                const std::string& plugin,
                const std::string& yaml,
                std::string& message) {
    config::Error error{};
    Status status = RunContextOwner::from_yaml(view(kRunContext), context, error);
    if (is_ok(status)) status = composition.load_plugin({plugin.c_str()}, error);
    if (is_ok(status)) status = composition.configure_yaml(view(yaml), nullptr, 0, error);
    RunContext run{};
    if (is_ok(status)) status = context.context(run);
    if (is_ok(status)) status = composition.prepare(run, context.owner(), error);
    message = std::string(error.path) + " " + error.message + " " +
              (status.message ? status.message : "");
    return is_ok(status);
  }

  void offsets(const std::string& plugin) {
    // Declared before the composition, so the context outlives it.
    RunContextOwner context;
    Composition composition;
    std::string message;
    const bool ready = prepared(composition, context, plugin, pipeline("[0, 2, 1]"), message);
    check(ready, "prepare: " + message);
    if (failures) return;
    check(composition.block_count() == 2, "two blocks");

    // Ramps each block must carry: block 0 its two windows, block 1 its four
    // windows and the two ramps before them.
    const std::array<std::array<int, 2>, 2> ramp_spans{{{0, 2}, {0, 6}}};
    for (std::size_t index = 0; index < 2 && !failures; ++index) {
      BlockHeader header{};
      check(is_ok(composition.block_at(index, header)), "block header");
      StepResult result = composition.step(header);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
      while (result.state != StepState::completed && result.state != StepState::failed &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        result = result.state == StepState::back_pressure ? composition.step(header)
                                                          : composition.poll();
      }
      check(
          result.state == StepState::completed,
          std::string("block completes: ") + (result.status.message ? result.status.message : ""));
      if (failures) return;

      OutputLease lease;
      const std::string stage = "schedule", port = "pulse";
      check(is_ok(composition.output(view(stage), view(port), lease)), "pulse output");
      if (failures) return;
      const PulseBlock& pulse = *static_cast<const PulseBlock*>(lease.view().data);
      const int first = ramp_spans[index][0], rows = ramp_spans[index][1] - first;
      check(pulse.tx.count == rows, "transmission rows of block " + std::to_string(index));
      if (failures) return;

      // The transmit antenna table: one TxAntennaInfo row per configured antenna.
      const bool table = pulse.tx_antennas.data && pulse.tx_antennas.rank == 2 &&
                         pulse.tx_antennas.shape[0] == std::int64_t{kOffsets.size()} &&
                         pulse.tx_antennas.shape[1] == std::int64_t{sizeof(TxAntennaInfo)};
      check(table, "tx_antennas is [3, sizeof(TxAntennaInfo)]");
      if (failures) return;
      for (std::size_t antenna = 0; antenna < kOffsets.size(); ++antenna) {
        TxAntennaInfo info{};
        std::memcpy(&info,
                    static_cast<const std::byte*>(pulse.tx_antennas.data) + antenna * sizeof(info),
                    sizeof(info));
        for (std::size_t axis = 0; axis < 3; ++axis)
          check(info.phase_center_body[axis] == kOffsets[antenna][axis],
                "tx_antennas row " + std::to_string(antenna) + " is the configured offset");
      }

      const auto* ids = static_cast<const std::int64_t*>(pulse.tx.transmission_id.data);
      const auto* antennas = static_cast<const std::uint32_t*>(pulse.tx.tx_config_id.data);
      const auto* times = static_cast<const double*>(pulse.tx.TxTime.data);
      const auto* positions = static_cast<const double*>(pulse.tx.TxPos.data);
      for (int row = 0; row < rows; ++row) {
        const int ramp = first + row;
        const std::string name =
            "block " + std::to_string(index) + " row " + std::to_string(row) + ": ";
        check(ids[row] == kFirstRamp + ramp, name + "ramp ID");
        const std::uint32_t antenna = kSequence[static_cast<std::size_t>(ramp) % 3];
        check(antennas[row] == antenna, name + "tx_config_id follows tx_sequence");
        // Ramp timing does not depend on the antenna.
        check(std::abs(times[row] - ramp * kInterval) < 1e-15, name + "ramp start time");
        const Vector lever = rotate(kAttitude, kOffsets[antenna]);
        for (std::size_t axis = 0; axis < 3; ++axis) {
          const double expected =
              kPosition[axis] + kVelocity[axis] * (ramp * kInterval) + lever[axis];
          check(std::abs(positions[3 * row + axis] - expected) < 1e-12,
                name + "TxPos axis " + std::to_string(axis) + " is " +
                    number(positions[3 * row + axis]) + ", want " + number(expected));
        }
      }
    }
    check(is_ok(composition.drain()), "drain");
    check(is_ok(context.drain()), "run context drain");
  }

  void refusals(const std::string& plugin) {
    const struct {
      const char* name;
      const char* sequence;
      const char* message;
    } cases[] = {
        {"antenna index beyond the array", "[0, 1, 3]", "the schedule's array does not have"},
        {"antenna that never transmits", "[0, 1]", "fmcw.tx_sequence never uses"},
        {"default sequence with three antennas", "", "fmcw.tx_sequence never uses"},
    };
    for (const auto& refusal : cases) {
      RunContextOwner context;
      Composition composition;
      std::string message;
      const bool ready =
          prepared(composition, context, plugin, pipeline(refusal.sequence), message);
      check(!ready, std::string(refusal.name) + ": refused");
      check(message.find(refusal.message) != std::string::npos,
            std::string(refusal.name) + ": message '" + message + "'");
    }
  }
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s offsets|refusals SIMULATION_PLUGIN\n", argv[0]);
    return 2;
  }
  const std::string mode = argv[1];
  if (mode == "offsets")
    offsets(argv[2]);
  else if (mode == "refusals")
    refusals(argv[2]);
  else
    return 2;
  if (!failures) std::printf("ok\n");
  return failures ? 1 : 0;
}
