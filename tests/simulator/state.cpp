// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator capacities, refusals, failures, outputs and the absence of YAML work.
 *
 * Each check is one CTest (simulator.<unit>.<check>), selected by its name on the command line:
 * - capacity.growth: updates beyond max_targets and max_knots raise the capacities to the
 *   larger of the need and twice the old value, each dwell equal to the reference configured
 *   with those capacities and carrying the targets' signal: targets beyond both capacities at
 *   the first dwell; after a dwell, targets beyond max_targets (no slot at setup), target
 *   knots beyond max_knots (no platform trajectory, max_knots 2, then five knots) and platform
 *   knots beyond max_knots (ten knots over eight); each rebuilt because a scene capacity was
 *   raised (route and reason from the test record); 300 targets exceed the composer's default
 *   model and slot limits, rebuild for the raised capacity and lift the mean sample power above
 *   kSignalFactor times the noise power.
 * - refusal.coverage: knots that do not cover the dwell are refused with nothing changed; a
 *   later covering update runs and equals the reference. Then knots placed at the instants
 *   next_dwell() reports are accepted, and one nanosecond short at either end refused with
 *   nothing changed, for PRF 3000 Hz (a PRI of no whole nanoseconds), history pulses, jitter,
 *   and a staggered PRI of no whole nanoseconds with jitter, over two dwells; jitter with
 *   history pulses is refused naming both fields.
 * - refusal.unsupported: two monostatic platforms and a lone transmitter return
 *   invalid_argument naming platforms[0].role, the FMCW waveform family and device index 1
 *   return not_supported from setup; values outside their range return invalid_argument naming
 *   the field; the direct path without a receive array or with a receive element on the
 *   transmit offset is refused at "advanced.synthesis.direct_path" and runs with them apart;
 *   calls before setup are refused; a rule between parts and a rule only the pipeline knows
 *   are refused by execute(), which leaves the Simulator usable (the next dwell equals the
 *   reference).
 * - output.storage: storage switched between dwells (library, caller device, caller pageable
 *   host, library) gives the dwells of library storage, and the last dwell stays where it was
 *   when the storage changes; pinned and managed caller storage; repeated host_output returns
 *   one copy; misaligned storage and memory of another kind are refused; storage that is too
 *   small (device or host) is refused before running and leaves the last dwell; a rebuild
 *   that enlarges the dwell grows the library buffer (equal to the reference).
 * - state.broken: a failure the pipeline reports while running (knots that end inside the dwell,
 *   with the Simulator's own coverage check skipped by the test probe) leaves the Simulator
 *   broken: later calls return the same status (static message) and detail until setup()
 *   succeeds again; a broken object is destroyed cleanly.
 * - state.midway: a failure injected into the gather of the second block (test probe): no part
 *   of the dwell is exposed by any output call.
 * - state.prepare: a device budget the pipeline does not fit is refused at setup() (the object
 *   stays empty) and at execute() after an update (the last dwell stays valid), again by the
 *   next execute() while the update is pending; a later update that fits rebuilds and equals
 *   the reference.
 * - state.setup: setup() refused by a range check or at prepare leaves a working object
 *   working (the next dwells equal the reference); a refused setup() leaves a broken object
 *   broken, a valid one recovers it.
 * - state.reentrancy: reading and mutating calls that overlap a running execute() return
 *   work_limit (at least one of each in each of the two dwells; update_antenna() among the
 *   mutating calls, last_dwell() among the reading calls, from the executing thread and from
 *   another one) and change nothing (the dwells equal
 *   a run without them).
 * - state.concurrent: two Simulators on two threads give the dwells each gives alone.
 * - state.device: every call leaves the caller's current CUDA device as it found it.
 * - state.move: a moved-to Simulator continues the dwells; the moved-from one is empty and
 *   can be set up again.
 * - yaml.none: setup, updates, execute (built and in place, a beam and a receiver gain among
 *   the in-place updates, an antenna update rebuilt) and the outputs make no call into the
 *   YAML reader.
 * - state.pending_error: a non-sticky CUDA error the caller left pending does not turn a budget
 *   refusal at setup() or at a rebuild in execute() into a runtime failure, and
 *   set_output_storage() leaves it pending.
 * - state.late_writes: after an injected mid-dwell failure, nothing writes into the caller's
 *   storage once execute() has returned.
 * - state.move_broken: moving a broken Simulator moves its failure (the moved-from one is
 *   empty); assigning a working one onto a broken one gives the working dwells; assigning a
 *   broken one onto a working one breaks it, and setup() recovers it.
 * - refusal.identity: collection_id INT64_MAX refused at setup(); the dwell after INT64_MAX - 1
 *   refused at execute() with the object usable.
 * - refusal.updates: the interpolation bound (targets and platform), a non-finite slerp rate
 *   and forward-scatter targets sharing an ID are refused by the update calls; plain targets
 *   may share an ID, with one warning naming the repeat at the dwell that applies them and none
 *   at the next dwell with the same targets.
 * - refusal.mode: pulse-Doppler in the time domain is the default; FMCW without its ramp is
 *   refused at "ramp.duration_s" (invalid_argument), SAR in the frequency domain without a
 *   frequency step at "sar.frequency_step_hz" (invalid_argument), the frequency domain outside
 *   SAR at "domain" (invalid_argument), unknown enumerators with invalid_argument, and the FMCW
 *   waveform family with a message that points to the mode; the Simulator keeps working. SAR in
 *   the frequency domain has the pulse timing of the time domain; the dwell rules refuse a mode
 *   that is no enumerator, and the re-arm rule reports FMCW and SAR in the frequency domain
 *   but not a receiver phase error.
 * - refusal.plausibility: setup() runs the scenario's plausibility checks on its own build only:
 *   a carrier below 1 MHz, a receive window past the next pulse (the fixed PRF, or the shortest
 *   staggered interval without the history-pulse hint) and a plain target's echo outside the
 *   window warn, naming typed fields; a window gated to the PRI does not; a plain target moving
 *   with its platform is refused at "targets.plain[0]"; knot platforms and trajectory targets
 *   (placeholders in the build) do not warn; an update that execute() applies does not warn.
 * - refusal.capacity: capacity.max_pulses and capacity.max_chips resolve 0 to the configured
 *   pulse count and code length (0 for a family without chips, whatever is given); values
 *   below them or beyond what the timeline and the family allow are refused by setup() with
 *   invalid_argument at their path, and change nothing; the bounds themselves are accepted.
 *   A configuration with both set runs the same dwells, byte for byte, as one without, and
 *   its pipeline tree differs only by the waveform's chip_capacity.
 */
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <curf/simulator/config/schema.hpp>
#include <functional>
#include <map>
#include <thread>

#include "internal.hpp"
#include "support.hpp"

namespace {
  using namespace simtest;

  namespace detail = curf::simulator_detail;

  // What the process writes to stderr, where the SDK logs, until text(); text() repeats it on
  // the real stderr.
  class StderrCapture {
    std::FILE* file_ = std::tmpfile();
    int saved_ = -1;

   public:
    StderrCapture() {
      require(file_ != nullptr, "stderr capture file");
      std::fflush(stderr);
      saved_ = dup(2);
      require(saved_ >= 0 && dup2(fileno(file_), 2) >= 0, "stderr capture redirection");
    }
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;
    ~StderrCapture() {
      (void)text();
      std::fclose(file_);
    }
    std::string text() {
      if (saved_ < 0) return {};
      std::fflush(stderr);
      dup2(saved_, 2);
      close(saved_);
      saved_ = -1;
      std::string out;
      std::rewind(file_);
      char buffer[512];
      for (std::size_t n; (n = std::fread(buffer, 1, sizeof(buffer), file_)) > 0;)
        out.append(buffer, n);
      std::fputs(out.c_str(), stderr);
      return out;
    }
  };

  std::size_t shared_id_warnings(const std::string& text) {
    std::size_t count = 0;
    const std::string part = "share their RCS fluctuation draws";
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1))
      ++count;
    return count;
  }

  detail::DwellRecord record_of(const Simulator& simulator) {
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record), "dwell_record");
    return record;
  }

  void probe(Simulator& simulator, const detail::Probe& value) {
    require(detail::set_probe(simulator, value), "set_probe");
  }

  // The last dwell was rebuilt for `reason`.
  void rebuilt_because(const Simulator& simulator,
                       const std::string& reason,
                       const std::string& label) {
    const detail::DwellRecord record = record_of(simulator);
    require(record.route == detail::Route::rebuilt && record.reason == reason,
            label + ": the dwell was not rebuilt because " + reason + " (reason: \"" +
                record.reason + "\")");
  }

  void growth() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.scene.max_targets = 1;
    config.scene.max_knots = 2;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets beyond capacity");
    ok(simulator.execute(), simulator, "execute");
    // The first dwell after setup() is rebuilt for the raised capacities, max(3, 2 * 1) = 3
    // targets and max(5, 2 * 2) = 5 knots (the platform's five knots raised it at setup).
    rebuilt_because(simulator,
                    "a scene capacity was raised",
                    "targets beyond capacity at the first dwell");
    const Dwell grown = typed_dwell(simulator);
    signal_present(grown, "grown capacity");
    same(grown,
         run_reference({{"models.scene.params.target_capacity", "3"},
                        {"models.scene.params.trajectory.knot_capacity", "5"},
                        {"models.platform.params.knot_capacity", "5"}},
                       64,
                       1,
                       256)
             .front(),
         "grown capacity");

    // No target slot at setup: the scene starts empty, and the first targets rebuild it with
    // their count.
    sim::SimulatorConfig empty = base.config();
    empty.scene.max_targets = 0;
    Simulator slotless;
    ok(slotless.setup(empty), slotless, "setup without target slots");
    ok(slotless.execute(), slotless, "a dwell without target slots");
    ok(slotless.update_targets(base.targets()), slotless, "three targets");
    ok(slotless.execute(), slotless, "three targets in three slots");
    rebuilt_because(slotless, "a scene capacity was raised", "three targets after no slot");
    const Dwell slotted = typed_dwell(slotless);
    signal_present(slotted, "three targets after a scene without slots");
    same(
        slotted,
        [&] {
          Overrides edits = identity_overrides(2, 64, kEpoch + 6400000);
          edits.push_back({"models.scene.params.target_capacity", "3"});
          return run_reference(edits, 64, 1, 256).front();
        }(),
        "three targets after a scene without slots");

    // Knots beyond max_knots after setup, from the targets: no platform trajectory and
    // max_knots 2, dwell 0 without targets, then the five-knot targets raise the knot capacity
    // to max(5, 2 * 2) = 5 (a rebuild).
    sim::SimulatorConfig few_knots = base.config();
    few_knots.platforms = {};
    few_knots.scene.max_knots = 2;
    Simulator knotted;
    ok(knotted.setup(few_knots), knotted, "setup with two knots");
    ok(knotted.execute(), knotted, "dwell 0 without targets");
    ok(knotted.update_targets(base.targets()), knotted, "five-knot targets");
    ok(knotted.execute(), knotted, "dwell 1 with five-knot targets");
    rebuilt_because(knotted, "a scene capacity was raised", "five target knots after setup");
    {
      Overrides edits = identity_overrides(2, 64, kEpoch + 6400000);
      edits.push_back({"models.scene.params.trajectory.knot_capacity", "5"});
      edits.push_back({"models.platform", static_platform_yaml()});
      const Dwell dwell = typed_dwell(knotted);
      signal_present(dwell, "target knots beyond max_knots after setup");
      same(dwell,
           run_reference(edits, 64, 1, 256).front(),
           "target knots beyond max_knots after setup");
    }

    // Knots beyond max_knots after setup, from the platform: the base platform's five knots
    // within max_knots 8, then ten knots raise it to max(10, 2 * 8) = 16 (a rebuild).
    std::vector<double> long_times;
    std::vector<std::array<double, 3>> long_positions;
    for (int k = 0; k < 10; ++k) {
      const double t = -0.01 + 0.01 * k;
      long_times.push_back(t);
      long_positions.push_back({5.0 * t, 0.2 * t, 0.0});
    }
    const sim::PlatformTrajectory long_path{{Epoch{kEpoch}, long_times}, long_positions, {}, {}};
    Simulator platform_growth;
    ok(platform_growth.setup(base.config()), platform_growth, "setup with eight knots");
    ok(platform_growth.update_targets(base.targets()), platform_growth, "update_targets");
    ok(platform_growth.execute(), platform_growth, "dwell 0");
    ok(platform_growth.update_platform(long_path), platform_growth, "ten platform knots");
    ok(platform_growth.execute(), platform_growth, "dwell 1 with ten platform knots");
    rebuilt_because(platform_growth, "a scene capacity was raised", "ten platform knots");
    {
      Overrides edits = identity_overrides(2, 64, kEpoch + 6400000);
      edits.push_back({"models.scene.params.trajectory.knot_capacity", "16"});
      edits.push_back({"models.platform", platform_yaml(long_path, 16)});
      const Dwell dwell = typed_dwell(platform_growth);
      signal_present(dwell, "platform knots beyond max_knots after setup");
      same(dwell,
           run_reference(edits, 64, 1, 256).front(),
           "platform knots beyond max_knots after setup");
    }

    // 300 targets: more models than ComposerOptions' default of 256. Rebuilt with 300 slots;
    // the targets' echoes (unit RCS at 300 m to 1.8 km) lift the mean sample power well above
    // the declared noise power.
    const std::vector<double> times{-0.01, 0.03};
    std::vector<std::vector<std::array<double, 3>>> positions(300);
    std::vector<sim::TargetTrajectory> targets(300);
    for (std::size_t i = 0; i < targets.size(); ++i) {
      const double range = 300.0 + 5.0 * static_cast<double>(i);
      positions[i] = {{range, 1.0, 0.0}, {range + 0.4, 1.0, 0.0}};
      targets[i].id = static_cast<std::int64_t>(i) + 1;
      targets[i].position_m = positions[i];
    }
    ok(simulator.update_targets({{Epoch{kEpoch}, times}, targets}), simulator, "300 targets");
    ok(simulator.execute(), simulator, "execute with 300 targets");
    rebuilt_because(simulator, "a scene capacity was raised", "300 targets");
    const Dwell crowded = typed_dwell(simulator);
    std::printf("300 targets: mean sample power %.3g times the noise power\n",
                mean_power(crowded) / crowded.noise_power);
    signal_present(crowded, "300 targets");
  }

  void coverage() {
    Base base;
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    const std::vector<double> late{0.001, 0.03};
    const std::vector<std::array<double, 3>> rows{{600.0, 0.0, 0.0}, {601.0, 0.0, 0.0}};
    sim::TargetTrajectory target;
    target.id = 1;
    target.position_m = rows;
    ok(simulator.update_targets({{Epoch{kEpoch}, late}, {&target, 1}}), simulator, "update");
    Epoch before{};
    double duration_s = 0;
    ok(simulator.next_dwell(before, duration_s), simulator, "next_dwell");
    const Status refused = simulator.execute();
    require(refused.code == StatusCode::invalid_argument &&
                std::string(simulator.last_error().path) == "targets.times",
            "uncovered knots were not refused: " + describe(refused, simulator.last_error()));
    Epoch after{};
    ok(simulator.next_dwell(after, duration_s), simulator, "next_dwell after the refusal");
    require(after.gps_ns == before.gps_ns, "the refusal moved the next dwell");
    // A platform whose knots end too early is refused too.
    const std::vector<double> short_times{-0.01, 0.003};
    const std::vector<std::array<double, 3>> short_rows{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    ok(simulator.update_targets(base.targets()), simulator, "covering targets");
    ok(simulator.update_platform({{Epoch{kEpoch}, short_times}, short_rows, {}, {}}),
       simulator,
       "update_platform");
    require(simulator.execute().code == StatusCode::invalid_argument &&
                std::string(simulator.last_error().path) == "platform.times",
            "uncovered platform knots were not refused");
    ok(simulator.update_platform(base.platforms.front().trajectory), simulator, "platform again");
    ok(simulator.execute(), simulator, "execute after the refusals");
    same(typed_dwell(simulator), run_reference({}, 64, 1, 256).front(), "dwell after refusals");
  }

  void expect(Status status,
              StatusCode code,
              const Simulator& simulator,
              const char* path,
              const std::string& label) {
    require(status.code == code && (!path || std::string(simulator.last_error().path) == path),
            label + ": got code " + std::to_string(static_cast<int>(status.code)) + " " +
                describe(status, simulator.last_error()));
  }

  // The mode and the domain: pulse-Doppler in the time domain is the default and runs; FMCW
  // without a ramp is refused at "ramp.duration_s", SAR in the frequency domain without a frequency
  // step at "sar.frequency_step_hz", the frequency domain at "domain" with invalid_argument outside
  // SAR, values that are no enumerator with invalid_argument, and an FMCW waveform family with
  // not_supported and a message that points to the mode. Each refusal leaves a working Simulator
  // working. The dwell rules refuse a mode and domain they do not implement, and the re-arm rule
  // names what keeps a pipeline from a second dwell.
  void mode_refusals() {
    Base base;
    const sim::SimulatorConfig defaults;
    require(defaults.mode == sim::Mode::pulse_doppler && defaults.domain == sim::SampleDomain::time,
            "the default mode and domain are not pulse-Doppler in the time domain");
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "the first dwell");
    const auto refused = [&](sim::Mode mode,
                             sim::SampleDomain domain,
                             StatusCode code,
                             const char* path,
                             const char* text,
                             const std::string& label) {
      sim::SimulatorConfig config = base.config();
      config.mode = mode;
      config.domain = domain;
      expect(simulator.setup(config), code, simulator, path, label);
      require(std::strstr(simulator.last_error().message, text) != nullptr,
              label + ": the message does not mention '" + text +
                  "': " + simulator.last_error().message);
    };
    refused(sim::Mode::fmcw,
            sim::SampleDomain::time,
            StatusCode::invalid_argument,
            "ramp.duration_s",
            "above 0",
            "fmcw without a ramp");
    refused(sim::Mode::sar,
            sim::SampleDomain::frequency,
            StatusCode::invalid_argument,
            "sar.frequency_step_hz",
            "above 0",
            "sar in the frequency domain without a frequency step");
    refused(sim::Mode::pulse_doppler,
            sim::SampleDomain::frequency,
            StatusCode::invalid_argument,
            "domain",
            "Mode::sar",
            "pulse-Doppler in the frequency domain");
    refused(static_cast<sim::Mode>(7),
            sim::SampleDomain::time,
            StatusCode::invalid_argument,
            "mode",
            "not a mode",
            "an unknown mode");
    refused(sim::Mode::pulse_doppler,
            static_cast<sim::SampleDomain>(9),
            StatusCode::invalid_argument,
            "domain",
            "not a domain",
            "an unknown domain");
    sim::SimulatorConfig fmcw = base.config();
    fmcw.waveform.family = sim::WaveformFamily::fmcw;
    expect(simulator.setup(fmcw), StatusCode::not_supported, simulator, "waveform.family", "fmcw");
    require(std::strstr(simulator.last_error().message, "SimulatorConfig::mode") != nullptr,
            std::string("the FMCW family refusal does not point to the mode: ") +
                simulator.last_error().message);
    sim::Waveform waveform = base.waveform();
    waveform.family = sim::WaveformFamily::fmcw;
    expect(simulator.update_waveform(waveform),
           StatusCode::not_supported,
           simulator,
           "waveform.family",
           "update_waveform fmcw");
    // The refusals left the Simulator working.
    ok(simulator.execute(), simulator, "a dwell after the refusals");
    signal_present(typed_dwell(simulator), "the dwell after the refusals");

    // The dwell rules for a mode they do not implement (a configuration own_config refuses,
    // made here by editing the owned copy).
    detail::ConfigData data;
    config::Error error{};
    require(is_ok(detail::own_config(base.config(), data, error)), "own_config");
    require(detail::rearm_blocker(data) == nullptr, "pulse-Doppler reports a re-arm blocker");
    detail::ConfigData phase = data;
    phase.receiver.value.phase_error = sim::PhaseError{};
    // The phase error follows each dwell's transmission IDs: it re-arms.
    require(detail::rearm_blocker(phase) == nullptr, "a phase error blocks re-arm");
    detail::DwellTiming timing;
    require(is_ok(detail::dwell_timing(data, data.timing, timing)) && timing.step == 64,
            "the pulse-Doppler dwell timing differs");
    detail::ConfigData dechirped = data;
    dechirped.mode = sim::Mode::fmcw;
    require(detail::rearm_blocker(dechirped) != nullptr, "FMCW reports no re-arm blocker");
    // SAR in the frequency domain has the pulse timing and identity rules and cannot re-arm.
    detail::ConfigData frequency = data;
    frequency.mode = sim::Mode::sar;
    frequency.domain = sim::SampleDomain::frequency;
    detail::DwellTiming stepped;
    require(is_ok(detail::dwell_timing(frequency, frequency.timing, stepped)) &&
                stepped.step == timing.step && stepped.end_ns == timing.end_ns,
            "the frequency-domain dwell timing differs from the pulse timing");
    require(detail::rearm_blocker(frequency) != nullptr,
            "SAR in the frequency domain reports no re-arm blocker");
    // A mode that is no enumerator (own_config refuses it) is refused by the dwell rules.
    data.mode = static_cast<sim::Mode>(7);
    require(detail::dwell_timing(data, data.timing, timing).code == StatusCode::not_supported,
            "the dwell timing accepted an unknown mode");
    const char* path = "";
    require(detail::check_identity(data, timing, {Epoch{kEpoch}, 1, 0}, path).code ==
                    StatusCode::not_supported &&
                std::string(path) == "mode",
            "the identity rule accepted an unknown mode");
  }

  void unsupported() {
    Base base;
    Simulator simulator;
    expect(simulator.execute(), StatusCode::invalid_argument, simulator, nullptr, "before setup");
    expect(simulator.update_targets(base.targets()),
           StatusCode::invalid_argument,
           simulator,
           nullptr,
           "update before setup");
    sim::SimulatorConfig config = base.config();
    const std::vector<sim::Platform> two{base.platforms.front(), base.platforms.front()};
    config.platforms = two;
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "platforms[0].role",
           "two monostatic platforms");
    config = base.config();
    std::vector<sim::Platform> transmitter{base.platforms.front()};
    transmitter.front().role = sim::PlatformRole::transmitter;
    config.platforms = transmitter;
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "platforms[0].role",
           "transmitter role");
    config = base.config();
    config.waveform.family = sim::WaveformFamily::fmcw;
    expect(simulator.setup(config),
           StatusCode::not_supported,
           simulator,
           "waveform.family",
           "fmcw");
    config = base.config();
    config.advanced.device_index = 1;
    expect(simulator.setup(config),
           StatusCode::not_supported,
           simulator,
           "advanced.device_index",
           "device 1");
    config = base.config();
    config.timing.prf_hz = -1;
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "timing.prf_hz",
           "prf");
    config = base.config();
    std::vector<std::array<double, 2>> bad_chips = base.chips;
    bad_chips[3] = {0.5, 0.0};
    config.waveform.chips = bad_chips;
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "waveform.chips[3]",
           "chip magnitude");
    config = base.config();
    config.receiver.noise->temperature_k = -1;
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "receiver.noise.temperature_k",
           "temperature");
    // The direct path needs receive elements away from the transmitter: refused without an
    // array, and with a receive element on the transmit offset (synthesis would fail the dwell
    // at run time); accepted with them apart.
    config = base.config();
    config.advanced.synthesis.direct_path = true;
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "advanced.synthesis.direct_path",
           "the direct path without an array");
    const std::vector<std::array<double, 3>> elements{{0.0, 0.01, 0.0}, {0.0, 0.5, 0.0}};
    config.antenna.array = sim::ReceiveArray{elements, std::array<double, 3>{0.0, 0.5, 0.0}};
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "advanced.synthesis.direct_path",
           "the direct path with a receive element on the transmit offset");
    config.antenna.array->tx_offset_body_m = std::array<double, 3>{0.0, 0.25, 0.0};
    ok(simulator.setup(config), simulator, "the direct path with the elements apart");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "a dwell with the direct path");
    ok(simulator.setup(base.config()), simulator, "a valid setup after the refusals");
    sim::Timing timing = base.timing();
    timing.samples = 0;
    expect(simulator.update_timing(timing),
           StatusCode::invalid_argument,
           simulator,
           "timing.samples",
           "zero samples");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "execute after a refused update");
    // A rule between parts is checked by execute(): a phase table needs one phase per pulse.
    sim::Receiver receiver;
    receiver.noise = sim::Noise{};
    receiver.phase_error = sim::PhaseError{};
    receiver.phase_error->mode = sim::PhaseErrorMode::table;
    receiver.phase_error->phase_rad = base.times;
    receiver.phase_error->source_id = "short";
    ok(simulator.update_receiver(receiver), simulator, "a phase table as a pending part");
    expect(simulator.execute(),
           StatusCode::invalid_argument,
           simulator,
           "receiver.phase_error.phase_rad",
           "a phase table of the wrong length");
    // A rule only the pipeline checks (a Barker code beyond its setup byte bound) is a refusal
    // with the pipeline's path, and the Simulator stays usable.
    sim::Waveform barker = base.waveform();
    barker.family = sim::WaveformFamily::barker;
    barker.chip_count = 13;
    barker.maximum_setup_bytes = 1;
    receiver.phase_error.reset();
    ok(simulator.update_receiver(receiver), simulator, "receiver back");
    ok(simulator.update_waveform(barker), simulator, "update_waveform");
    const Status refused = simulator.execute();
    std::printf("pipeline refusal at execute: code %d, %s\n",
                static_cast<int>(refused.code),
                describe(refused, simulator.last_error()).c_str());
    require(!is_ok(refused) && simulator.last_error().path[0] == '$',
            "the pipeline's refusal does not carry its path");
    ok(simulator.update_waveform(base.waveform()), simulator, "waveform back");
    ok(simulator.execute(), simulator, "execute after the pipeline's refusal");
    same(typed_dwell(simulator),
         run_reference(dwell_overrides(1, kEpoch + 6400000, 64), 64, 1, 256).front(),
         "the dwell after the refusals");
  }

  // Two-knot static targets at the base positions on the knots `times` after `reference`.
  struct Still {
    std::vector<std::vector<std::array<double, 3>>> rows;
    std::vector<sim::TargetTrajectory> list;
    std::vector<double> times;
    Epoch reference{};
    explicit Still(Epoch at, std::vector<double> knots) : times(std::move(knots)), reference(at) {
      for (const std::array<double, 3> p :
           {std::array<double, 3>{600.0, 0.0, 10.0}, std::array<double, 3>{1200.0, 0.0, 20.0}}) {
        rows.push_back(std::vector<std::array<double, 3>>(times.size(), p));
      }
      for (std::size_t i = 0; i < rows.size(); ++i) {
        sim::TargetTrajectory target;
        target.id = static_cast<std::int64_t>(i) + 1;
        target.rcs_sqm = 10.0;
        target.position_m = rows[i];
        list.push_back(target);
      }
    }
    Still(const Still&) = delete;
    Still& operator=(const Still&) = delete;
    sim::TargetUpdate update() const { return {{reference, times}, list}; }
    sim::PlatformTrajectory platform() const {
      static const std::vector<std::array<double, 3>> origin(8, {0.0, 0.0, 0.0});
      return {{reference, times}, {origin.data(), times.size()}, {}, {}};
    }
  };

  // Knots placed from next_dwell(): accepted exactly at the reported instants, refused one
  // nanosecond short at either end, for a PRI that is no whole number of nanoseconds and for
  // history pulses with jitter.
  void coverage_from_next_dwell() {
    Base base;
    const auto check = [&](const std::string& name, const sim::SimulatorConfig& config) {
      Simulator simulator;
      ok(simulator.setup(config), simulator, name + " setup");
      for (int k = 0; k < 2; ++k) {
        sim::NextDwell next;
        ok(simulator.next_dwell(next), simulator, name + " next_dwell");
        Epoch start{};
        double duration_s = 0;
        ok(simulator.next_dwell(start, duration_s), simulator, name + " next_dwell pair");
        require(start.gps_ns == next.start.gps_ns && duration_s == next.duration_s,
                name + ": the two next_dwell forms differ");
        require(next.first_query_s <= 0 && next.last_query_s < next.duration_s,
                name + ": the query interval lies outside the dwell");
        // One nanosecond late at the start, then one early at the end: refused, nothing
        // changed.
        const Still late(Epoch{next.start.gps_ns + 1}, {next.first_query_s, next.last_query_s});
        ok(simulator.update_targets(late.update()), simulator, name + " late knots");
        require(simulator.execute().code == StatusCode::invalid_argument &&
                    std::string(simulator.last_error().path) == "targets.times",
                name + ": knots starting 1 ns late were accepted");
        const Still early(Epoch{next.start.gps_ns - 1}, {next.first_query_s, next.last_query_s});
        ok(simulator.update_targets(early.update()), simulator, name + " early knots");
        require(simulator.execute().code == StatusCode::invalid_argument,
                name + ": knots ending 1 ns early were accepted");
        const Still exact(next.start, {next.first_query_s, next.last_query_s});
        ok(simulator.update_targets(exact.update()), simulator, name + " covering targets");
        ok(simulator.update_platform(late.platform()), simulator, name + " late platform");
        require(simulator.execute().code == StatusCode::invalid_argument &&
                    std::string(simulator.last_error().path) == "platform.times",
                name + ": platform knots starting 1 ns late were accepted");
        sim::NextDwell after;
        ok(simulator.next_dwell(after), simulator, name + " next_dwell after the refusals");
        require(after.start.gps_ns == next.start.gps_ns, name + ": a refusal moved the dwell");
        // Exactly the reported instants: accepted.
        ok(simulator.update_platform(exact.platform()), simulator, name + " exact platform");
        ok(simulator.execute(), simulator, name + " dwell " + std::to_string(k));
        // Knots at start and start + duration_s suffice without history and jitter.
        if (next.first_query_s == 0) {
          sim::NextDwell following;
          ok(simulator.next_dwell(following), simulator, name + " following");
          const Still next_span(following.start, {0.0, following.duration_s});
          ok(simulator.update_targets(next_span.update()), simulator, name + " span knots");
          ok(simulator.update_platform(next_span.platform()), simulator, name + " span platform");
          ok(simulator.execute(), simulator, name + " dwell over [start, start + duration]");
        }
      }
      std::printf("%s: knots from next_dwell accepted, 1 ns short refused\n", name.c_str());
    };
    sim::SimulatorConfig fixed = base.config();
    fixed.timing.prf_hz = 3000.0;
    check("PRF 3000 Hz, 64 pulses", fixed);
    sim::SimulatorConfig history = base.config();
    history.timing.history_pulses = 2;
    history.advanced.pulses_per_block = 32;
    check("history pulses", history);
    sim::SimulatorConfig jitter = base.config();
    jitter.timing.jitter_bound_s = 2.0e-6;
    jitter.timing.jitter_seed = 3;
    check("jitter", jitter);
    // A staggered PRI of no whole nanoseconds, with jitter.
    const std::vector<double> pattern{1.0 / 3000.0, 1.0 / 7000.0, 1.0 / 5000.0};
    sim::SimulatorConfig staggered = base.config();
    staggered.timing.prf_hz = 0;
    staggered.timing.pri_pattern_s = pattern;
    staggered.timing.jitter_bound_s = 1.0e-6;
    staggered.timing.jitter_seed = 5;
    check("staggered PRI with jitter", staggered);
    // Jitter with history pulses is refused: it would move fills across the look-back edge.
    history.timing.jitter_bound_s = 2.0e-6;
    Simulator refused;
    require(refused.setup(history).code == StatusCode::not_supported &&
                std::string(refused.last_error().path) == "timing.jitter_bound_s" &&
                std::string(refused.last_error().message).find("timing.jitter_bound_s") !=
                    std::string::npos &&
                std::string(refused.last_error().message).find("timing.history_pulses") !=
                    std::string::npos,
            std::string("jitter with history pulses was not refused naming both fields: ") +
                refused.last_error().message);
  }

  void storage() {
    Base base;
    // The reference sequence: four dwells into library storage.
    const auto sequence = [&](const std::function<void(Simulator&, int)>& before) {
      Simulator simulator;
      ok(simulator.setup(base.config()), simulator, "setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      std::vector<std::vector<unsigned char>> dwells;
      for (int k = 0; k < 4; ++k) {
        before(simulator, k);
        ok(simulator.execute(), simulator, "dwell " + std::to_string(k));
        sim::DwellOutput host;
        ok(simulator.host_output(host), simulator, "host_output");
        const auto* bytes = static_cast<const unsigned char*>(host.data);
        dwells.emplace_back(bytes, bytes + host.bytes);
        // A second call returns the same copy.
        sim::DwellOutput again;
        ok(simulator.host_output(again), simulator, "host_output again");
        require(again.data == host.data && again.bytes == host.bytes &&
                    std::memcmp(again.data, dwells.back().data(), again.bytes) == 0,
                "a repeated host_output differs");
      }
      return dwells;
    };
    const std::vector<std::vector<unsigned char>> library = sequence([](Simulator&, int) {});
    const std::size_t bytes = library.front().size();

    void* device = nullptr;
    void* managed = nullptr;
    void* pinned = nullptr;
    require(cudaMalloc(&device, bytes + 8) == cudaSuccess, "cudaMalloc");
    require(cudaMallocManaged(&managed, bytes) == cudaSuccess, "cudaMallocManaged");
    require(cudaMallocHost(&pinned, bytes) == cudaSuccess, "cudaMallocHost");
    std::vector<unsigned char> pageable(bytes + 8, 0);

    // Library -> caller device -> caller host (pageable) -> library, between dwells; the
    // last dwell stays readable where it was when the storage changes.
    // Where the last dwell is: its device view, or else its host view.
    const auto where = [](Simulator& simulator) {
      sim::DwellOutput output;
      if (!is_ok(simulator.device_output(output)))
        ok(simulator.host_output(output), simulator, "host_output");
      return output.data;
    };
    const std::vector<std::vector<unsigned char>> switched =
        sequence([&](Simulator& simulator, int k) {
          const sim::OutputStorage choices[] = {{},
                                                {device, bytes, Device::cuda},
                                                {pageable.data(), bytes, Device::host},
                                                {}};
          void* const last = k > 0 ? where(simulator) : nullptr;
          ok(simulator.set_output_storage(choices[k]), simulator, "set_output_storage");
          if (k > 0) require(where(simulator) == last, "set_output_storage moved the last dwell");
        });
    require(switched == library, "dwells into switched storage differ");

    // Pinned and managed caller storage.
    for (const auto& [memory, kind] :
         {std::pair{pinned, Device::host_pinned}, std::pair{managed, Device::cuda_managed}}) {
      Simulator simulator;
      ok(simulator.setup(base.config()), simulator, "setup");
      ok(simulator.set_output_storage({memory, bytes, kind}), simulator, "caller storage");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      ok(simulator.execute(), simulator, "execute");
      sim::DwellOutput output;
      ok(simulator.host_output(output), simulator, "host_output");
      require(output.data == memory && output.device == kind &&
                  std::memcmp(memory, library.front().data(), bytes) == 0,
              "caller pinned or managed storage differs");
      const Status device_view = simulator.device_output(output);
      require(kind == Device::cuda_managed ? is_ok(device_view)
                                           : device_view.code == StatusCode::invalid_argument,
              "device_output of pinned or managed storage");
    }

    // Labels and alignment are checked when the storage is set.
    Simulator labels;
    ok(labels.setup(base.config()), labels, "setup");
    require(
        labels.set_output_storage({static_cast<unsigned char*>(device) + 4, bytes, Device::cuda})
                    .code == StatusCode::invalid_argument &&
            std::string(labels.last_error().path) == "storage.data",
        "misaligned storage was accepted");
    require(labels.set_output_storage({pageable.data(), bytes, Device::cuda}).code ==
                StatusCode::invalid_argument,
            "host memory named as device memory was accepted");
    require(labels.set_output_storage({device, bytes, Device::cuda_managed}).code ==
                StatusCode::invalid_argument,
            "device memory named as managed memory was accepted");
    require(labels.set_output_storage({pageable.data(), bytes, Device::host_pinned}).code ==
                StatusCode::invalid_argument,
            "pageable memory named as pinned memory was accepted");
    ok(labels.set_output_storage({managed, bytes, Device::cuda}), labels, "managed as device");
    ok(labels.set_output_storage({pinned, bytes, Device::host}), labels, "pinned as host");
    Simulator unset;
    require(unset.set_output_storage({device, bytes, Device::cuda}).code ==
                StatusCode::invalid_argument,
            "storage before setup was accepted");

    // Too small: refused before anything runs; the last dwell stays.
    Simulator small;
    ok(small.setup(base.config()), small, "setup");
    ok(small.update_targets(base.targets()), small, "update_targets");
    ok(small.execute(), small, "dwell 0");
    sim::DwellOutput before;
    ok(small.device_output(before), small, "device_output");
    ok(small.set_output_storage({device, bytes - 8, Device::cuda}), small, "set storage");
    require(small.execute().code == StatusCode::invalid_argument &&
                std::string(small.last_error().path) == "storage",
            "small storage was not refused");
    sim::DwellOutput after;
    ok(small.device_output(after), small, "device_output after the refusal");
    require(after.data == before.data && typed_dwell(small).iq == library.front(),
            "the refusal changed the last dwell");
    // Caller host storage that is too small is refused the same way.
    ok(small.set_output_storage({pageable.data(), bytes - 8, Device::host}), small, "host storage");
    require(small.execute().code == StatusCode::invalid_argument &&
                std::string(small.last_error().path) == "storage",
            "small host storage was not refused");
    ok(small.device_output(after), small, "device_output after the host refusal");
    require(after.data == before.data && typed_dwell(small).iq == library.front(),
            "the host refusal changed the last dwell");
    ok(small.set_output_storage({}), small, "library storage again");
    ok(small.execute(), small, "execute into library storage");
    require(typed_dwell(small).iq == library[1], "the dwell after the refusal differs");

    // A rebuild that enlarges the dwell grows the library buffer.
    sim::Timing timing = base.timing();
    timing.pulses = 128;
    ok(small.update_timing(timing), small, "128 pulses");
    ok(small.execute(), small, "a larger dwell");
    const Epoch e2{kEpoch + 2 * 6400000};
    Overrides edits = identity_overrides(3, 128, e2.gps_ns);
    edits.push_back({"models.timeline.params.timing.pulse_count", "128"});
    edits.push_back({"execution.blocks",
                     "[{block_index: 0, window_begin: 0, window_count: 128, "
                     "epoch_gps_ns: " +
                         std::to_string(e2.gps_ns) +
                         ", scenario_id: 1, receiver_id: 7, presence: 0, scene_version: 1, "
                         "provenance_hash: 4660}]"});
    same(typed_dwell(small), run_reference(edits, 128, 1, 256).front(), "the grown dwell");
    require(cudaFree(device) == cudaSuccess && cudaFree(managed) == cudaSuccess &&
                cudaFreeHost(pinned) == cudaSuccess,
            "free");
  }

  // A failure the pipeline reports while running: the knot coverage check is skipped (test
  // probe) and the targets' knots end in the middle of the dwell, so the point scene fails its
  // second block. The Simulator is broken until setup() succeeds again.
  void broken() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.advanced.pulses_per_block = 16;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    const Still short_knots(Epoch{kEpoch + 6400000}, {0.0, 0.002});
    ok(simulator.update_targets(short_knots.update()), simulator, "knots that end early");
    require(simulator.execute().code == StatusCode::invalid_argument, "coverage not checked");
    probe(simulator, {.skip_coverage = true});
    const Status failed = simulator.execute();
    std::printf("a block outside the knots: code %d, %s\n",
                static_cast<int>(failed.code),
                describe(failed, simulator.last_error()).c_str());
    require(!is_ok(failed) && failed.code != StatusCode::invalid_argument,
            "the pipeline's failure was not returned");
    const std::string message = simulator.last_error().message;
    const char* text = failed.message;
    sim::DwellOutput output;
    Epoch start{};
    for (const auto& [label, status] :
         {std::pair{"update_targets", simulator.update_targets(base.targets())},
          std::pair{"execute", simulator.execute()},
          std::pair{"device_output", simulator.device_output(output)},
          std::pair{"host_output", simulator.host_output(output)},
          std::pair{"dwell_start", simulator.dwell_start(start)},
          std::pair{"update_timing", simulator.update_timing(base.timing())}}) {
      require(status.code == failed.code && status.message == text &&
                  message == simulator.last_error().message,
              std::string(label) + " after the failure returned another status: " +
                  describe(status, simulator.last_error()));
    }
    ok(simulator.setup(base.config()), simulator, "setup recovers");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets after recovery");
    ok(simulator.execute(), simulator, "execute after recovery");
    same(typed_dwell(simulator), run_reference({}, 64, 1, 256).front(), "the recovered dwell");
    // A broken object is destroyed cleanly.
    {
      Simulator doomed;
      ok(doomed.setup(config), doomed, "setup");
      ok(doomed.update_targets(short_knots.update()), doomed, "short knots");
      probe(doomed, {.skip_coverage = true});
      require(!is_ok(doomed.execute()), "the short knots did not fail");
    }
  }

  // A failure injected into the gather of the second block (test probe): broken, the same
  // failure afterwards, and no part of the dwell exposed.
  void midway() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.advanced.pulses_per_block = 16;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    probe(simulator, {.fail_block = 1});
    const Status failed = simulator.execute();
    require(failed.code == StatusCode::internal, "the injected failure was not returned");
    sim::DwellOutput output;
    std::size_t count = 0;
    std::vector<double> times(64);
    double power = 0;
    for (const auto& [label, status] :
         {std::pair{"device_output", simulator.device_output(output)},
          std::pair{"host_output", simulator.host_output(output)},
          std::pair{"pulse_times", simulator.pulse_times(times, count)},
          std::pair{"noise_power", simulator.noise_power(power)},
          std::pair{"execute", simulator.execute()}})
      require(status.code == StatusCode::internal && status.message == failed.message,
              std::string(label) + " exposed the failed dwell");
  }

  // A pipeline that does not fit its device budget is refused, at setup() and at execute()
  // after an update; the Simulator stays usable and a later update that fits runs.
  void prepare() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.advanced.device_memory_budget_bytes = 65536;
    Simulator tiny;
    const Status refused = tiny.setup(config);
    std::printf("setup with a 64 KiB budget: code %d, %s\n",
                static_cast<int>(refused.code),
                describe(refused, tiny.last_error()).c_str());
    require(refused.code == StatusCode::invalid_argument ||
                refused.code == StatusCode::work_limit || refused.code == StatusCode::not_supported,
            "a 64 KiB budget was not refused");
    require(tiny.update_targets(base.targets()).code == StatusCode::invalid_argument &&
                std::string(tiny.last_error().message) == "call setup() first",
            "the refused setup left the Simulator set up");

    config.advanced.device_memory_budget_bytes = 16 << 20;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup with 16 MiB");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    sim::DwellOutput before;
    ok(simulator.device_output(before), simulator, "device_output");
    const std::vector<unsigned char> dwell0 = typed_dwell(simulator).iq;
    sim::Timing timing = base.timing();
    timing.samples = 1 << 20;
    ok(simulator.update_timing(timing), simulator, "a dwell beyond the budget");
    const Status beyond = simulator.execute();
    std::printf("execute beyond a 16 MiB budget: code %d, %s\n",
                static_cast<int>(beyond.code),
                describe(beyond, simulator.last_error()).c_str());
    require(beyond.code == StatusCode::invalid_argument || beyond.code == StatusCode::work_limit ||
                beyond.code == StatusCode::not_supported,
            "a dwell beyond the budget was not refused");
    sim::DwellOutput after;
    ok(simulator.device_output(after), simulator, "device_output after the refusal");
    require(after.data == before.data && typed_dwell(simulator).iq == dwell0,
            "the refusal changed the last dwell");
    // The update stays pending: the next execute() is refused the same way, and the object
    // stays usable.
    require(simulator.execute().code == beyond.code, "the repeated execute was not refused");
    ok(simulator.device_output(after), simulator, "device_output after the second refusal");
    require(after.data == before.data && typed_dwell(simulator).iq == dwell0,
            "the second refusal changed the last dwell");
    ok(simulator.update_timing(base.timing()), simulator, "a dwell within the budget");
    ok(simulator.execute(), simulator, "dwell 1");
    require(record_of(simulator).route == detail::Route::rebuilt,
            "the dwell after the refusal did not rebuild");
    same(typed_dwell(simulator),
         run_reference(dwell_overrides(1, kEpoch + 6400000, 64), 64, 1, 256).front(),
         "dwell 1 after the refusal");
  }

  // setup() refused on a working object leaves it working; setup() recovers a broken one.
  void setup_state() {
    Base base;
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    sim::SimulatorConfig invalid_config = base.config();
    invalid_config.timing.prf_hz = -1;
    require(simulator.setup(invalid_config).code == StatusCode::invalid_argument,
            "an invalid setup was accepted");
    ok(simulator.execute(), simulator, "dwell 1 after the refused setup");
    require(record_of(simulator).route == detail::Route::in_place,
            "the refused setup disturbed the prepared pipeline");
    same(typed_dwell(simulator),
         run_reference(dwell_overrides(1, kEpoch + 6400000, 64), 64, 1, 256).front(),
         "dwell 1 after a refused setup");
    // A setup that the pipeline refuses at prepare: the next dwell rebuilds and is unchanged.
    sim::SimulatorConfig tiny = base.config();
    tiny.advanced.device_memory_budget_bytes = 65536;
    require(!is_ok(simulator.setup(tiny)), "a 64 KiB setup was accepted");
    ok(simulator.execute(), simulator, "dwell 2 after a setup refused at prepare");
    same(typed_dwell(simulator),
         run_reference(dwell_overrides(2, kEpoch + 2 * 6400000, 64), 64, 1, 256).front(),
         "dwell 2 after a setup refused at prepare");

    // Broken: a refused setup leaves it broken, a valid one recovers it.
    const Still short_knots(Epoch{kEpoch + 3 * 6400000}, {0.0, 0.002});
    ok(simulator.update_targets(short_knots.update()), simulator, "short knots");
    probe(simulator, {.skip_coverage = true});
    const Status failed = simulator.execute();
    require(!is_ok(failed), "the short knots did not fail");
    require(simulator.setup(invalid_config).code == StatusCode::invalid_argument,
            "an invalid setup of a broken object was accepted");
    require(simulator.execute().code == failed.code, "a refused setup repaired the object");
    ok(simulator.setup(base.config()), simulator, "setup of a broken object");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0 again");
    same(typed_dwell(simulator), run_reference({}, 64, 1, 256).front(), "dwell 0 after recovery");
  }

  // Overlapping calls, a reading one and a mutating one, return work_limit and change
  // nothing.
  void reentrancy() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.timing.pulses = 1024;
    config.timing.prf_hz = 100000.0;
    const std::vector<double> times{-0.01, 0.06};
    const std::vector<std::array<double, 3>> far{{900.0, 0.0, 0.0}, {900.0, 0.0, 0.0}};
    sim::TargetTrajectory other;
    other.id = 9;
    other.position_m = far;
    const auto expected = [&] {
      Simulator alone;
      ok(alone.setup(config), alone, "setup");
      ok(alone.update_targets(base.targets()), alone, "update_targets");
      std::vector<std::vector<unsigned char>> dwells;
      for (int dwell = 0; dwell < 2; ++dwell) {
        ok(alone.execute(), alone, "execute alone");
        dwells.push_back(typed_dwell(alone).iq);
      }
      return dwells;
    }();
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    // A mutating call from inside a running execute() (the probe's callback runs on the
    // executing thread while it holds the call) is refused.
    // The observer thread starts calling once the dwell runs (`started`), and the dwell waits
    // (up to 10 s) until it has seen a refusal, so the calls overlap in every run.
    std::atomic<int> busy{0}, other_status{0};
    std::atomic<bool> started{false};
    struct Inside {
      Simulator* simulator;
      const sim::TargetTrajectory* other;
      const std::vector<double>* times;
      std::atomic<bool>* started;
      std::atomic<int>* busy;
      int calls = 0, refused = 0;
    } inside{&simulator, &other, &times, &started, &busy};
    probe(simulator,
          {.during_dwell =
               [](void* context) {
                 auto& state = *static_cast<Inside*>(context);
                 ++state.calls;
                 const Status status = state.simulator->update_targets(
                     {{Epoch{kEpoch}, *state.times}, {state.other, 1}});
                 const Status timing = state.simulator->update_timing(sim::Timing{});
                 const Status antenna = state.simulator->update_antenna(sim::Antenna{});
                 sim::DwellReport report;
                 const Status reported = state.simulator->last_dwell(report);
                 if (status.code == StatusCode::work_limit &&
                     timing.code == StatusCode::work_limit &&
                     antenna.code == StatusCode::work_limit &&
                     reported.code == StatusCode::work_limit)
                   ++state.refused;
                 const int seen = state.busy->load();
                 state.started->store(true);
                 const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                 while (state.busy->load() == seen && std::chrono::steady_clock::now() < until)
                   std::this_thread::yield();
               },
           .context = &inside});
    std::vector<std::vector<unsigned char>> dwells;
    std::vector<int> busy_per_dwell;
    for (int dwell = 0; dwell < 2; ++dwell) {
      const int busy_before = busy.load();
      // A reading call from another thread while this execute() runs; the outputs are read
      // after the observer stops.
      std::atomic<bool> running{true};
      started = false;
      std::thread observer([&] {
        while (running.load()) {
          if (!started.load()) {
            std::this_thread::yield();
            continue;
          }
          Epoch start{};
          double duration_s = 0;
          const Status status = simulator.next_dwell(start, duration_s);
          if (status.code == StatusCode::work_limit)
            ++busy;
          else if (!is_ok(status))
            ++other_status;
          // last_dwell() too, which before the first dwell is refused as no dwell has run.
          sim::DwellReport report;
          const Status reported = simulator.last_dwell(report);
          if (reported.code != StatusCode::work_limit &&
              !(is_ok(reported) || (dwell == 0 && reported.code == StatusCode::invalid_argument)))
            ++other_status;
        }
      });
      const Status executed = simulator.execute();
      running = false;
      observer.join();
      ok(executed, simulator, "execute while observed");
      busy_per_dwell.push_back(busy.load() - busy_before);
      dwells.push_back(typed_dwell(simulator).iq);
    }
    std::printf(
        "overlapping calls refused with work_limit: reading %d in dwell 0 and %d in dwell 1, "
        "%d of %d mutating\n",
        busy_per_dwell[0],
        busy_per_dwell[1],
        inside.refused,
        inside.calls);
    // The dwell waits in the probe until the observer has seen a refusal, so each dwell has one.
    require(busy_per_dwell[0] >= 1 && busy_per_dwell[1] >= 1,
            "an overlapping reading call was not refused in each dwell");
    require(inside.calls == 2 && inside.refused == 2, "an overlapping mutating call was accepted");
    require(other_status.load() == 0, "an overlapping call failed with another code");
    require(dwells == expected, "the refused calls changed the dwells");
  }

  // Leave a non-sticky CUDA error pending in this thread, as a caller's own code might.
  void leave_cuda_error() {
    void* none = nullptr;
    require(cudaMalloc(&none, std::size_t{1} << 62) != cudaSuccess, "a 4 EiB allocation succeeded");
    require(cudaPeekAtLastError() != cudaSuccess, "no CUDA error is pending");
  }

  // A CUDA error the caller left pending does not turn a budget refusal at setup() or at a
  // rebuild in execute() into a runtime failure (setup() and execute() clear it first), and
  // set_output_storage() leaves it pending.
  void pending_error() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.advanced.device_memory_budget_bytes = 65536;
    Simulator simulator;
    leave_cuda_error();
    const Status refused = simulator.setup(config);
    require(refused.code == StatusCode::invalid_argument ||
                refused.code == StatusCode::work_limit || refused.code == StatusCode::not_supported,
            "a budget refusal with a pending caller error was not a refusal: " +
                describe(refused, simulator.last_error()));
    (void)cudaGetLastError();
    config.advanced.device_memory_budget_bytes = 16 << 20;
    ok(simulator.setup(config), simulator, "setup after the refusal");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    sim::Timing timing = base.timing();
    timing.samples = 1 << 20;
    ok(simulator.update_timing(timing), simulator, "a dwell beyond the budget");
    leave_cuda_error();
    const Status beyond = simulator.execute();
    require(beyond.code == StatusCode::invalid_argument || beyond.code == StatusCode::work_limit ||
                beyond.code == StatusCode::not_supported,
            "a rebuild refusal with a pending caller error was not a refusal: " +
                describe(beyond, simulator.last_error()));
    (void)cudaGetLastError();
    sim::DwellOutput output;
    ok(simulator.device_output(output), simulator, "device_output after the refusal");
    // Memory classification and a valid storage leave the caller's error pending.
    leave_cuda_error();
    ok(simulator.set_output_storage({output.data, output.bytes, Device::cuda}),
       simulator,
       "set_output_storage with a pending caller error");
    require(cudaGetLastError() == cudaErrorMemoryAllocation,
            "set_output_storage cleared the caller's pending error");
    ok(simulator.set_output_storage({}), simulator, "library storage");
    ok(simulator.update_timing(base.timing()), simulator, "a dwell within the budget");
    ok(simulator.execute(), simulator, "dwell 1");
    same(typed_dwell(simulator),
         run_reference(dwell_overrides(1, kEpoch + 6400000, 64), 64, 1, 256).front(),
         "dwell 1 after the refusals");
    std::printf("refusals with a pending caller CUDA error: setup %d, execute %d; usable\n",
                static_cast<int>(refused.code),
                static_cast<int>(beyond.code));
  }

  // After a dwell fails part way (test probe), no copy of it is still writing into the
  // caller's storage when execute() returns.
  void late_writes() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.advanced.pulses_per_block = 16;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    sim::DwellOutput output;
    ok(simulator.device_output(output), simulator, "device_output");
    void* buffer = nullptr;
    require(cudaMalloc(&buffer, output.bytes) == cudaSuccess, "cudaMalloc");
    ok(simulator.set_output_storage({buffer, output.bytes, Device::cuda}), simulator, "storage");
    probe(simulator, {.fail_block = 1});
    require(simulator.execute().code == StatusCode::internal,
            "the injected failure was not returned");
    // Overwrite the buffer from a stream that does not wait for any other, then wait for the
    // whole device: a copy of the failed dwell still running would show in the result.
    cudaStream_t own = nullptr;
    require(cudaStreamCreateWithFlags(&own, cudaStreamNonBlocking) == cudaSuccess, "stream");
    require(cudaMemsetAsync(buffer, 0xAB, output.bytes, own) == cudaSuccess, "memset");
    require(cudaStreamSynchronize(own) == cudaSuccess, "stream synchronize");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    require(cudaDeviceSynchronize() == cudaSuccess, "device synchronize");
    std::vector<unsigned char> host(output.bytes);
    require(cudaMemcpy(host.data(), buffer, output.bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
            "copy back");
    require(std::all_of(host.begin(), host.end(), [](unsigned char b) { return b == 0xAB; }),
            "the failed dwell wrote into the caller's storage after execute() returned");
    (void)cudaStreamDestroy(own);
    (void)cudaFree(buffer);
    std::printf("no write into caller storage after a failed execute() returned\n");
  }

  // Moving a broken object moves its failure; assigning a working object onto a broken one
  // replaces it, and assigning a broken one onto a working one breaks it.
  void move_broken() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.advanced.pulses_per_block = 16;
    const auto broken = [&](Simulator& simulator) {
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      ok(simulator.execute(), simulator, "dwell 0");
      probe(simulator, {.fail_block = 1});
      require(simulator.execute().code == StatusCode::internal, "the injected failure");
    };
    Simulator first;
    broken(first);
    Simulator moved(std::move(first));
    require(moved.execute().code == StatusCode::internal, "the moved-to object is not broken");
    require(first.execute().code == StatusCode::invalid_argument,
            "the moved-from object is set up");
    Simulator working;
    ok(working.setup(base.config()), working, "setup");
    ok(working.update_targets(base.targets()), working, "update_targets");
    ok(working.execute(), working, "dwell 0");
    moved = std::move(working);
    ok(moved.execute(), moved, "dwell 1 after assigning onto a broken object");
    same(typed_dwell(moved),
         run_reference(dwell_overrides(1, kEpoch + 6400000, 64), 64, 1, 256).front(),
         "dwell 1 of the assigned-to object");
    Simulator second;
    broken(second);
    moved = std::move(second);
    require(moved.execute().code == StatusCode::internal,
            "assigning a broken object did not move its failure");
    ok(moved.setup(base.config()), moved, "setup recovers the assigned-to object");
  }

  // Collection IDs: INT64_MAX is refused at setup() (work_limit); one below runs one dwell,
  // and the next is refused at execute() with the object usable.
  void identity_limits() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.timing.collection_id = std::numeric_limits<std::int64_t>::max();
    Simulator simulator;
    const Status refused = simulator.setup(config);
    require(refused.code == StatusCode::work_limit &&
                std::string(simulator.last_error().path) == "timing.collection_id",
            "collection_id INT64_MAX was not refused at setup: " +
                describe(refused, simulator.last_error()));
    config.timing.collection_id = std::numeric_limits<std::int64_t>::max() - 1;
    ok(simulator.setup(config), simulator, "collection_id INT64_MAX - 1");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    const Status last = simulator.execute();
    require(last.code == StatusCode::work_limit &&
                std::string(simulator.last_error().path) == "timing.collection_id",
            "a dwell past the collection range was not refused at timing.collection_id: " +
                describe(last, simulator.last_error()));
    sim::DwellOutput output;
    ok(simulator.device_output(output), simulator, "the last dwell after the refusal");
    ok(simulator.setup(base.config()), simulator, "setup after the refusal");
    std::printf(
        "collection_id INT64_MAX refused at setup (%s); the dwell after INT64_MAX - 1 "
        "refused at execute (%s)\n",
        refused.message,
        last.message);
  }

  // Rules the runtime applies to trajectories are refused by the update calls: knots whose
  // interpolation could overflow (targets and platform), attitudes turning at a non-finite
  // rate, and forward-scatter targets sharing an ID. Plain targets may share an ID: the dwell
  // that applies them warns once, naming the repeat, and the next dwell does not.
  void update_rules() {
    Base base;
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    const std::vector<double> times{0.0, 0.01};
    const std::vector<std::array<double, 3>> still(2, {800.0, 0.0, 0.0});
    const std::vector<std::array<double, 3>> wild{{0.0, 0.0, 0.0}, {1.0e308, 0.0, 0.0}};
    sim::TargetTrajectory target;
    target.id = 1;
    target.position_m = still;
    target.velocity_m_s = wild;
    expect(simulator.update_targets({{Epoch{kEpoch}, times}, {&target, 1}}),
           StatusCode::invalid_argument,
           simulator,
           "targets.targets[0].position_m[1]",
           "target velocities beyond the interpolation bound");
    const std::vector<double> instant{0.0, 1.0e-320};
    const std::vector<std::array<double, 4>> turn{
        {1.0, 0.0, 0.0, 0.0},
        {0.7071067811865476, 0.0, 0.0, 0.7071067811865476}};
    const std::vector<std::array<double, 3>> origin(2, {0.0, 0.0, 0.0});
    expect(simulator.update_platform({{Epoch{kEpoch}, instant}, origin, {}, turn}),
           StatusCode::invalid_argument,
           simulator,
           "platform.attitude[1]",
           "a quarter turn in 1e-320 s");
    const std::vector<std::array<double, 3>> far(2, {1.7e308, 0.0, 0.0});
    expect(simulator.update_platform({{Epoch{kEpoch}, times}, far, {}, {}}),
           StatusCode::invalid_argument,
           simulator,
           "platform.position_m[1]",
           "platform positions beyond the interpolation bound");
    std::vector<sim::TargetTrajectory> pair(2, target);
    pair[0].velocity_m_s = {};
    pair[1].velocity_m_s = {};
    pair[0].silhouette_area_m2 = 2.0;
    pair[1].silhouette_area_m2 = 3.0;
    expect(simulator.update_targets({{Epoch{kEpoch}, times}, pair}),
           StatusCode::invalid_argument,
           simulator,
           "targets.targets[1].id",
           "two forward-scatter targets with one ID");
    pair[1].silhouette_area_m2.reset();
    ok(simulator.update_targets({{Epoch{kEpoch}, base.times}, base.target_list}),
       simulator,
       "valid targets");
    pair = base.target_list;
    pair[1].id = pair[0].id;
    ok(simulator.update_targets({{Epoch{kEpoch}, base.times}, pair}),
       simulator,
       "plain targets sharing an ID");
    {
      StderrCapture capture;
      ok(simulator.execute(), simulator, "a dwell with plain targets sharing an ID");
      const std::string text = capture.text();
      const std::string expected = "targets[1] has the id " + std::to_string(pair[0].id) + " of ";
      require(shared_id_warnings(text) == 1 && text.find(expected) != std::string::npos,
              "the dwell with plain targets sharing an ID did not warn once naming '" + expected +
                  "': " + text);
    }
    {
      StderrCapture capture;
      ok(simulator.execute(), simulator, "the next dwell with the same targets");
      const std::string text = capture.text();
      require(shared_id_warnings(text) == 0,
              "the next dwell with the same targets warned again: " + text);
    }
  }

  // Two Simulators running on two threads give the dwells each gives alone.
  void concurrent() {
    Base base;
    const auto run = [&](double prf_hz) {
      sim::SimulatorConfig config = base.config();
      config.timing.prf_hz = prf_hz;
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      std::vector<std::vector<unsigned char>> dwells;
      for (int dwell = 0; dwell < 3; ++dwell) {
        ok(simulator.execute(), simulator, "execute");
        dwells.push_back(typed_dwell(simulator).iq);
      }
      return dwells;
    };
    const auto first_alone = run(10000.0), second_alone = run(12000.0);
    std::vector<std::vector<unsigned char>> first, second;
    std::string first_error, second_error;
    std::thread a([&] {
      try {
        first = run(10000.0);
      } catch (const std::exception& error) {
        first_error = error.what();
      }
    });
    std::thread b([&] {
      try {
        second = run(12000.0);
      } catch (const std::exception& error) {
        second_error = error.what();
      }
    });
    a.join();
    b.join();
    require(first_error.empty() && second_error.empty(), first_error + second_error);
    require(first == first_alone && second == second_alone,
            "concurrent Simulators differ from each alone");
  }

  // Every call leaves the caller's current device as it found it.
  void device() {
    Base base;
    int count = 0;
    require(cudaGetDeviceCount(&count) == cudaSuccess && count >= 1, "no CUDA device");
    const int caller = count > 1 ? 1 : 0;
    require(cudaSetDevice(caller) == cudaSuccess, "cudaSetDevice");
    const auto unchanged = [&](const std::string& label) {
      int current = -1;
      require(cudaGetDevice(&current) == cudaSuccess && current == caller,
              label + " changed the current device");
    };
    {
      Simulator simulator;
      ok(simulator.setup(base.config()), simulator, "setup");
      unchanged("setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      ok(simulator.execute(), simulator, "execute");
      unchanged("execute");
      sim::DwellOutput output;
      ok(simulator.host_output(output), simulator, "host_output");
      unchanged("host_output");
      std::vector<unsigned char> host(output.bytes);
      ok(simulator.set_output_storage({host.data(), host.size(), Device::host}),
         simulator,
         "set_output_storage");
      unchanged("set_output_storage");
      require(!is_ok(simulator.setup(sim::SimulatorConfig{})), "an empty setup was accepted");
      unchanged("a refused setup");
    }
    unchanged("destruction");
    if (count < 2)
      std::printf(
          "SKIPPED (device switch): one visible device, so the caller's current device is "
          "already logical device 0 and the switch and its restore are not exercised; only "
          "that every call keeps device 0 current was checked\n");
    else
      std::printf("%d visible devices; the caller's current device %d was kept\n", count, caller);
  }

  // Moving: the moved-to object continues the dwells; the moved-from one is empty.
  void move() {
    Base base;
    Simulator first;
    ok(first.setup(base.config()), first, "setup");
    ok(first.update_targets(base.targets()), first, "update_targets");
    ok(first.execute(), first, "dwell 0");
    Simulator second(std::move(first));
    require(first.execute().code == StatusCode::invalid_argument &&
                std::string(first.last_error().message) == "call setup() first",
            "the moved-from Simulator is not empty");
    ok(second.execute(), second, "dwell 1 after the move");
    same(typed_dwell(second),
         run_reference(dwell_overrides(1, kEpoch + 6400000, 64), 64, 1, 256).front(),
         "dwell 1 of the moved-to Simulator");
    Simulator third;
    ok(third.setup(base.config()), third, "setup of the assigned-to object");
    third = std::move(second);
    ok(third.execute(), third, "dwell 2 after the assignment");
    same(typed_dwell(third),
         run_reference(dwell_overrides(2, kEpoch + 2 * 6400000, 64), 64, 1, 256).front(),
         "dwell 2 of the assigned-to Simulator");
    ok(first.setup(base.config()), first, "the moved-from Simulator sets up again");
    ok(first.update_targets(base.targets()), first, "update_targets");
    ok(first.execute(), first, "its dwell 0");
    same(typed_dwell(first), run_reference({}, 64, 1, 256).front(), "a moved-from object's dwell");
  }

  void yaml_none() {
    Base base;
    const std::vector<double> times{-0.01, 0.0, 0.01, 0.02, 0.03};
    const std::vector<std::array<double, 3>> rows(5, {800.0, 5.0, 1.0});
    sim::TargetTrajectory moved;
    moved.id = 4;
    moved.position_m = rows;
    const std::vector<std::array<double, 2>> chips(13, {0.0, 1.0});
    const std::uint64_t before = config::detail::yaml_use_count();
    {
      Simulator simulator;
      ok(simulator.setup(base.config()), simulator, "setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      ok(simulator.update_waveform(base.waveform()), simulator, "update_waveform");
      ok(simulator.update_receiver({}), simulator, "update_receiver");
      ok(simulator.update_beam({}), simulator, "update_beam");
      ok(simulator.update_antenna(base.config().antenna), simulator, "update_antenna");
      ok(simulator.update_platform(base.platforms.front().trajectory), simulator, "platform");
      ok(simulator.execute(), simulator, "execute");
      ok(simulator.execute(), simulator, "execute again");
      // In place: new targets, platform knots and chips.
      ok(simulator.update_targets({{Epoch{kEpoch}, times}, {&moved, 1}}), simulator, "targets");
      ok(simulator.update_platform(base.platforms.front().trajectory), simulator, "platform");
      sim::Waveform waveform = base.waveform();
      waveform.chips = chips;
      ok(simulator.update_waveform(waveform), simulator, "chips");
      ok(simulator.execute(), simulator, "execute in place");
      require(record_of(simulator).route == detail::Route::in_place, "the update was rebuilt");
      sim::DwellOutput output;
      ok(simulator.device_output(output), simulator, "device_output");
      ok(simulator.host_output(output), simulator, "host_output");
      double power = 0;
      ok(simulator.noise_power(power), simulator, "noise_power");
    }
    {
      // In place: a beam (analytic antennas) and a receiver gain.
      sim::SimulatorConfig config = base.config();
      config.antenna.transmit = {.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 0.9,
                                 .el_beamwidth_rad = 0.9,
                                 .power_gain = 1000.0};
      config.antenna.receive = config.antenna.transmit;
      config.receiver.gain = 2.0;
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup with a beam and a gain");
      ok(simulator.update_beam({0.1, 0.05}), simulator, "update_beam before the first dwell");
      ok(simulator.execute(), simulator, "execute with a beam");
      sim::Receiver receiver = config.receiver;
      receiver.gain = 3.0;
      ok(simulator.update_receiver(receiver), simulator, "update_receiver with a gain");
      ok(simulator.update_beam({-0.1, 0.0}), simulator, "update_beam");
      ok(simulator.execute(), simulator, "execute with a beam and a gain");
      require(record_of(simulator).route == detail::Route::in_place,
              "the beam and gain were rebuilt");
      // Rebuilt: another antenna (a receive array).
      static const std::vector<std::array<double, 3>> kRows{{0.0, -0.01, 0.0}, {0.0, 0.01, 0.0}};
      sim::Antenna antenna = config.antenna;
      antenna.array = sim::ReceiveArray{kRows, std::nullopt};
      ok(simulator.update_antenna(antenna), simulator, "update_antenna with an array");
      ok(simulator.execute(), simulator, "execute with another antenna");
      require(record_of(simulator).route == detail::Route::rebuilt, "the antenna was not rebuilt");
    }
    require(config::detail::yaml_use_count() == before,
            "the Simulator called into the YAML reader");
    // The counter does see YAML work.
    run_reference({}, 64, 1, 256);
    require(config::detail::yaml_use_count() > before, "the YAML reader was not counted");
  }

  // `tree` as text, every value exact (reals by their bits), entries in order.
  std::string tree_text(const ParamTree& tree) {
    switch (tree.kind()) {
      case ParamKind::null:
        return "null";
      case ParamKind::boolean:
        return tree.boolean() ? "true" : "false";
      case ParamKind::integer:
        return std::to_string(tree.integer());
      case ParamKind::real:
        return "r" + std::to_string(std::bit_cast<std::uint64_t>(tree.real()));
      case ParamKind::string:
        return "'" + std::string(tree.string()) + "'";
      case ParamKind::list: {
        std::string text = "[";
        for (const ParamTree& item : tree.items()) text += tree_text(item) + ",";
        return text + "]";
      }
      case ParamKind::object: {
        std::string text = "{";
        for (const auto& [key, value] : tree.entries()) text += key + ":" + tree_text(value) + ",";
        return text + "}";
      }
    }
    return "?";
  }

  // The capacity of `config` as setup() resolves it; `label` names a refusal.
  sim::Capacity resolved(const sim::SimulatorConfig& config, const std::string& label) {
    detail::ConfigData data;
    config::Error error{};
    require(is_ok(detail::own_config(config, data, error)),
            label + ": own_config refused at " + error.path + ": " + error.message);
    return data.capacity;
  }

  void capacity() {
    Base base;
    // Defaults: the configured pulse count and code length.
    sim::SimulatorConfig config = base.config();
    sim::Capacity value = resolved(config, "defaults");
    require(value.max_pulses == 64 && value.max_chips == 13, "the defaults do not resolve");
    const auto chips_of = [&](const std::function<void(sim::Waveform&)>& set,
                              std::int64_t max_chips) {
      sim::SimulatorConfig c = base.config();
      set(c.waveform);
      c.capacity.max_chips = max_chips;
      return resolved(c, "a waveform's code length").max_chips;
    };
    const auto barker13 = [](sim::Waveform& w) {
      w.family = sim::WaveformFamily::barker13;
      w.chip_duration_s = 1e-7;
    };
    const auto barker7 = [](sim::Waveform& w) {
      w.family = sim::WaveformFamily::barker;
      w.chip_count = 7;
      w.chip_duration_s = 1e-7;
    };
    const auto frank16 = [](sim::Waveform& w) {
      w.family = sim::WaveformFamily::polyphase;
      w.chip_count = 16;
      w.chip_duration_s = 1e-7;
    };
    const auto lfm = [](sim::Waveform& w) {
      w.family = sim::WaveformFamily::lfm;
      w.duration_s = 1e-6;
      w.bandwidth_hz = 5e6;
    };
    require(chips_of(barker13, 0) == 13 && chips_of(barker7, 0) == 7 &&
                chips_of(frank16, 0) == 16 && chips_of(lfm, 0) == 0,
            "a code length does not resolve");
    // A family without chips does not read max_chips: any value is kept as 0.
    require(chips_of(lfm, -5) == 0 && chips_of(lfm, 99) == 0, "an LFM pulse kept max_chips");
    // The bounds are accepted.
    require(chips_of(barker7, 13) == 13 && chips_of(barker13, 13) == 13 &&
                chips_of(frank16, 2147483647) == 2147483647 &&
                chips_of([](sim::Waveform&) {}, 2147483647) == 2147483647,
            "a bound of max_chips was refused");
    config.capacity.max_pulses = 2147483646;
    require(resolved(config, "max_pulses at its bound").max_pulses == 2147483646,
            "max_pulses at its bound");
    config.timing.history_pulses = 2;
    config.capacity.max_pulses = 2147483644;
    require(
        resolved(config, "max_pulses at its bound with history pulses").max_pulses == 2147483644,
        "max_pulses at its bound with history pulses");

    // Refusals by setup(), at their path, with nothing changed: a working Simulator stays.
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    const auto refused = [&](const std::function<void(sim::SimulatorConfig&)>& set,
                             const char* path,
                             const std::string& label) {
      sim::SimulatorConfig c = base.config();
      set(c);
      expect(simulator.setup(c), StatusCode::invalid_argument, simulator, path, label);
      std::printf("%s: refused at %s (%s)\n", label.c_str(), path, simulator.last_error().message);
    };
    refused([](sim::SimulatorConfig& c) { c.capacity.max_pulses = -1; },
            "capacity.max_pulses",
            "max_pulses -1");
    refused([](sim::SimulatorConfig& c) { c.capacity.max_pulses = 63; },
            "capacity.max_pulses",
            "max_pulses below the pulses");
    refused([](sim::SimulatorConfig& c) { c.capacity.max_pulses = 2147483647; },
            "capacity.max_pulses",
            "max_pulses 2^31-1");
    refused(
        [](sim::SimulatorConfig& c) {
          c.timing.history_pulses = 2;
          c.capacity.max_pulses = 2147483645;
        },
        "capacity.max_pulses",
        "max_pulses beyond the bound with history pulses");
    refused([](sim::SimulatorConfig& c) { c.capacity.max_chips = -1; },
            "capacity.max_chips",
            "max_chips -1");
    refused([](sim::SimulatorConfig& c) { c.capacity.max_chips = 12; },
            "capacity.max_chips",
            "max_chips below the chips");
    refused([](sim::SimulatorConfig& c) { c.capacity.max_chips = 2147483648; },
            "capacity.max_chips",
            "max_chips 2^31");
    refused(
        [&](sim::SimulatorConfig& c) {
          barker7(c.waveform);
          c.capacity.max_chips = 14;
        },
        "capacity.max_chips",
        "max_chips above 13 for a Barker code");
    refused(
        [&](sim::SimulatorConfig& c) {
          barker13(c.waveform);
          c.capacity.max_chips = 12;
        },
        "capacity.max_chips",
        "max_chips below 13 for barker13");
    refused(
        [&](sim::SimulatorConfig& c) {
          frank16(c.waveform);
          c.capacity.max_chips = 15;
        },
        "capacity.max_chips",
        "max_chips below a polyphase chip_count");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets after the refusals");
    ok(simulator.execute(), simulator, "dwell 1 after the refusals");
    same(typed_dwell(simulator),
         run_reference(dwell_overrides(1, kEpoch + 6400000, 64), 64, 1, 256).front(),
         "dwell 1 after the refused setups");

    // Set, they change no dwell, and the pipeline only by the waveform's chip_capacity.
    sim::SimulatorConfig reserved = base.config();
    reserved.capacity = {.max_pulses = 512, .max_chips = 64};
    const auto dwells = [&](const sim::SimulatorConfig& c) {
      Simulator s;
      ok(s.setup(c), s, "setup");
      ok(s.update_targets(base.targets()), s, "update_targets");
      std::vector<Dwell> out;
      for (int k = 0; k < 2; ++k) {
        ok(s.execute(), s, "execute");
        out.push_back(typed_dwell(s));
      }
      return out;
    };
    const std::vector<Dwell> reserved_dwells = dwells(reserved),
                             plain_dwells = dwells(base.config());
    for (std::size_t k = 0; k < plain_dwells.size(); ++k)
      same(reserved_dwells[k], plain_dwells[k], "dwell " + std::to_string(k) + " with a capacity");
    same(reserved_dwells[0], run_reference({}, 64, 1, 256).front(), "dwell 0 with a capacity");
    detail::ConfigData reserved_data, plain_data;
    config::Error error{};
    require(is_ok(detail::own_config(reserved, reserved_data, error)) &&
                is_ok(detail::own_config(base.config(), plain_data, error)),
            "own_config");
    detail::PipelineBuild reserved_build, plain_build;
    require(
        is_ok(
            detail::build_pipeline(reserved_data, {Epoch{kEpoch}, 1, 0}, reserved_build, error)) &&
            is_ok(detail::build_pipeline(plain_data, {Epoch{kEpoch}, 1, 0}, plain_build, error)),
        "build_pipeline");
    // max_chips 64 above the 13 chips adds the waveform's chip_capacity, and nothing else.
    plain_build.pipeline.find("models")
        ->find("waveform")
        ->find("params")
        ->set("chip_capacity", std::int64_t{64});
    require(reserved_build.nodes == plain_build.nodes + 1 &&
                reserved_build.models == plain_build.models &&
                tree_text(reserved_build.pipeline) == tree_text(plain_build.pipeline),
            "a capacity changed the pipeline tree other than the waveform's chip_capacity");
  }

  // The plausibility warnings in `text` (plausibility.cpp's phrases).
  std::size_t plausibility_warnings(const std::string& text) {
    std::size_t count = 0;
    for (const char* part : {"is below 1 MHz",
                             "past the next pulse",
                             "beyond the unambiguous range",
                             "outside the receive window",
                             "dechirped beat",
                             "no synthetic aperture"})
      for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1))
        ++count;
    return count;
  }

  // setup() warns of implausible values in the typed fields' names and refuses a target on
  // the radar; execute()'s builds do not run the checks.
  void plausibility() {
    Base base;
    Simulator simulator;
    // Setup's stderr: the warnings must number `count` and contain every part.
    const auto warns = [&](const sim::SimulatorConfig& config,
                           std::size_t count,
                           std::initializer_list<std::string> parts,
                           const std::string& label) {
      StderrCapture capture;
      ok(simulator.setup(config), simulator, label);
      const std::string text = capture.text();
      require(plausibility_warnings(text) == count,
              label + ": " + std::to_string(plausibility_warnings(text)) +
                  " plausibility warnings, expected " + std::to_string(count) + ": " + text);
      for (const std::string& part : parts)
        require(text.find(part) != std::string::npos,
                label + ": the warning does not contain '" + part + "': " + text);
    };

    // The reference configuration: a platform on knots and no targets yet (the build's
    // placeholders), a window within the PRI.
    warns(base.config(), 0, {}, "the reference configuration");

    sim::SimulatorConfig carrier = base.config();
    carrier.waveform.carrier_hz = 10;
    warns(carrier,
          1,
          {"waveform.carrier_hz: 10 Hz is below 1 MHz (a wavelength of 3e+07 m)"},
          "a carrier of 10 Hz");

    // 2 us + 256 / 20 MHz = 14.8 us of window against a 1 us PRI.
    sim::SimulatorConfig fast = base.config();
    fast.timing.prf_hz = 1.0e6;
    warns(fast,
          1,
          {"timing.samples: the receive window runs to 2218.46 m (timing.sample_delay_s to "
           "sample_delay_s + samples / sample_rate_hz), past the next pulse at 1 / "
           "timing.prf_hz = 1e-06 s (the unambiguous range, 149.896 m); with "
           "timing.history_pulses 0",
           "gate the window to the PRI with receiver.gate_s: [0, 1e-06] (such targets then "
           "vanish) or set timing.history_pulses with a window within the PRI (they then fold)"},
          "a window past the PRI");
    sim::SimulatorConfig gated = fast;
    gated.timing.sample_delay_s = 0;
    gated.receiver.gate_s = std::array<double, 2>{0.0, 1.0e-6};
    warns(gated, 0, {}, "a window gated to the PRI");
    const std::vector<double> pattern{1.0e-6, 3.0e-6};
    sim::SimulatorConfig staggered = base.config();
    staggered.timing.prf_hz = 0;
    staggered.timing.pri_pattern_s = pattern;
    warns(staggered,
          1,
          {"past the next pulse at the shortest interval of timing.pri_pattern_s = 1e-06 s",
           "receiver.gate_s: [0, 1e-06] (such targets then vanish)"},
          "a staggered window past its shortest interval");
    {
      StderrCapture capture;
      ok(simulator.setup(staggered), simulator, "staggered again");
      require(capture.text().find("set timing.history_pulses") == std::string::npos,
              "a staggered PRI, which has no history pulses, is told to set them");
    }

    // A static platform at the origin (no platforms) with plain targets in the configuration.
    std::vector<sim::PlainTarget> plain(1);
    plain[0].id = 1;
    plain[0].position_m = {5000.0, 0.0, 0.0};
    sim::SimulatorConfig scene = base.config();
    scene.platforms = {};
    scene.targets = sim::TargetUpdate{};
    scene.targets->plain = plain;
    warns(scene,
          1,
          {"targets.plain[0]: its echo at the first pulse, from 5000 m, falls outside the "
           "receive window, 299.792 to 2218.46 m (timing.sample_delay_s to sample_delay_s + "
           "samples / sample_rate_hz), so it is missing from the data; move the window with "
           "timing.sample_delay_s or widen it with timing.samples"},
          "a plain target beyond the window");
    plain[0].position_m = {500.0, 0.0, 0.0};
    warns(scene, 0, {}, "a plain target inside the window");
    // A target moving with the platform (a linear motion model): on the radar for the whole
    // collection. The Simulator's own check refuses only a target and a platform that stand
    // still.
    std::vector<sim::MotionModel> motions(1);
    motions[0].kind = sim::MotionKind::linear;
    motions[0].velocity_m_s = {5.0, 0.0, 0.0};
    std::vector<sim::Platform> moving(1);
    moving[0].motion = 0;
    sim::SimulatorConfig together = scene;
    together.motions = motions;
    together.platforms = moving;
    plain[0].position_m = {0.0, 0.0, 0.0};
    plain[0].velocity_m_s = {5.0, 0.0, 0.0};
    expect(simulator.setup(together),
           StatusCode::invalid_argument,
           simulator,
           "targets.plain[0]",
           "a plain target moving with the platform");
    require(std::strstr(simulator.last_error().message,
                        "the target is at the radar for the whole collection") != nullptr,
            std::string("the refusal of a target on the radar: ") + simulator.last_error().message);

    // An update that execute() applies is not checked: the PRF that warned at setup does not.
    ok(simulator.setup(base.config()), simulator, "setup for the update");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    sim::Timing timing = base.timing();
    timing.prf_hz = 1.0e6;
    ok(simulator.update_timing(timing), simulator, "update_timing");
    StderrCapture capture;
    ok(simulator.execute(), simulator, "the dwell with the update");
    const std::string text = capture.text();
    require(plausibility_warnings(text) == 0, "execute() ran the plausibility checks: " + text);
  }

  const std::map<std::string, std::function<void()>> kChecks{{"capacity.growth", growth},
                                                             {"refusal.coverage",
                                                              [] {
                                                                coverage();
                                                                coverage_from_next_dwell();
                                                              }},
                                                             {"refusal.unsupported", unsupported},
                                                             {"output.storage", storage},
                                                             {"state.broken", broken},
                                                             {"state.midway", midway},
                                                             {"state.prepare", prepare},
                                                             {"state.setup", setup_state},
                                                             {"state.reentrancy", reentrancy},
                                                             {"state.concurrent", concurrent},
                                                             {"state.device", device},
                                                             {"state.move", move},
                                                             {"yaml.none", yaml_none},
                                                             {"state.pending_error", pending_error},
                                                             {"state.late_writes", late_writes},
                                                             {"state.move_broken", move_broken},
                                                             {"refusal.identity", identity_limits},
                                                             {"refusal.updates", update_rules},
                                                             {"refusal.mode", mode_refusals},
                                                             {"refusal.plausibility", plausibility},
                                                             {"refusal.capacity", capacity}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }
