// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator in the SAR mode in the frequency domain (SampleDomain::frequency):
 * the stepped-frequency spotlight example against the Simulator, image formation from the
 * Simulator's output and collection description with the processing library, several rebuilt
 * dwells, a curved platform path, the ideal_fd waveform, the delay support and the geometry
 * pre-checks, explicit pulse times, and the refusals.
 *
 * The reference example is examples/synthetic-aperture-radar/spotlight-sar/config/
 * sar-fd-scenario.yaml (8 LFM pulses at 3 kHz, 33 frequency steps of 6.25 MHz about 10 GHz,
 * the platform along +x at 50 m/s, one target on the scene reference point (0, 1000, 0)).
 *
 * - sar_fd.example: the example expanded and reduced to its simulation stages (its imaging
 *   stage, writer and matched reference left out) against the Simulator with a typed linear
 *   platform (the scenario's own platform keys; byte equality required) and with the platform
 *   as one knot per pulse time with the linear positions and velocity (byte equality
 *   required); the same at 5000 m/s with the target at (7, 1003, 0) and 5 MHz steps; and the
 *   hand-written pipeline sar-fd.yaml (its run identity set to the Simulator's) against the
 *   Simulator (byte equality required). Each comparison prints the criterion that held and the
 *   largest IQ difference.
 * - sar_fd.image: the 5000 m/s case imaged outside the Simulator from host_output() and
 *   collection() alone: each pulse's history times the conjugate spectrum of the LFM pulse
 *   (computed on the host), curf_derive_sar_range_sampling from the description's axis,
 *   curf_sar_range_compress and curf_backproject with the description's phase centers and
 *   scene reference point on a 61 x 61 grid of 0.05 m pixels with the target on pixel
 *   (25, 25). The peak must lie within one pixel of it in each axis; a scene reference point
 *   displaced by 20 m and the positions of a static platform must each leave the target pixel
 *   below half the correct peak.
 * - sar_fd.dwells: three dwells with receiver noise, the platform's and the target's knots
 *   given per dwell: dwells 1 and 2 rebuilt ("a stepped-FD timeline cannot restart"), each
 *   equal byte for byte to the example's scenario configured for it (epoch, collection ID, the
 *   transmission IDs moved by k times the largest, the platform's position at the epoch); the
 *   pulse_info() IDs those IDs, no transmission ID and no complex sample value repeated across
 *   the dwells. The same three dwells with a typed linear platform (its motion reference at the
 *   first dwell's start, so the Simulator writes the SRP Doppler of the later dwells) against
 *   the same scenarios, byte for byte. Prints the wall time of setup() and of each dwell.
 * - sar_fd.curved: the platform on a curved path (one knot per pulse, a lateral acceleration):
 *   the dwell runs (the pipeline certifies the Simulator's SRP Doppler), each Doppler value
 *   lies in the certified interval of fd_sar_support.hpp at the knot's pose, and the dwell
 *   equals, byte for byte, the expanded scenario with its platform replaced by the same sampled
 *   platform and its sar_afdop by the Simulator's values.
 * - sar_fd.hermite: the same curved pass on knots every 1 ms from -1 ms to 4 ms, so five of the
 *   eight pulses fall between knots (the cubic Hermite branch of the platform model and of the
 *   Simulator's poses): each Doppler value lies in the certified interval of fd_sar::doppler at
 *   the Simulator's pose of its pulse, and the dwell equals, byte for byte, the expanded
 *   scenario with the same sampled platform and the Simulator's sar_afdop.
 * - sar_fd.ideal: the ideal_fd waveform, without and with receiver noise (its bandwidth the
 *   steps over the pulse energy), against the scenario with
 *   `waveform: {family: ideal_fd, pulse_energy: 2.0e-6}`, byte for byte.
 * - sar_fd.support: a dwell without targets runs and reports the delay support [0, 0]; a target
 *   whose delay leaves the support and a pulse on the scene reference point are refused by
 *   execute() (at "targets.targets[0]" and "sar.scene_reference_m") with the Simulator still
 *   usable; the description's frequency-domain fields; a scene reference point at the origin
 *   with the platform on knots elsewhere sets up and runs; knots that begin after the first
 *   pulse with the first one on that reference point set up, the dwell is refused at its
 *   coverage ("platform.times"), and covering knots then run.
 * - sar_fd.explicit: the generated pulse times given explicitly give the generated dwell, byte
 *   for byte, with the same next dwell.
 * - sar_fd.refusals: each frequency-domain refusal with its code and path, at setup() or
 *   through an update at execute(), on a Simulator that keeps running.
 * - sar_fd.initial: the example's target in SimulatorConfig::targets (typed linear platform,
 *   and on knots at 5000 m/s with 5 MHz steps): the first dwell runs the pipeline setup()
 *   prepared and equals, byte for byte, setup() without it followed by update_targets() and the
 *   example; its description reports the declared delay support (-1 us, 1 us), not the [0, 0]
 *   of a dwell without targets. A configuration target outside the delay support is refused by
 *   setup() ("targets.targets[0]"), and the Simulator sets up and runs afterwards.
 */
#include <curf/signal/sar.h>
#include <dlpack/dlpack.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <curf/simulation/sar/fd_sar_support.hpp>
#include <functional>
#include <map>
#include <numbers>
#include <set>

#include "example.hpp"
#include "initial.hpp"
#include "internal.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using Vec3 = std::array<double, 3>;

  constexpr const char* kScenario =
      "examples/synthetic-aperture-radar/spotlight-sar/config/sar-fd-scenario.yaml";
  constexpr const char* kPipeline =
      "examples/synthetic-aperture-radar/spotlight-sar/config/sar-fd.yaml";
  constexpr std::int64_t kSpotlightEpoch = 1300000000000000000;
  constexpr double kPrf = 3000.0;
  constexpr std::int64_t kPulses = 8, kSteps = 33;
  constexpr double kSpeedOfLight = 299792458.0;
  const Vec3 kSrp{0.0, 1000.0, 0.0};

  double seconds_between(std::chrono::steady_clock::time_point a,
                         std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
  }

  // One knot at each pulse time k * (1 / PRF) after `reference`: x0 + v t along +x, plus
  // 0.5 a t^2 along +y (a curved path when a is not 0), with the velocity given.
  struct Pass {
    std::vector<double> times;
    std::vector<Vec3> position, velocity;
    Epoch reference{};
    Pass(Epoch start, double x0_m, double speed_m_s, double lateral_m_s2 = 0.0) : reference(start) {
      for (std::int64_t k = 0; k < kPulses; ++k) {
        const double t = static_cast<double>(k) * (1.0 / kPrf);
        times.push_back(t);
        position.push_back({x0_m + speed_m_s * t, 0.0 + 0.5 * lateral_m_s2 * t * t, 0.0 + 0.0 * t});
        velocity.push_back({speed_m_s, lateral_m_s2 * t, 0.0});
      }
    }
    Pass(const Pass&) = delete;
    Pass& operator=(const Pass&) = delete;
    sim::PlatformTrajectory trajectory() const {
      return {{reference, times}, position, velocity, {}};
    }
  };

  // One static point target on two knots over the dwell after `reference`.
  struct Still {
    std::vector<double> times;
    std::vector<Vec3> position, velocity;
    std::vector<sim::TargetTrajectory> targets;
    Epoch reference{};
    Still(Epoch start, const Vec3& at)
        : times{0.0, static_cast<double>(kPulses - 1) * (1.0 / kPrf)},
          position{at, at},
          velocity{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}},
          reference(start) {
      sim::TargetTrajectory target;
      target.id = 1;
      target.position_m = position;
      target.velocity_m_s = velocity;
      targets = {target};
    }
    Still(const Still&) = delete;
    Still& operator=(const Still&) = delete;
    sim::TargetUpdate update() const { return {{reference, times}, targets}; }
  };

  enum class Platform : std::uint8_t { linear, knots };

  // The stepped-frequency spotlight example as a typed configuration.
  struct Spotlight {
    std::vector<std::int64_t> ids{7000000001,
                                  7000000012,
                                  7000000023,
                                  7000000034,
                                  7000000045,
                                  7000000056,
                                  7000000067,
                                  7000000078};
    double speed_m_s, step_hz;
    Pass pass;
    Still target;
    std::vector<sim::Platform> platforms;
    std::vector<sim::MotionModel> motions;
    bool noise = false;

    Spotlight(double speed,
              const Vec3& target_m,
              double step,
              Platform kind,
              bool with_noise = false)
        : speed_m_s(speed),
          step_hz(step),
          pass(Epoch{kSpotlightEpoch}, 0.0, speed),
          target(Epoch{kSpotlightEpoch}, target_m),
          noise(with_noise) {
      sim::Platform platform;
      platform.entity_id = 7;
      if (kind == Platform::knots) {
        platform.trajectory = pass.trajectory();
      } else {
        sim::MotionModel line;
        line.velocity_m_s = {speed, 0.0, 0.0};
        motions = {line};
        platform.motion = 0;
      }
      platforms = {platform};
    }
    Spotlight(const Spotlight&) = delete;
    Spotlight& operator=(const Spotlight&) = delete;

    sim::Timing timing() const {
      sim::Timing value;
      value.prf_hz = kPrf;
      value.pulses = kPulses;
      value.samples = kSteps;
      value.transmission_ids = ids;
      value.first_window = 1000000;
      value.collection_id = 282195190;
      return value;
    }
    sim::Waveform waveform() const {
      sim::Waveform value;
      value.carrier_hz = 10.0e9;
      value.peak_power_w = 1.0;
      value.family = sim::WaveformFamily::lfm;
      value.duration_s = 2.0e-6;
      value.bandwidth_hz = 2.0e8;
      return value;
    }
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.mode = sim::Mode::sar;
      value.domain = sim::SampleDomain::frequency;
      value.timing = timing();
      value.waveform = waveform();
      if (noise) value.receiver.noise = sim::Noise{};
      value.platforms = platforms;
      value.motions = motions;
      value.scene.max_targets = 1;
      value.scene.rcs_seed = 1;
      value.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
      value.advanced.pulses_per_block = 2;
      value.epoch = Epoch{kSpotlightEpoch};
      value.sar.scene_reference_m = kSrp;
      value.sar.frequency_step_hz = step_hz;
      return value;
    }
  };

  Example derived(const std::string& label, const std::string& text) {
    Example example = example_from_scenario_text(label, text);
    return example;
  }

  // The example's scenario text with the platform speed, the target and the step changed,
  // and receiver noise when `noise`.
  std::string spotlight_text(double speed_m_s, const Vec3& target_m, double step_hz, bool noise) {
    std::string text = read_file(repository_path(kScenario));
    text =
        replaced(text, "velocity_m_s: [50, 0, 0]", "velocity_m_s: [" + real(speed_m_s) + ", 0, 0]");
    text = replaced(text,
                    "position_m: [0, 1000, 0], coefficient",
                    "position_m: [" + real(target_m[0]) + ", " + real(target_m[1]) + ", " +
                        real(target_m[2]) + "], coefficient");
    text = replaced(text, "frequency_step_hz: 6.25e6", "frequency_step_hz: " + real(step_hz));
    if (noise)
      text = replaced(text,
                      "phase_policy: reset}\n",
                      "phase_policy: reset}\n  receiver: {noise: {}}\n");
    return text;
  }

  // Dwell k's scenario: its epoch, collection ID, the IDs moved by `offset`, the platform at
  // `x0` (its position at the epoch).
  std::string dwell_text(const Spotlight& spotlight,
                         const Vec3& target_m,
                         Epoch epoch,
                         std::int64_t k,
                         std::int64_t offset,
                         double x0) {
    std::string text = spotlight_text(spotlight.speed_m_s, target_m, spotlight.step_hz, true);
    std::string ids = "[";
    for (std::size_t i = 0; i < spotlight.ids.size(); ++i)
      ids += (i ? ", " : "") + std::to_string(spotlight.ids[i] + offset);
    ids += "]";
    text = replaced(text,
                    "epoch_gps_ns: 1300000000000000000",
                    "epoch_gps_ns: " + std::to_string(epoch.gps_ns));
    text = replaced(text,
                    "collection_id: 282195190",
                    "collection_id: " + std::to_string(282195190 + k));
    text = replaced(text,
                    "transmission_ids: [7000000001, 7000000012, 7000000023, 7000000034, "
                    "7000000045, 7000000056, 7000000067, 7000000078]",
                    "transmission_ids: " + ids);
    return replaced(text,
                    "platform: {entity_id: 7,",
                    "platform: {entity_id: 7, position_m: [" + real(x0) + ", 0, 0],");
  }

  Dwell simulator_dwell(const Spotlight& spotlight) {
    return run_simulator(spotlight.config(), [&](Simulator& simulator) {
      ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
    });
  }

  // `comparison` holds; byte equality when `bytes`.
  void hold(const Comparison& comparison, const std::string& label, bool bytes) {
    require_agreement(comparison, label);
    if (bytes)
      require(comparison.agreement == Agreement::bytes,
              label + ": the Simulator's dwell is not byte for byte the example's");
  }

  // A pipeline example with the Simulator's run identity: execution.run_id and each block's
  // scenario_id and scene_version 1 (the run context of run_example).
  Example pipeline_example(const char* file) {
    Example example = example_from_pipeline(file);
    ParamTree execution = *example.pipeline.find("execution");
    execution.set("run_id", std::int64_t{1});
    ParamTree blocks = ParamTree::list();
    for (const ParamTree& block : execution.find("blocks")->items()) {
      ParamTree copy = block;
      copy.set("scenario_id", std::int64_t{1});
      copy.set("scene_version", std::int64_t{1});
      blocks.push(copy);
    }
    execution.set("blocks", blocks);
    example.pipeline.set("execution", execution);
    return example;
  }

  // ------------------------------------------------------------------------------------------
  // sar_fd.example

  void example() {
    const Example literal = example_from_scenario(kScenario);
    std::string dropped;
    for (const std::string& stage : literal.dropped) dropped += " " + stage;
    std::printf("dropped stages:%s\n", dropped.c_str());
    require(literal.dropped.size() == 2 &&
                literal.pipeline.find("models")->find("reference") == nullptr,
            "the imaging stage, the writer and the matched reference were not left out");
    const Dwell reference = run_example(literal);
    for (const Platform kind : {Platform::linear, Platform::knots}) {
      const Spotlight slow(50.0, kSrp, 6.25e6, kind);
      const Dwell typed = simulator_dwell(slow);
      signal_present(typed, "the 50 m/s dwell");
      hold(compare(typed, reference),
           std::string("sar-fd-scenario.yaml against the Simulator, ") +
               (kind == Platform::linear ? "typed linear platform" : "platform on knots"),
           true);
    }
    const Vec3 target{7.0, 1003.0, 0.0};
    const Dwell fast = run_example(derived("sar-fd-scenario.yaml at 5000 m/s, 5 MHz",
                                           spotlight_text(5000.0, target, 5.0e6, false)));
    for (const Platform kind : {Platform::linear, Platform::knots}) {
      const Spotlight quick(5000.0, target, 5.0e6, kind);
      const Dwell typed = simulator_dwell(quick);
      signal_present(typed, "the 5000 m/s dwell");
      hold(compare(typed, fast),
           std::string("sar-fd-scenario.yaml at 5000 m/s against the Simulator, ") +
               (kind == Platform::linear ? "typed linear platform" : "platform on knots"),
           true);
    }
    // The hand-written pipeline of the same collection (its run identity set to the
    // Simulator's): a transmit loss of 1, a receive effect with the noise off, and its own
    // per-pulse SRP and support rows.
    const Example pipeline = pipeline_example(kPipeline);
    const Spotlight slow(50.0, kSrp, 6.25e6, Platform::linear);
    hold(compare(simulator_dwell(slow), run_example(pipeline)),
         "sar-fd.yaml against the Simulator",
         true);
  }

  // ------------------------------------------------------------------------------------------
  // sar_fd.image

  enum class Formation : std::uint8_t {
    correct,
    displaced_reference,  ///< the scene reference point moved 20 m along x
    static_platform       ///< every pulse at the first pulse's phase centers
  };

  constexpr std::int64_t kGrid = 61, kTargetPixel = 25;
  constexpr double kPixel = 0.05;

  template <class T>
  struct Managed {
    T* data = nullptr;
    explicit Managed(std::size_t count) {
      void* memory = nullptr;
      require(cudaMallocManaged(&memory, count * sizeof(T)) == cudaSuccess, "cudaMallocManaged");
      data = static_cast<T*>(memory);
    }
    ~Managed() { (void)cudaFree(data); }
    Managed(const Managed&) = delete;
    Managed& operator=(const Managed&) = delete;
  };

  DLTensor tensor(void* data, DLDataType type, std::int64_t* shape) {
    return {data, {kDLCUDAManaged, 0}, 2, type, shape, nullptr, 0};
  }

  // W(nu) = integral of u(t) exp(-i 2 pi nu t) dt of the LFM pulse u(t) = exp(i 2 pi (0.5
  // (B / T) t^2 - 0.5 B t)) on [0, T): a midpoint sum of 40000 nodes.
  std::complex<double> lfm_spectrum(const sim::Waveform& w, double nu_hz) {
    constexpr int kNodes = 40000;
    constexpr double two_pi = 2 * std::numbers::pi;
    const double step_s = w.duration_s / kNodes;
    std::complex<double> sum{};
    for (int n = 0; n < kNodes; ++n) {
      const double t = (n + 0.5) * step_s;
      const double cycles =
          0.5 * (w.bandwidth_hz / w.duration_s) * t * t - 0.5 * w.bandwidth_hz * t - nu_hz * t;
      sum += std::polar(1.0, two_pi * std::fmod(cycles, 1.0));
    }
    return sum * step_s;
  }

  // The image of one dwell from its samples `iq` ([1, pulses, frequencies]) and its
  // description alone: the history times conj(W), range compression and backprojection.
  std::vector<double> form(const std::vector<std::complex<float>>& iq,
                           const sim::SarDescription& d,
                           const Vec3& target_m,
                           Formation formation) {
    require(
        d.domain == sim::SampleDomain::frequency && d.waveform.family == sim::WaveformFamily::lfm,
        "the image test takes an LFM pulse in the frequency domain");
    const auto pulses = static_cast<std::size_t>(d.pulses);
    const auto samples = static_cast<std::size_t>(d.samples);
    std::vector<std::complex<double>> reference(samples);
    for (std::size_t k = 0; k < samples; ++k)
      reference[k] = std::conj(lfm_spectrum(d.waveform,
                                            d.first_frequency_hz +
                                                static_cast<double>(k) * d.frequency_step_hz -
                                                d.waveform.carrier_hz));
    Vec3 srp = d.scene_reference_m;
    if (formation == Formation::displaced_reference) srp[0] += 20.0;
    Managed<std::complex<float>> history(pulses * samples);
    Managed<double> transmitters(pulses * 3), receivers(pulses * 3), references(pulses * 3);
    for (std::size_t p = 0; p < pulses; ++p) {
      const std::size_t row = formation == Formation::static_platform ? 0 : p;
      for (std::size_t k = 0; k < samples; ++k)
        history.data[p * samples + k] =
            std::complex<float>(std::complex<double>(iq[p * samples + k]) * reference[k]);
      for (std::size_t j = 0; j < 3; ++j) {
        transmitters.data[3 * p + j] = d.transmit_position_m[row][j];
        receivers.data[3 * p + j] = d.receive_position_m[row][j];
        references.data[3 * p + j] = srp[j];
      }
    }
    constexpr std::int64_t kProfile = 1024;
    curf_sar_range_profile_sampling sampling{};
    require(curf_derive_sar_range_sampling(&sampling,
                                           d.first_frequency_hz,
                                           d.frequency_step_hz,
                                           d.samples,
                                           kProfile,
                                           nullptr) == CURF_SUCCESS,
            "curf_derive_sar_range_sampling");
    Managed<std::complex<float>> profiles(pulses * kProfile), image(kGrid * kGrid);
    std::int64_t history_shape[]{d.pulses, d.samples}, profile_shape[]{d.pulses, kProfile},
        position_shape[]{d.pulses, 3}, image_shape[]{kGrid, kGrid};
    const DLDataType c64{kDLComplex, 64, 1}, f64{kDLFloat, 64, 1};
    const DLTensor input = tensor(history.data, c64, history_shape),
                   profile = tensor(profiles.data, c64, profile_shape),
                   tx = tensor(transmitters.data, f64, position_shape),
                   rx = tensor(receivers.data, f64, position_shape),
                   srp_rows = tensor(references.data, f64, position_shape),
                   output = tensor(image.data, c64, image_shape);
    curf_image_grid grid{};
    grid.frame.frame_type = CURF_COORDINATE_FRAME_SCENE_LOCAL;
    grid.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
    grid.origin_m[0] = target_m[0] - kTargetPixel * kPixel;
    grid.origin_m[1] = target_m[1] - kTargetPixel * kPixel;
    grid.origin_m[2] = target_m[2];
    grid.row_step_m[1] = kPixel;
    grid.column_step_m[0] = kPixel;
    grid.rows = grid.columns = kGrid;
    cudaStream_t stream = nullptr;
    require(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate");
    const curf_status compressed = curf_sar_range_compress(&input,
                                                           nullptr,
                                                           &profile,
                                                           nullptr,
                                                           kProfile,
                                                           CURF_FFT_FORWARD,
                                                           stream,
                                                           nullptr);
    const curf_backprojection_config config{CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                            CURF_BACKPROJECTION_DIRECT_FP64,
                                            0};
    const curf_status formed =
        compressed == CURF_SUCCESS
            ? curf_backproject_configured(&profile,
                                          &tx,
                                          &rx,
                                          &srp_rows,
                                          nullptr,
                                          &grid,
                                          &output,
                                          sampling.range_spacing_m,
                                          sampling.range_origin_m,
                                          sampling.phase_reference_frequency_hz,
                                          &config,
                                          stream,
                                          nullptr)
            : compressed;
    const cudaError_t synchronized = cudaStreamSynchronize(stream);
    (void)cudaStreamDestroy(stream);
    require(compressed == CURF_SUCCESS, "curf_sar_range_compress");
    require(formed == CURF_SUCCESS, "curf_backproject_configured");
    require(synchronized == cudaSuccess, "the image formation failed on the device");
    std::vector<double> magnitude(kGrid * kGrid);
    for (std::size_t i = 0; i < magnitude.size(); ++i)
      magnitude[i] = std::abs(std::complex<double>(image.data[i]));
    return magnitude;
  }

  void image() {
    const Vec3 target{7.0, 1003.0, 0.0};
    const Spotlight spotlight(5000.0, target, 5.0e6, Platform::knots);
    Simulator simulator;
    ok(simulator.setup(spotlight.config()), simulator, "setup");
    ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "execute");
    sim::DwellOutput output;
    ok(simulator.host_output(output), simulator, "host_output");
    sim::SarDescription description;
    ok(simulator.collection(description), simulator, "collection");
    require(output.channels == 1 && output.pulses == description.pulses &&
                output.samples == description.samples,
            "the output's shape differs from the description");
    const auto* first = static_cast<const std::complex<float>*>(output.data);
    const std::vector<std::complex<float>> iq(
        first,
        first + static_cast<std::size_t>(output.pulses * output.samples));

    const std::vector<double> focused = form(iq, description, target, Formation::correct);
    const auto peak_at = std::max_element(focused.begin(), focused.end());
    const auto index = static_cast<std::int64_t>(peak_at - focused.begin());
    const std::int64_t row = index / kGrid, column = index % kGrid;
    const double peak = *peak_at;
    std::printf(
        "image peak %.6g at row %lld (range), column %lld (cross-range); target pixel (25, 25) "
        "holds %.6g\n",
        peak,
        static_cast<long long>(row),
        static_cast<long long>(column),
        focused[kTargetPixel * kGrid + kTargetPixel]);
    require(peak > 0 && std::abs(row - kTargetPixel) <= 1 && std::abs(column - kTargetPixel) <= 1,
            "the target does not focus within one pixel of (25, 25)");
    for (const auto& [formation, name] :
         {std::pair{Formation::displaced_reference, "a scene reference point displaced by 20 m"},
          std::pair{Formation::static_platform, "the positions of a static platform"}}) {
      const std::vector<double> wrong = form(iq, description, target, formation);
      const double ratio = wrong[kTargetPixel * kGrid + kTargetPixel] / peak;
      std::printf("control, %s: target pixel at %.4f of the correct peak (its own peak %.4f)\n",
                  name,
                  ratio,
                  *std::max_element(wrong.begin(), wrong.end()) / peak);
      require(ratio < 0.5, std::string("the image focused with ") + name);
    }
  }

  // ------------------------------------------------------------------------------------------
  // sar_fd.dwells

  void dwells() {
    const Vec3 target{7.0, 1003.0, 0.0};
    const Spotlight spotlight(5000.0, target, 5.0e6, Platform::knots, true);
    const std::int64_t largest = spotlight.ids.back();
    Simulator simulator;
    const auto setup_begin = std::chrono::steady_clock::now();
    ok(simulator.setup(spotlight.config()), simulator, "setup");
    const auto setup_end = std::chrono::steady_clock::now();
    std::printf("setup: %.1f ms\n", 1e3 * seconds_between(setup_begin, setup_end));
    std::vector<Dwell> dwells;
    std::set<std::int64_t> transmissions;
    for (std::int64_t k = 0; k < 3; ++k) {
      sim::NextDwell next;
      ok(simulator.next_dwell(next), simulator, "next_dwell");
      const double x0 = 5000.0 * (static_cast<double>(next.start.gps_ns - kSpotlightEpoch) * 1e-9);
      const Pass pass(next.start, x0, 5000.0);
      const Still still(next.start, target);
      ok(simulator.update_platform(pass.trajectory()), simulator, "update_platform");
      ok(simulator.update_targets(still.update()), simulator, "update_targets");
      const auto begin = std::chrono::steady_clock::now();
      ok(simulator.execute(), simulator, "dwell " + std::to_string(k));
      const auto end = std::chrono::steady_clock::now();
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      std::printf("dwell %lld: %.1f ms, route %s (%s)\n",
                  static_cast<long long>(k),
                  1e3 * seconds_between(begin, end),
                  record.route == detail::Route::rebuilt ? "rebuilt" : "not rebuilt",
                  record.reason.c_str());
      if (k > 0)
        require(record.route == detail::Route::rebuilt &&
                    record.reason == "a stepped-FD timeline cannot restart for a next collection",
                "dwell " + std::to_string(k) + " was not rebuilt for the stepped-FD timeline");
      const Dwell typed = typed_dwell(simulator);
      const std::int64_t offset = k * largest;
      for (std::size_t p = 0; p < typed.pulse_info.size(); ++p) {
        require(typed.pulse_info[p].transmission_id == spotlight.ids[p] + offset,
                "dwell " + std::to_string(k) + ": pulse " + std::to_string(p) +
                    " has another transmission ID");
        require(transmissions.insert(typed.pulse_info[p].transmission_id).second,
                "a transmission ID repeats across the dwells");
      }
      const Comparison comparison =
          compare(typed,
                  run_example(derived("dwell " + std::to_string(k),
                                      dwell_text(spotlight, target, next.start, k, offset, x0)),
                              kSpotlightEpoch));
      hold(comparison,
           "dwell " + std::to_string(k) + " against the scenario configured for it",
           true);
      dwells.push_back(typed);
    }
    std::set<std::uint64_t> values;
    std::size_t repeated = 0, count = 0;
    for (const Dwell& dwell : dwells) {
      std::set<std::uint64_t> own;
      for (std::size_t i = 0; i + 8 <= dwell.iq.size(); i += 8) {
        std::uint64_t value = 0;
        std::memcpy(&value, dwell.iq.data() + i, 8);
        repeated += values.count(value);
        own.insert(value);
        ++count;
      }
      values.insert(own.begin(), own.end());
    }
    require(dwells[0].noise_power > 0 && repeated == 0,
            std::to_string(repeated) + " sample values repeat across the dwells");
    std::printf("three dwells: no transmission ID and none of %zu sample values repeats\n", count);

    // A typed linear platform: its motion reference is the first dwell's start, so the later
    // dwells' SRP Doppler is the Simulator's; each dwell against the same scenarios.
    const Spotlight linear(5000.0, target, 5.0e6, Platform::linear, true);
    Simulator moving;
    ok(moving.setup(linear.config()), moving, "setup, linear platform");
    for (std::int64_t k = 0; k < 3; ++k) {
      sim::NextDwell next;
      ok(moving.next_dwell(next), moving, "next_dwell");
      const double x0 = 5000.0 * (static_cast<double>(next.start.gps_ns - kSpotlightEpoch) * 1e-9);
      const Still still(next.start, target);
      ok(moving.update_targets(still.update()), moving, "update_targets");
      ok(moving.execute(), moving, "linear platform, dwell " + std::to_string(k));
      const Comparison comparison =
          compare(typed_dwell(moving),
                  run_example(derived("linear dwell " + std::to_string(k),
                                      dwell_text(linear, target, next.start, k, k * largest, x0)),
                              kSpotlightEpoch));
      hold(
          comparison,
          "linear platform, dwell " + std::to_string(k) + " against the scenario configured for it",
          true);
    }
  }

  // ------------------------------------------------------------------------------------------
  // sar_fd.curved

  // The expanded 5000 m/s scenario with its platform replaced by the sampled model on `path`
  // and its SRP Doppler by `doppler`.
  Dwell sampled_reference(const Vec3& target,
                          const sim::PlatformTrajectory& path,
                          const std::vector<double>& doppler) {
    Example edited = derived("sar-fd-scenario.yaml at 5000 m/s, a sampled platform",
                             spotlight_text(5000.0, target, 5.0e6, false));
    ParamTree models = *edited.pipeline.find("models");
    ParamTree platform = ParamTree::object();
    platform.set("type", "curf.simulation.platform.sampled");
    ParamTree params = ParamTree::object();
    params.set("entity_id", std::int64_t{7});
    params.set("epoch_gps_ns", path.times.reference.gps_ns);
    ParamTree times = ParamTree::list(), positions = ParamTree::list(),
              velocities = ParamTree::list();
    for (std::size_t k = 0; k < path.times.times_s.size(); ++k) {
      times.push(path.times.times_s[k]);
      positions.push(
          ParamTree::list({path.position_m[k][0], path.position_m[k][1], path.position_m[k][2]}));
      velocities.push(ParamTree::list(
          {path.velocity_m_s[k][0], path.velocity_m_s[k][1], path.velocity_m_s[k][2]}));
    }
    params.set("times_s", times);
    params.set("positions_m", positions);
    params.set("velocities_m_s", velocities);
    platform.set("params", params);
    models.set("platform", platform);
    ParamTree timeline = *models.find("timeline");
    ParamTree timeline_params = *timeline.find("params");
    ParamTree values = ParamTree::list();
    for (const double value : doppler) values.push(value);
    timeline_params.set("sar_afdop", values);
    timeline.set("params", timeline_params);
    models.set("timeline", timeline);
    edited.pipeline.set("models", models);
    return run_example(edited);
  }

  void curved() {
    const Vec3 target{7.0, 1003.0, 0.0};
    const Spotlight spotlight(5000.0, target, 5.0e6, Platform::knots);
    const Pass bend(Epoch{kSpotlightEpoch}, 0.0, 5000.0, 2.0e5);
    std::vector<sim::Platform> platforms = spotlight.platforms;
    platforms[0].trajectory = bend.trajectory();
    sim::SimulatorConfig config = spotlight.config();
    config.platforms = platforms;
    const Dwell typed = run_simulator(config, [&](Simulator& simulator) {
      ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
    });
    signal_present(typed, "the curved path");

    // The Simulator's SRP Doppler, each inside the certified interval at its knot's pose.
    detail::ConfigData data;
    config::Error error{};
    require(is_ok(detail::own_config(config, data, error)), "own_config");
    const std::vector<double> doppler =
        detail::fd_doppler(data, {Epoch{kSpotlightEpoch}, 282195190, 0, Epoch{kSpotlightEpoch}});
    require(doppler.size() == static_cast<std::size_t>(kPulses), "one Doppler value per pulse");
    double straight_largest = 0;
    for (std::size_t p = 0; p < doppler.size(); ++p) {
      const fd_sar::Row row{bend.position[p],
                            bend.position[p],
                            kSrp,
                            bend.velocity[p],
                            bend.velocity[p]};
      fd_sar::Interval rate{};
      require(is_ok(fd_sar::doppler(row, rate)) && fd_sar::contains(rate, doppler[p]),
              "pulse " + std::to_string(p) + ": the Doppler value is not certified");
      // The straight line's value (the scenario's), for the record.
      const fd_sar::Row line{spotlight.pass.position[p],
                             spotlight.pass.position[p],
                             kSrp,
                             spotlight.pass.velocity[p],
                             spotlight.pass.velocity[p]};
      fd_sar::Interval straight{};
      require(is_ok(fd_sar::doppler(line, straight)), "the straight line's Doppler");
      straight_largest =
          std::max(straight_largest, std::abs(doppler[p] - 0.5 * (straight.lo + straight.hi)));
    }
    std::printf(
        "curved path: every SRP Doppler certified; largest difference from the straight "
        "line's %.3g s/s\n",
        straight_largest);

    // The expanded scenario with the same sampled platform and the Simulator's Doppler.
    hold(compare(typed, sampled_reference(target, bend.trajectory(), doppler)),
         "the curved path against the scenario with the same sampled platform and Doppler",
         true);
  }

  // ------------------------------------------------------------------------------------------
  // sar_fd.hermite

  // The 5000 m/s pass curved by 2e5 m/s^2 on knots every 1 ms from -1 ms to 4 ms: the pulses
  // (every 1/3 ms) fall between knots, so the platform model and the Simulator's poses take
  // the cubic Hermite branch.
  void hermite() {
    const Vec3 target{7.0, 1003.0, 0.0};
    const Spotlight spotlight(5000.0, target, 5.0e6, Platform::knots);
    std::vector<double> times;
    std::vector<Vec3> position, velocity;
    for (int k = -1; k <= 4; ++k) {
      const double t = 1.0e-3 * k;
      times.push_back(t);
      position.push_back({5000.0 * t, 0.5 * 2.0e5 * t * t, 0.0});
      velocity.push_back({5000.0, 2.0e5 * t, 0.0});
    }
    const sim::PlatformTrajectory path{{Epoch{kSpotlightEpoch}, times}, position, velocity, {}};
    std::vector<sim::Platform> platforms = spotlight.platforms;
    platforms[0].trajectory = path;
    sim::SimulatorConfig config = spotlight.config();
    config.platforms = platforms;
    const Dwell typed = run_simulator(config, [&](Simulator& simulator) {
      ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
    });
    signal_present(typed, "the knots between pulses");
    detail::ConfigData data;
    config::Error error{};
    require(is_ok(detail::own_config(config, data, error)), "own_config");
    const detail::DwellIdentity identity{Epoch{kSpotlightEpoch},
                                         282195190,
                                         0,
                                         Epoch{kSpotlightEpoch}};
    const std::vector<double> doppler = detail::fd_doppler(data, identity);
    std::vector<detail::FdPose> poses;
    std::size_t outside = 0;
    require(is_ok(detail::fd_platform_poses(data, identity, poses, outside)) &&
                poses.size() == static_cast<std::size_t>(kPulses),
            "the platform's poses at the pulses");
    std::size_t between = 0;
    for (std::size_t p = 0; p < poses.size(); ++p) {
      const double t = static_cast<double>(p) * (1.0 / kPrf);
      between += std::find(times.begin(), times.end(), t) == times.end();
      const fd_sar::Row row{poses[p].position_m,
                            poses[p].position_m,
                            kSrp,
                            poses[p].velocity_m_s,
                            poses[p].velocity_m_s};
      fd_sar::Interval rate{};
      require(is_ok(fd_sar::doppler(row, rate)) && fd_sar::contains(rate, doppler[p]),
              "pulse " + std::to_string(p) + ": the Doppler value is not certified");
    }
    require(between >= 5, "fewer than 5 pulses fall between knots");
    std::printf("knots every 1 ms: %zu of %lld pulses between knots, every SRP Doppler certified\n",
                between,
                static_cast<long long>(kPulses));
    hold(compare(typed, sampled_reference(target, path, doppler)),
         "knots between the pulses against the scenario with the same sampled platform and "
         "Doppler",
         true);
  }

  // ------------------------------------------------------------------------------------------
  // sar_fd.ideal

  void ideal() {
    const Vec3 target{7.0, 1003.0, 0.0};
    for (const bool noise : {false, true}) {
      const Spotlight spotlight(5000.0, target, 5.0e6, Platform::knots, noise);
      sim::SimulatorConfig config = spotlight.config();
      config.waveform.family = sim::WaveformFamily::ideal_fd;
      config.waveform.pulse_energy_s = 2.0e-6;
      const Dwell typed = run_simulator(config, [&](Simulator& simulator) {
        ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
      });
      // Without noise the echo is there; with it, the noise bandwidth samples / pulse energy
      // (the declared noise power) must agree too.
      if (!noise) signal_present(typed, "ideal_fd");
      const std::string text = replaced(
          spotlight_text(5000.0, target, 5.0e6, noise),
          "waveform: {family: lfm, duration: 2.0e-6, bandwidth: 2.0e8, phase_policy: reset}",
          "waveform: {family: ideal_fd, pulse_energy: 2.0e-6}");
      hold(compare(typed, run_example(derived("sar-fd-scenario.yaml with ideal_fd", text))),
           noise ? "ideal_fd with receiver noise against the scenario"
                 : "ideal_fd against the scenario",
           true);
      if (noise) std::printf("ideal_fd noise power %.6g W\n", typed.noise_power);
    }
  }

  // ------------------------------------------------------------------------------------------
  // sar_fd.support

  void support() {
    const Vec3 target{7.0, 1003.0, 0.0};
    const Spotlight spotlight(5000.0, target, 5.0e6, Platform::knots);
    Simulator simulator;
    ok(simulator.setup(spotlight.config()), simulator, "setup");
    ok(simulator.execute(), simulator, "a dwell without targets");
    sim::SarDescription d;
    ok(simulator.collection(d), simulator, "collection");
    require(d.domain == sim::SampleDomain::frequency && d.delay_support_s[0] == 0 &&
                d.delay_support_s[1] == 0,
            "a target-free dwell does not report the support [0, 0]");
    require(d.first_frequency_hz == 1.0e10 - 16 * 5.0e6 && d.frequency_step_hz == 5.0e6 &&
                d.scene_reference_m == kSrp && d.sample_rate_hz == 0 && d.sample_delay_s == 0 &&
                d.samples == kSteps,
            "the description's frequency-domain fields differ");
    std::printf("description: first frequency %.10g Hz, step %.6g Hz, %lld steps\n",
                d.first_frequency_hz,
                d.frequency_step_hz,
                static_cast<long long>(d.samples));

    // A target 200 m beyond the scene reference point: about 1.33 us of differential delay.
    sim::NextDwell next;
    ok(simulator.next_dwell(next), simulator, "next_dwell");
    const double x0 = 5000.0 * (static_cast<double>(next.start.gps_ns - kSpotlightEpoch) * 1e-9);
    const Pass pass(next.start, x0, 5000.0);
    const Still far(next.start, {0.0, 1200.0, 0.0});
    ok(simulator.update_platform(pass.trajectory()), simulator, "update_platform");
    ok(simulator.update_targets(far.update()), simulator, "update_targets");
    expect(simulator.execute(),
           StatusCode::invalid_argument,
           simulator,
           "targets.targets[0]",
           "a target outside the delay support");
    const Still near(next.start, target);
    ok(simulator.update_targets(near.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "a dwell after the refusal");
    ok(simulator.collection(d), simulator, "collection");
    require(d.delay_support_s[0] == -1.0e-6 && d.delay_support_s[1] == 1.0e-6,
            "the description does not report the declared support");

    // A pulse on the scene reference point (the platform's fourth knot), without targets.
    sim::SimulatorConfig config = spotlight.config();
    config.sar.scene_reference_m = spotlight.pass.position[3];
    Simulator crossing;
    ok(crossing.setup(config), crossing, "setup with the path through the reference point");
    expect(crossing.execute(),
           StatusCode::invalid_argument,
           crossing,
           "sar.scene_reference_m",
           "a pulse on the scene reference point");
    const Pass aside(Epoch{kSpotlightEpoch}, 0.0, 5000.0, 0.0);
    std::vector<Vec3> shifted = aside.position;
    for (Vec3& row : shifted) row[1] += 10.0;
    ok(crossing.update_platform(
           {{Epoch{kSpotlightEpoch}, aside.times}, shifted, aside.velocity, {}}),
       crossing,
       "update_platform aside");
    ok(crossing.execute(), crossing, "a dwell after the refusal");
    // A scene reference point at the origin with the platform on knots elsewhere: the scenario
    // tree's platform stands at its first pulse's position, not at the origin, so the scenario
    // does not refuse it as passing through the reference point.
    sim::SimulatorConfig at_origin = config;
    at_origin.sar.scene_reference_m = {0.0, 0.0, 0.0};
    std::vector<sim::Platform> away = spotlight.platforms;
    away[0].trajectory = {{Epoch{kSpotlightEpoch}, aside.times}, shifted, aside.velocity, {}};
    at_origin.platforms = away;
    Simulator origin;
    ok(origin.setup(at_origin), origin, "a reference point at the origin, the platform elsewhere");
    ok(origin.execute(), origin, "a dwell with the reference point at the origin");
    // Knots that begin after the first pulse, the first one on the reference point at the
    // origin: setup() takes them (an update may follow), execute() refuses the dwell at the
    // coverage, and covering knots then run.
    {
      sim::SimulatorConfig late = at_origin;
      std::vector<sim::Platform> later = spotlight.platforms;
      const std::vector<double> late_times{1.0, 2.0};
      const std::vector<Vec3> late_at{{0.0, 0.0, 0.0}, {5000.0, 0.0, 0.0}};
      later[0].trajectory = {{Epoch{kSpotlightEpoch}, late_times}, late_at, {}, {}};
      late.platforms = later;
      Simulator uncovered;
      ok(uncovered.setup(late), uncovered, "knots after the first pulse, the first on the SRP");
      expect(uncovered.execute(),
             StatusCode::invalid_argument,
             uncovered,
             "platform.times",
             "knots that do not cover the dwell");
      ok(uncovered.update_platform(
             {{Epoch{kSpotlightEpoch}, aside.times}, shifted, aside.velocity, {}}),
         uncovered,
         "covering knots");
      ok(uncovered.execute(), uncovered, "a dwell on covering knots");
    }
    std::printf(
        "support: [0, 0] without targets; a target outside it and a pulse on the "
        "reference point refused by execute()\n");
  }

  // ------------------------------------------------------------------------------------------
  // sar_fd.explicit

  void explicit_times() {
    const Vec3 target{7.0, 1003.0, 0.0};
    const Spotlight spotlight(5000.0, target, 5.0e6, Platform::knots, true);
    sim::SimulatorConfig listed = spotlight.config();
    listed.timing.prf_hz = 0;
    listed.timing.pulse_times_s = spotlight.pass.times;
    const auto run = [&](const sim::SimulatorConfig& config, sim::NextDwell& next) {
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
      ok(simulator.execute(), simulator, "execute");
      ok(simulator.next_dwell(next), simulator, "next_dwell");
      return typed_dwell(simulator);
    };
    sim::NextDwell after_rule, after_listed;
    const Dwell rule = run(spotlight.config(), after_rule);
    const Dwell given = run(listed, after_listed);
    same(given, rule, "explicit times against the generated times");
    require(after_rule.start.gps_ns == after_listed.start.gps_ns,
            "the next dwell differs with explicit times");
    std::printf("explicit uniform times equal the generated times, byte for byte\n");
  }

  // ------------------------------------------------------------------------------------------
  // sar_fd.refusals

  void refusals() {
    const Spotlight spotlight(50.0, kSrp, 6.25e6, Platform::knots);
    Simulator simulator;
    ok(simulator.setup(spotlight.config()), simulator, "setup");
    ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    std::size_t count = 0;
    const auto refused = [&](const std::function<void(sim::SimulatorConfig&)>& change,
                             StatusCode code,
                             const char* path,
                             const std::string& label) {
      sim::SimulatorConfig config = spotlight.config();
      change(config);
      expect(simulator.setup(config), code, simulator, path, label);
      ++count;
    };
    using C = sim::SimulatorConfig;
    constexpr StatusCode kInvalid = StatusCode::invalid_argument,
                         kUnsupported = StatusCode::not_supported;
    static const std::vector<double> pattern{1.0 / kPrf, 1.25 / kPrf};
    static const std::vector<double>
        uneven{0.0, 1.0e-4, 3.0e-4, 4.0e-4, 6.0e-4, 7.0e-4, 9.0e-4, 1.0e-3};
    static const std::vector<Vec3> element{{0.0, 0.0, 0.0}};
    static const std::vector<std::array<double, 2>> blank{{0.0, 1.0e-6}};
    refused([](C& c) { c.timing.sample_rate_hz = 1.0e8; },
            kInvalid,
            "timing.sample_rate_hz",
            "a sample rate");
    refused([](C& c) { c.timing.sample_delay_s = 1.0e-6; },
            kInvalid,
            "timing.sample_delay_s",
            "a sample delay");
    refused(
        [](C& c) {
          c.timing.prf_hz = 0;
          c.timing.pri_pattern_s = pattern;
        },
        kUnsupported,
        "timing.pri_pattern_s",
        "a staggered PRI");
    refused([](C& c) { c.timing.jitter_bound_s = 1.0e-6; },
            kUnsupported,
            "timing.jitter_bound_s",
            "jitter");
    refused(
        [](C& c) {
          c.timing.prf_hz = 0;
          c.timing.pulse_times_s = uneven;
        },
        kUnsupported,
        "timing.pulse_times_s",
        "non-uniform explicit times");
    refused([](C& c) { c.timing.history_pulses = 1; },
            kInvalid,
            "timing.history_pulses",
            "history pulses");
    refused([](C& c) { c.sar.frequency_step_hz = 0; },
            kInvalid,
            "sar.frequency_step_hz",
            "no frequency step");
    refused([](C& c) { c.sar.frequency_step_hz = NAN; },
            kInvalid,
            "sar.frequency_step_hz",
            "a frequency step that is not a number");
    refused([](C& c) { c.sar.frequency_step_hz = 1.0e9; },
            kInvalid,
            "sar.frequency_step_hz",
            "a first frequency below 0");
    refused([](C& c) { c.sar.scene_reference_m[1] = INFINITY; },
            kInvalid,
            "sar.scene_reference_m",
            "a reference point that is not finite");
    refused([](C& c) { c.sar.delay_support_s = {1.0e-6, -1.0e-6}; },
            kInvalid,
            "sar.delay_support_s",
            "a support with its earliest after its latest");
    refused([](C& c) { c.sar.delay_support_s = {NAN, 0.0}; },
            kInvalid,
            "sar.delay_support_s",
            "a support that is not a number");
    refused(
        [](C& c) {
          c.waveform.family = sim::WaveformFamily::gaussian;
          c.waveform.sigma_s = 1.0e-7;
          c.waveform.support_sigma = 4.0;
        },
        kUnsupported,
        "waveform.family",
        "a gaussian pulse");
    refused([](C& c) { c.waveform.family = sim::WaveformFamily::ideal_fd; },
            kInvalid,
            "waveform.pulse_energy_s",
            "ideal_fd without a pulse energy");
    for (const sim::Mode mode : {sim::Mode::sar, sim::Mode::pulse_doppler, sim::Mode::fmcw})
      refused(
          [&](C& c) {
            c.mode = mode;
            c.domain = sim::SampleDomain::time;
            c.timing.sample_rate_hz = 1.0e8;
            c.timing.transmission_ids = {};
            c.ramp.duration_s = 2.0e-5;
            c.ramp.slope_hz_per_s = 3.0e12;
            c.waveform.family = sim::WaveformFamily::ideal_fd;
            c.waveform.pulse_energy_s = 2.0e-6;
          },
          kUnsupported,
          "waveform.family",
          "ideal_fd in the time domain");
    refused([](C& c) { c.antenna.array = sim::ReceiveArray{element, std::nullopt, {}}; },
            kInvalid,
            "antenna.array",
            "a receive array");
    refused([](C& c) { c.receiver.gate_s = std::array<double, 2>{0.0, 1.0e-6}; },
            kUnsupported,
            "receiver.gate_s",
            "a receive gate");
    refused([](C& c) { c.receiver.stc = sim::Stc{.range_m = 1000.0}; },
            kUnsupported,
            "receiver.stc",
            "STC");
    refused([](C& c) { c.receiver.filter = sim::Filter{}; },
            kUnsupported,
            "receiver.filter",
            "a filter");
    refused([](C& c) { c.receiver.iq = sim::IqImbalance{}; },
            kUnsupported,
            "receiver.iq",
            "IQ imbalance");
    refused([](C& c) { c.receiver.dc_sqrt_w = std::array<double, 2>{0.0, 0.0}; },
            kUnsupported,
            "receiver.dc_sqrt_w",
            "a DC offset");
    refused([](C& c) { c.receiver.adc = sim::Adc{}; }, kUnsupported, "receiver.adc", "an ADC");
    refused([](C& c) { c.receiver.blanks_s = blank; },
            kUnsupported,
            "receiver.blanks_s",
            "blanking");
    refused([](C& c) { c.receiver.noise = sim::Noise{.bandwidth_hz = 1.0e6}; },
            kInvalid,
            "receiver.noise.bandwidth_hz",
            "a hardware noise bandwidth");
    refused(
        [](C& c) { c.advanced.synthesis.delay_sampling = sim::DelaySampling::analytic_fractional; },
        kInvalid,
        "advanced.synthesis.delay_sampling",
        "a delay sampling");
    refused([](C& c) { c.advanced.synthesis.motion = sim::PulseMotion::intra_pulse_velocity; },
            kInvalid,
            "advanced.synthesis.motion",
            "intra-pulse motion");
    refused([](C& c) { c.advanced.synthesis.direct_path = true; },
            kInvalid,
            "advanced.synthesis.direct_path",
            "the direct path");
    static std::vector<sim::Platform> pair;
    refused(
        [&](C& c) {
          pair = spotlight.platforms;
          pair[0].role = sim::PlatformRole::transmitter;
          pair.push_back(pair[0]);
          pair[1].role = sim::PlatformRole::receiver;
          pair[1].entity_id = 8;
          c.platforms = pair;
        },
        kUnsupported,
        "mode",
        "the bistatic geometry");
    static std::vector<sim::MotionModel> track(1);
    static std::vector<sim::Platform> on_track(1);
    refused(
        [&](C& c) {
          track[0].kind = sim::MotionKind::track;
          track[0].track = sim::TrackKind::constant_velocity;
          track[0].speed_m_s = 50.0;
          on_track[0].entity_id = 7;
          on_track[0].motion = 0;
          c.platforms = on_track;
          c.motions = track;
        },
        kUnsupported,
        "platforms[0].motion",
        "a platform on a track");
    refused([](C& c) { c.mode = sim::Mode::pulse_doppler; },
            kInvalid,
            "domain",
            "pulse-Doppler in the frequency domain");

    // Updates: a sample rate at update_timing, a gaussian pulse at update_waveform, and a
    // carrier that puts the first frequency below 0 at execute(), with the last dwell kept.
    ok(simulator.setup(spotlight.config()), simulator, "setup after the refusals");
    ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "a dwell after the refused setups");
    sim::Timing timing = spotlight.timing();
    timing.sample_rate_hz = 1.0e8;
    expect(simulator.update_timing(timing),
           kInvalid,
           simulator,
           "timing.sample_rate_hz",
           "update_timing with a sample rate");
    sim::Waveform waveform = spotlight.waveform();
    waveform.family = sim::WaveformFamily::gaussian;
    waveform.sigma_s = 1.0e-7;
    waveform.support_sigma = 4.0;
    expect(simulator.update_waveform(waveform),
           kUnsupported,
           simulator,
           "waveform.family",
           "update_waveform gaussian");
    Epoch before{};
    ok(simulator.dwell_start(before), simulator, "dwell_start");
    waveform = spotlight.waveform();
    waveform.carrier_hz = 5.0e7;
    ok(simulator.update_waveform(waveform), simulator, "update_waveform with a low carrier");
    expect(simulator.execute(),
           kInvalid,
           simulator,
           "sar.frequency_step_hz",
           "a carrier below half the frequency span");
    Epoch after{};
    ok(simulator.dwell_start(after), simulator, "dwell_start");
    require(after.gps_ns == before.gps_ns, "a refused dwell changed the last dwell");
    ok(simulator.update_waveform(spotlight.waveform()), simulator, "update_waveform back");
    sim::NextDwell next;
    ok(simulator.next_dwell(next), simulator, "next_dwell");
    const double x0 = 50.0 * (static_cast<double>(next.start.gps_ns - kSpotlightEpoch) * 1e-9);
    const Pass pass(next.start, x0, 50.0);
    const Still still(next.start, kSrp);
    ok(simulator.update_platform(pass.trajectory()), simulator, "update_platform");
    ok(simulator.update_targets(still.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "a dwell after the refused updates");
    std::printf("refusals: %zu setup refusals and the update refusals\n", count);
  }

  // ------------------------------------------------------------------------------------------
  // sar_fd.initial

  void initial() {
    const Spotlight slow(50.0, kSrp, 6.25e6, Platform::linear);
    sim::SimulatorConfig config = slow.config();
    config.targets = slow.target.update();
    const Dwell given = initial_agrees(config, "the FD spotlight target in the configuration");
    signal_present(given, "the FD spotlight target in the configuration");
    hold(compare(given, run_example(example_from_scenario(kScenario))),
         "sar-fd-scenario.yaml against the configuration's target",
         true);
    const Vec3 target{7.0, 1003.0, 0.0};
    const Spotlight quick(5000.0, target, 5.0e6, Platform::knots);
    config = quick.config();
    config.targets = quick.target.update();
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup at 5000 m/s");
    ok(simulator.execute(), simulator, "the first dwell at 5000 m/s");
    expect_route(simulator, detail::Route::prepared, "", "the first dwell at 5000 m/s");
    sim::SarDescription d;
    ok(simulator.collection(d), simulator, "collection");
    require(d.delay_support_s[0] == -1.0e-6 && d.delay_support_s[1] == 1.0e-6,
            "the configuration's first dwell does not declare the real delay support");
    const Dwell fast = typed_dwell(simulator);
    same(fast, update_start(config, "5000 m/s"), "5000 m/s against the updates");
    hold(compare(fast,
                 run_example(derived("sar-fd-scenario.yaml at 5000 m/s, 5 MHz",
                                     spotlight_text(5000.0, target, 5.0e6, false)))),
         "sar-fd-scenario.yaml at 5000 m/s against the configuration's target",
         true);
    // A target 200 m beyond the scene reference point leaves the support: refused by setup().
    const Still far(Epoch{kSpotlightEpoch}, {0.0, 1200.0, 0.0});
    sim::SimulatorConfig outside = config;
    outside.targets = far.update();
    expect(simulator.setup(outside),
           StatusCode::invalid_argument,
           simulator,
           "targets.targets[0]",
           "a configuration target outside the delay support");
    ok(simulator.setup(config), simulator, "setup after the refusal");
    ok(simulator.execute(), simulator, "a dwell after the refusal");
    std::printf(
        "initial: the FD target in the configuration runs the prepared pipeline with the "
        "declared delay support\n");
  }

  const std::map<std::string, std::function<void()>> kChecks{{"sar_fd.example", example},
                                                             {"sar_fd.initial", initial},
                                                             {"sar_fd.image", image},
                                                             {"sar_fd.dwells", dwells},
                                                             {"sar_fd.curved", curved},
                                                             {"sar_fd.hermite", hermite},
                                                             {"sar_fd.ideal", ideal},
                                                             {"sar_fd.support", support},
                                                             {"sar_fd.explicit", explicit_times},
                                                             {"sar_fd.refusals", refusals}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }
