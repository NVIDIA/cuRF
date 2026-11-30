// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator in the SAR mode (time domain): the spotlight example against the
 * Simulator, image formation from the Simulator's output and collection description with the
 * processing library, the SAR refusals and the description's lifetime, and several dwells.
 *
 * The reference example is examples/simulation/scenarios/sar/spotlight/config/
 * sar-td-scenario.yaml (8 LFM pulses at 3 kHz from a platform on a straight line along +x, one
 * point target). The Simulator moves the platform on one knot per pulse time, k * (1 / PRF),
 * with the linear model's position and its velocity given: the sampled motion returns a knot's
 * row exactly, so the poses equal the scenario's linear platform.
 *
 * - sar.example: the example expanded and reduced to its simulation stages (its imaging stage,
 *   writer and matched reference left out) against the Simulator; then the same with the
 *   platform at 5000 m/s and the target at (7, 1003, 0) m. Each comparison must hold byte for
 *   byte and prints the largest IQ difference.
 * - sar.image: the 5000 m/s case through the Simulator, imaged with the processing library's
 *   C API from the dwell's output and Simulator::collection() alone: the fast-time samples are
 *   turned into a range-compression-ready frequency history on the host (the steps of
 *   docs/how-to/simulation/embed-the-simulator.md), then curf_derive_sar_range_sampling,
 *   curf_sar_range_compress and curf_backproject form a 61 x 61 image of 0.05 m pixels
 *   with the target on pixel (25, 25). The peak must lie within one pixel of it in each axis.
 *   Negative controls: motion compensation with the wrong sign, and the positions of a static
 *   platform, must each leave the target pixel below half the correct image's peak.
 * - sar.refusals: a receive array, history pulses and the direct path (one phase center)
 *   refused with the SAR mode at setup(), and
 *   history pulses through a pending update_timing() at execute() (the last dwell kept); SAR in
 *   a time-domain sample rate refused in the frequency domain ("timing.sample_rate_hz");
 *   collection() before setup, before a dwell
 *   and in pulse-Doppler refused; the description against the accessors and the knots (bit
 *   for bit), its frequency-domain fields zero, unchanged by a refused execute() and refreshed by
 * the next dwell; a staggered PRI, jitter and receiver effects accepted, with the jittered phase
 * centers on the linear law within 1e-9 m.
 * - sar.dwells: with receiver noise, the first dwell against the example's pipeline, then a
 *   second dwell with the target and the platform knots updated: it runs in place (re-armed)
 *   and equals the example's pipeline configured for it (epoch, collection ID, transmission
 *   IDs moved by the first dwell's largest, the platform's position at the epoch), and no
 *   complex sample value of it occurs anywhere in the first dwell. Every comparison of this
 *   file must hold byte for byte.
 * - sar.initial: the example's target in SimulatorConfig::targets, at 50 m/s and at 5000 m/s
 *   with the target at (7, 1003, 0): the first dwell runs the pipeline setup() prepared and
 *   equals, byte for byte, setup() without it followed by update_targets() and the example.
 */
#include <curf/signal/sar.h>
#include <dlpack/dlpack.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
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
      "examples/simulation/scenarios/sar/spotlight/config/sar-td-scenario.yaml";
  constexpr std::int64_t kSpotlightEpoch = 1300000000000000000;
  constexpr double kPrf = 3000.0;
  constexpr std::int64_t kPulses = 8;
  constexpr double kSpeedOfLight = 299792458.0;

  // A platform on a straight line along +x: one knot at each pulse time k * (1 / PRF) after
  // `reference`, at x0 + v t with the velocity given, as the scenario's linear platform
  // computes its position.
  struct Pass {
    std::vector<double> times;
    std::vector<Vec3> position, velocity;
    Epoch reference{};
    Pass(Epoch start, double x0_m, double speed_m_s, double first_s = 0, std::int64_t knots = 8)
        : reference(start) {
      for (std::int64_t k = 0; k < knots; ++k) {
        const double t = first_s + static_cast<double>(k) * (1.0 / kPrf);
        times.push_back(t);
        position.push_back({x0_m + speed_m_s * t, 0.0 + 0.0 * t, 0.0 + 0.0 * t});
        velocity.push_back({speed_m_s, 0.0, 0.0});
      }
    }
    Pass(const Pass&) = delete;
    Pass& operator=(const Pass&) = delete;
    sim::PlatformTrajectory trajectory() const {
      sim::PlatformTrajectory value;
      value.times = {reference, times};
      value.position_m = position;
      value.velocity_m_s = velocity;
      return value;
    }
  };

  // One static point target on two knots over [first_s, last_s] after `reference`.
  struct Still {
    std::vector<double> times;
    std::vector<Vec3> position, velocity;
    std::vector<sim::TargetTrajectory> targets;
    Epoch reference{};
    Still(Epoch start, const Vec3& at, double first_s, double last_s)
        : times{first_s, last_s},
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

  // The spotlight example as a typed configuration: its radar, the platform `pass` (entity 7)
  // and the target `target`; receiver noise when `noise`.
  struct Spotlight {
    std::vector<std::int64_t> ids{7000000001,
                                  7000000012,
                                  7000000023,
                                  7000000034,
                                  7000000045,
                                  7000000056,
                                  7000000067,
                                  7000000078};
    Pass pass;
    Still target;
    std::vector<sim::Platform> platforms;
    bool noise = false;

    Spotlight(double speed_m_s, const Vec3& target_m, bool with_noise = false)
        : pass(Epoch{kSpotlightEpoch}, 0.0, speed_m_s),
          target(Epoch{kSpotlightEpoch},
                 target_m,
                 0.0,
                 static_cast<double>(kPulses - 1) * (1.0 / kPrf)),
          noise(with_noise) {
      sim::Platform platform;
      platform.entity_id = 7;
      platform.trajectory = pass.trajectory();
      platforms = {platform};
    }
    Spotlight(const Spotlight&) = delete;
    Spotlight& operator=(const Spotlight&) = delete;

    sim::Timing timing() const {
      sim::Timing value;
      value.prf_hz = kPrf;
      value.pulses = kPulses;
      value.samples = 256;
      value.sample_rate_hz = 1.0e8;
      value.sample_delay_s = 6.0e-6;
      value.transmission_ids = ids;
      value.first_window = 1000000;
      value.collection_id = 282195190;
      return value;
    }
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.mode = sim::Mode::sar;
      value.timing = timing();
      value.waveform.carrier_hz = 10.0e9;
      value.waveform.peak_power_w = 1.0;
      value.waveform.family = sim::WaveformFamily::lfm;
      value.waveform.duration_s = 8.0e-7;
      value.waveform.bandwidth_hz = 2.0e7;
      if (noise) value.receiver.noise = sim::Noise{};
      value.platforms = platforms;
      value.scene.max_targets = 1;
      value.scene.rcs_seed = 1;
      value.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
      value.advanced.pulses_per_block = 2;
      value.epoch = Epoch{kSpotlightEpoch};
      return value;
    }
  };

  // The example's scenario text with the platform speed and the target moved.
  // Scenario text derived from the example, expanded and reduced.
  Example derived(const std::string& label, const std::string& text) {
    Example example = example_from_scenario_text(label, text);
    return example;
  }

  std::string spotlight_text(double speed_m_s, const Vec3& target_m) {
    std::string text = read_file(repository_path(kScenario));
    text =
        replaced(text, "velocity_m_s: [50, 0, 0]", "velocity_m_s: [" + real(speed_m_s) + ", 0, 0]");
    return replaced(text,
                    "position_m: [0, 1000, 0], coefficient",
                    "position_m: [" + real(target_m[0]) + ", " + real(target_m[1]) + ", " +
                        real(target_m[2]) + "], coefficient");
  }

  Dwell simulator_dwell(const Spotlight& spotlight) {
    return run_simulator(spotlight.config(), [&](Simulator& simulator) {
      ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
    });
  }

  // ------------------------------------------------------------------------------------------
  // sar.example

  void example() {
    const Example literal = example_from_scenario(kScenario);
    std::string dropped, ignored;
    for (const std::string& stage : literal.dropped) dropped += " " + stage;
    for (const std::string& key : literal.ignored) ignored += " " + key;
    std::printf("dropped stages:%s; ignored keys:%s\n", dropped.c_str(), ignored.c_str());
    require(literal.dropped.size() == 2 &&
                literal.pipeline.find("models")->find("reference") == nullptr,
            "the imaging stage, the writer and the matched reference were not left out");
    const Spotlight slow(50.0, {0.0, 1000.0, 0.0});
    const Dwell typed = simulator_dwell(slow);
    signal_present(typed, "the 50 m/s dwell");
    const Comparison slow_comparison = compare(typed, run_example(literal));
    require_agreement(slow_comparison, "sar-td-scenario.yaml against the Simulator");
    require(slow_comparison.agreement == Agreement::bytes,
            "sar-td-scenario.yaml: the Simulator's dwell is not byte for byte the example's");

    const Vec3 target{7.0, 1003.0, 0.0};
    const Example fast =
        derived("sar-td-scenario.yaml at 5000 m/s", spotlight_text(5000.0, target));
    const Spotlight quick(5000.0, target);
    const Dwell moving = simulator_dwell(quick);
    signal_present(moving, "the 5000 m/s dwell");
    const Comparison fast_comparison = compare(moving, run_example(fast));
    require_agreement(fast_comparison, "sar-td-scenario.yaml at 5000 m/s against the Simulator");
    require(fast_comparison.agreement == Agreement::bytes,
            "sar-td-scenario.yaml at 5000 m/s: the Simulator's dwell is not byte for byte the "
            "example's");
  }

  // ------------------------------------------------------------------------------------------
  // sar.image

  enum class Formation : std::uint8_t {
    correct,
    wrong_sign,      ///< motion compensation with the opposite sign
    static_platform  ///< every pulse at the first pulse's phase centers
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

  // The image of one dwell from its samples `iq` ([1, pulses, samples]) and its description,
  // on the grid around the target `target_m`, with the scene reference point `srp_m`; only
  // public calls of the processing library. Returns |pixel| row-major [kGrid, kGrid].
  std::vector<double> form(const std::vector<std::complex<float>>& iq,
                           const sim::SarDescription& d,
                           const Vec3& srp_m,
                           const Vec3& target_m,
                           Formation formation) {
    using C = std::complex<double>;
    constexpr double two_pi = 2 * std::numbers::pi;
    require(d.waveform.family == sim::WaveformFamily::lfm, "the image test takes an LFM pulse");
    const auto pulses = static_cast<std::size_t>(d.pulses);
    const auto samples = static_cast<std::size_t>(d.samples);
    // Fast-time DFT of length F = samples; the K = samples / 4 + 1 central bins q.
    const auto fft = static_cast<double>(samples);
    const std::int64_t bins = d.samples / 4 + 1, first_bin = -(bins - 1) / 2;
    const double step_s = 1 / d.sample_rate_hz, bin_hz = d.sample_rate_hz / fft;
    // The transmitted pulse on the receive grid and its DFT W on the same bins.
    std::vector<C> pulse;
    const sim::Waveform& w = d.waveform;
    for (std::size_t m = 0; static_cast<double>(m) * step_s < w.duration_s; ++m) {
      const double t = static_cast<double>(m) * step_s;
      const double cycles =
          0.5 * (w.bandwidth_hz / w.duration_s) * t * t - 0.5 * w.bandwidth_hz * t;
      pulse.push_back(std::polar(1.0, two_pi * cycles));
    }
    const auto dft = [&](const auto& values, std::size_t count, std::int64_t q) {
      C sum{};
      for (std::size_t n = 0; n < count; ++n)
        sum += C(values(n)) *
               std::polar(1.0, -two_pi * static_cast<double>(q) * static_cast<double>(n) / fft);
      return sum;
    };
    const auto position = [&](std::span<const std::array<double, 3>> rows, std::size_t p) {
      return formation == Formation::static_platform ? rows[0] : rows[p];
    };
    const auto distance = [](const Vec3& a, const Vec3& b) {
      return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                       (a[2] - b[2]) * (a[2] - b[2]));
    };
    // X[p, k] = exp(-i 2 pi nu t0) DFT(y_p)[q] conj(W[q]) exp(+i 2 pi f tau_srp,p): a
    // negative-phase frequency history referenced to the scene reference point.
    const double sign = formation == Formation::wrong_sign ? -1.0 : 1.0;
    Managed<std::complex<float>> history(pulses * static_cast<std::size_t>(bins));
    Managed<double> transmitters(pulses * 3), receivers(pulses * 3), references(pulses * 3);
    for (std::size_t p = 0; p < pulses; ++p) {
      const Vec3 tx = position(d.transmit_position_m, p), rx = position(d.receive_position_m, p);
      const double tau_s = (distance(tx, srp_m) + distance(rx, srp_m)) / kSpeedOfLight;
      for (std::int64_t k = 0; k < bins; ++k) {
        const std::int64_t q = first_bin + k;
        const double nu_hz = static_cast<double>(q) * bin_hz, f_hz = d.waveform.carrier_hz + nu_hz;
        const C y = dft([&](std::size_t n) { return iq[p * samples + n]; }, samples, q);
        const C reference = dft([&](std::size_t n) { return pulse[n]; }, pulse.size(), q);
        const double cycles =
            sign * std::fmod(f_hz * tau_s, 1.0) - std::fmod(nu_hz * d.sample_delay_s, 1.0);
        const C value = y * std::conj(reference) * std::polar(1.0, two_pi * cycles);
        history.data[p * static_cast<std::size_t>(bins) + static_cast<std::size_t>(k)] =
            std::complex<float>(value);
      }
      for (std::size_t j = 0; j < 3; ++j) {
        transmitters.data[3 * p + j] = tx[j];
        receivers.data[3 * p + j] = rx[j];
        references.data[3 * p + j] = srp_m[j];
      }
    }
    // Range compression to a 16-times oversampled profile, then backprojection.
    constexpr std::int64_t kProfile = 2048;
    curf_sar_range_profile_sampling sampling{};
    require(curf_derive_sar_range_sampling(
                &sampling,
                d.waveform.carrier_hz + static_cast<double>(first_bin) * bin_hz,
                bin_hz,
                bins,
                kProfile,
                nullptr) == CURF_SUCCESS,
            "curf_derive_sar_range_sampling");
    Managed<std::complex<float>> profiles(pulses * kProfile), image(kGrid * kGrid);
    std::int64_t history_shape[]{d.pulses, bins}, profile_shape[]{d.pulses, kProfile},
        position_shape[]{d.pulses, 3}, image_shape[]{kGrid, kGrid};
    const DLDataType c64{kDLComplex, 64, 1}, f64{kDLFloat, 64, 1};
    const DLTensor input = tensor(history.data, c64, history_shape),
                   profile = tensor(profiles.data, c64, profile_shape),
                   tx = tensor(transmitters.data, f64, position_shape),
                   rx = tensor(receivers.data, f64, position_shape),
                   srp = tensor(references.data, f64, position_shape),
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
                                          &srp,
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
    const Vec3 target{7.0, 1003.0, 0.0}, srp{0.0, 1000.0, 0.0};
    const Spotlight spotlight(5000.0, target);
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

    const std::vector<double> focused = form(iq, description, srp, target, Formation::correct);
    const auto peak_at = std::max_element(focused.begin(), focused.end());
    const auto index = static_cast<std::int64_t>(peak_at - focused.begin());
    const std::int64_t row = index / kGrid, column = index % kGrid;
    const double peak = *peak_at;
    std::printf(
        "image peak %.6g at row %lld (range), column %lld (cross-range); target pixel "
        "(25, 25) holds %.6g\n",
        peak,
        static_cast<long long>(row),
        static_cast<long long>(column),
        focused[kTargetPixel * kGrid + kTargetPixel]);
    require(peak > 0 && std::abs(row - kTargetPixel) <= 1 && std::abs(column - kTargetPixel) <= 1,
            "the target does not focus within one pixel of (25, 25)");
    for (const auto& [formation, name] :
         {std::pair{Formation::wrong_sign, "motion compensation with the wrong sign"},
          std::pair{Formation::static_platform, "the positions of a static platform"}}) {
      const std::vector<double> wrong = form(iq, description, srp, target, formation);
      const double ratio = wrong[kTargetPixel * kGrid + kTargetPixel] / peak;
      std::printf("control, %s: target pixel at %.4f of the correct peak (its own peak %.4f)\n",
                  name,
                  ratio,
                  *std::max_element(wrong.begin(), wrong.end()) / peak);
      require(ratio < 0.5, std::string("the image focused with ") + name);
    }
  }

  // ------------------------------------------------------------------------------------------
  // sar.refusals

  void refusals() {
    const Spotlight spotlight(50.0, {0.0, 1000.0, 0.0});
    sim::SarDescription untouched;
    untouched.pulses = -5;
    Simulator simulator;
    expect(simulator.collection(untouched),
           StatusCode::invalid_argument,
           simulator,
           "",
           "before setup");
    require(untouched.pulses == -5, "a refused collection() changed the description");

    sim::SimulatorConfig config = spotlight.config();
    const std::vector<Vec3> elements{{0.0, 0.0, 0.0}};
    config.antenna.array = sim::ReceiveArray{elements, std::nullopt};
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "antenna.array",
           "array");
    config = spotlight.config();
    config.timing.history_pulses = 1;
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "timing.history_pulses",
           "history pulses");
    // SAR has one phase center, so the direct path would join coincident transmit and receive
    // centers.
    config = spotlight.config();
    config.advanced.synthesis.direct_path = true;
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "advanced.synthesis.direct_path",
           "the direct path");
    // The frequency domain samples frequency: this time-domain timing is refused there.
    config = spotlight.config();
    config.domain = sim::SampleDomain::frequency;
    config.sar.frequency_step_hz = 6.25e6;
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "timing.sample_rate_hz",
           "a sample rate in the frequency domain");
    config.mode = sim::Mode::pulse_doppler;
    expect(simulator.setup(config),
           StatusCode::invalid_argument,
           simulator,
           "domain",
           "pulse-Doppler in the frequency domain");

    ok(simulator.setup(spotlight.config()), simulator, "setup");
    expect(simulator.collection(untouched),
           StatusCode::invalid_argument,
           simulator,
           "",
           "before a dwell");
    ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");

    sim::SarDescription d;
    ok(simulator.collection(d), simulator, "collection");
    Epoch start{};
    ok(simulator.dwell_start(start), simulator, "dwell_start");
    std::vector<double> times(kPulses);
    std::size_t count = 0;
    ok(simulator.pulse_times(times, count), simulator, "pulse_times");
    const sim::Waveform& w = d.waveform;
    require(d.start.gps_ns == start.gps_ns && d.pulses == kPulses && d.samples == 256 &&
                d.sample_rate_hz == 1.0e8 && d.sample_delay_s == 6.0e-6 && w.carrier_hz == 10.0e9 &&
                w.family == sim::WaveformFamily::lfm && w.duration_s == 8.0e-7 &&
                w.bandwidth_hz == 2.0e7 && w.peak_power_w == 1.0,
            "the description's sampling or waveform differs from the configuration");
    require(d.domain == sim::SampleDomain::time && d.first_frequency_hz == 0 &&
                d.frequency_step_hz == 0 && d.scene_reference_m == std::array<double, 3>{} &&
                d.delay_support_s == std::array<double, 2>{},
            "the time-domain description has frequency-domain fields");
    require(d.transmit_time_s.size() == count && d.transmit_position_m.size() == count &&
                d.receive_position_m.size() == count,
            "the description's spans do not hold one row per pulse");
    for (std::size_t p = 0; p < count; ++p)
      require(
          std::memcmp(&d.transmit_time_s[p], &times[p], sizeof(double)) == 0 &&
              std::memcmp(&d.transmit_time_s[p], &spotlight.pass.times[p], sizeof(double)) == 0 &&
              d.transmit_position_m[p] == spotlight.pass.position[p] &&
              d.receive_position_m[p] == spotlight.pass.position[p],
          "pulse " + std::to_string(p) +
              ": the description's time or phase centers differ from the knots");
    const std::vector<Vec3> kept(d.transmit_position_m.begin(), d.transmit_position_m.end());

    // History pulses through a pending update are refused at execute(); the last dwell and its
    // description stay.
    sim::Timing timing = spotlight.timing();
    timing.history_pulses = 1;
    ok(simulator.update_timing(timing), simulator, "update_timing with history pulses");
    expect(simulator.execute(),
           StatusCode::invalid_argument,
           simulator,
           "timing.history_pulses",
           "pending history pulses");
    sim::SarDescription again;
    ok(simulator.collection(again), simulator, "collection after the refusal");
    require(again.transmit_position_m.data() == d.transmit_position_m.data() &&
                std::equal(kept.begin(), kept.end(), d.transmit_position_m.begin()) &&
                again.start.gps_ns == d.start.gps_ns,
            "a refused execute() changed the description");
    ok(simulator.update_timing(spotlight.timing()), simulator, "update_timing back");

    // The next dwell, with the platform moved on: the description follows it.
    sim::NextDwell next;
    ok(simulator.next_dwell(next), simulator, "next_dwell");
    const double x0 = 50.0 * (static_cast<double>(next.start.gps_ns - kSpotlightEpoch) * 1e-9);
    const Pass moved(next.start, x0, 50.0);
    const Still still(next.start, {0.0, 1000.0, 0.0}, 0.0, moved.times.back());
    ok(simulator.update_platform(moved.trajectory()), simulator, "update_platform");
    ok(simulator.update_targets(still.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 1");
    ok(simulator.collection(d), simulator, "collection of dwell 1");
    require(d.start.gps_ns == next.start.gps_ns, "the description's start is not dwell 1's");
    for (std::size_t p = 0; p < count; ++p)
      require(d.transmit_position_m[p] == moved.position[p] &&
                  d.receive_position_m[p] == moved.position[p],
              "pulse " + std::to_string(p) + " of dwell 1: the phase centers are not its knots");

    // Pulse-Doppler has no SAR description.
    config = spotlight.config();
    config.mode = sim::Mode::pulse_doppler;
    Simulator pd;
    ok(pd.setup(config), pd, "pulse-Doppler setup");
    ok(pd.update_targets(spotlight.target.update()), pd, "pulse-Doppler targets");
    ok(pd.execute(), pd, "pulse-Doppler dwell");
    expect(pd.collection(untouched), StatusCode::invalid_argument, pd, "mode", "pulse-Doppler");
    require(untouched.pulses == -5, "a refused collection() changed the description");

    // A staggered PRI, jitter and receiver effects are SAR collections too. Knots from 1 ms
    // before to 4 ms after the start cover the jittered pulses; between knots the platform is
    // interpolated, so its phase centers follow the linear law to rounding.
    const std::vector<double> pattern{1.0 / kPrf, 1.25 / kPrf};
    config = spotlight.config();
    const Pass wide(Epoch{kSpotlightEpoch}, 0.0, 50.0, -0.001, 16);
    sim::Platform platform;
    platform.entity_id = 7;
    platform.trajectory = wide.trajectory();
    const std::vector<sim::Platform> platforms{platform};
    config.platforms = platforms;
    config.timing.prf_hz = 0;
    config.timing.pri_pattern_s = pattern;
    config.timing.jitter_bound_s = 2.0e-5;
    config.timing.jitter_seed = 3;
    config.receiver.noise = sim::Noise{};
    config.receiver.gain = 2.0;
    const Still around(Epoch{kSpotlightEpoch}, {0.0, 1000.0, 0.0}, -0.001, 0.004);
    Simulator jittered;
    ok(jittered.setup(config), jittered, "staggered and jittered setup");
    ok(jittered.update_targets(around.update()), jittered, "targets");
    ok(jittered.execute(), jittered, "staggered and jittered dwell");
    ok(jittered.collection(d), jittered, "staggered and jittered collection");
    double largest = 0;
    for (std::size_t p = 0; p < count; ++p) {
      const double t = d.transmit_time_s[p];
      for (std::size_t j = 0; j < 3; ++j) {
        const double expected = j == 0 ? 50.0 * t : 0.0;
        largest = std::max({largest,
                            std::abs(d.transmit_position_m[p][j] - expected),
                            std::abs(d.receive_position_m[p][j] - expected)});
      }
    }
    std::printf("staggered and jittered: phase centers within %.3g m of the linear law\n", largest);
    require(largest <= 1e-9, "the jittered phase centers leave the linear law");
    require(d.transmit_time_s[1] != 1.0 / kPrf, "the pulse times are not jittered");
  }

  // ------------------------------------------------------------------------------------------
  // sar.dwells

  void dwells() {
    const Vec3 first_target{7.0, 1003.0, 0.0}, second_target{8.0, 1003.0, 0.0};
    const Spotlight spotlight(5000.0, first_target, true);
    Simulator simulator;
    ok(simulator.setup(spotlight.config()), simulator, "setup");
    ok(simulator.update_targets(spotlight.target.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    const Dwell first = typed_dwell(simulator);
    const std::string noisy = replaced(spotlight_text(5000.0, first_target),
                                       "phase_policy: reset}\n",
                                       "phase_policy: reset}\n  receiver: {noise: {}}\n");
    const Comparison first_comparison = compare(first, run_example(derived("dwell 0", noisy)));
    require_agreement(first_comparison, "dwell 0 against the example's pipeline");
    require(first_comparison.agreement == Agreement::bytes, "dwell 0 is not byte for byte");

    // Dwell 1: the target moved, the platform knots continued from where the pass is.
    sim::NextDwell next;
    ok(simulator.next_dwell(next), simulator, "next_dwell");
    const double x0 = 5000.0 * (static_cast<double>(next.start.gps_ns - kSpotlightEpoch) * 1e-9);
    const Pass pass(next.start, x0, 5000.0);
    const Still target(next.start, second_target, 0.0, pass.times.back());
    ok(simulator.update_platform(pass.trajectory()), simulator, "update_platform");
    ok(simulator.update_targets(target.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 1");
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record), "dwell_record");
    require(record.route == detail::Route::in_place,
            "dwell 1 was not re-armed in place: " + record.reason);
    const Dwell second = typed_dwell(simulator);

    // The example's pipeline configured for dwell 1: its epoch, the next collection ID, the
    // IDs moved by dwell 0's largest, the platform's position at the epoch, the moved target.
    const std::int64_t offset = spotlight.ids.back();
    std::string ids = "[";
    for (std::size_t i = 0; i < spotlight.ids.size(); ++i)
      ids += (i ? ", " : "") + std::to_string(spotlight.ids[i] + offset);
    ids += "]";
    std::string text = replaced(spotlight_text(5000.0, second_target),
                                "phase_policy: reset}\n",
                                "phase_policy: reset}\n  receiver: {noise: {}}\n");
    text = replaced(text,
                    "epoch_gps_ns: 1300000000000000000",
                    "epoch_gps_ns: " + std::to_string(next.start.gps_ns));
    text = replaced(text, "collection_id: 282195190", "collection_id: 282195191");
    text = replaced(text,
                    "transmission_ids: [7000000001, 7000000012, 7000000023, 7000000034, "
                    "7000000045, 7000000056, 7000000067, 7000000078]",
                    "transmission_ids: " + ids);
    text = replaced(text,
                    "platform: {entity_id: 7,",
                    "platform: {entity_id: 7, position_m: [" + real(x0) + ", 0, 0],");
    const Example configured = derived("dwell 1", text);
    const Comparison second_comparison = compare(second, run_example(configured, kSpotlightEpoch));
    require_agreement(second_comparison,
                      "dwell 1 against the example's pipeline configured for it");
    require(second_comparison.agreement == Agreement::bytes, "dwell 1 is not byte for byte");

    // No complex sample value of dwell 1 (as its 8 bytes) occurs anywhere in dwell 0.
    std::set<std::uint64_t> earlier;
    const std::size_t values = first.iq.size() / 8;
    for (std::size_t i = 0; i < values; ++i) {
      std::uint64_t value = 0;
      std::memcpy(&value, first.iq.data() + 8 * i, 8);
      earlier.insert(value);
    }
    std::size_t repeated = 0;
    for (std::size_t i = 0; i < values; ++i) {
      std::uint64_t value = 0;
      std::memcpy(&value, second.iq.data() + 8 * i, 8);
      repeated += earlier.count(value);
    }
    require(first.noise_power > 0 && repeated == 0,
            std::to_string(repeated) + " sample values of dwell 1 occur in dwell 0");
    std::printf("dwell 1 re-armed in place; none of its %zu sample values occurs in dwell 0\n",
                values);
  }

  // ------------------------------------------------------------------------------------------
  // sar.initial

  void initial() {
    const Spotlight slow(50.0, {0.0, 1000.0, 0.0});
    sim::SimulatorConfig config = slow.config();
    config.targets = slow.target.update();
    const Dwell given = initial_agrees(config, "the spotlight target in the configuration");
    signal_present(given, "the spotlight target in the configuration");
    const Comparison comparison = compare(given, run_example(example_from_scenario(kScenario)));
    require_agreement(comparison, "sar-td-scenario.yaml against the configuration's target");
    require(comparison.agreement == Agreement::bytes,
            "sar-td-scenario.yaml: the configuration's dwell is not byte for byte the example's");
    const Vec3 target{7.0, 1003.0, 0.0};
    const Spotlight quick(5000.0, target);
    config = quick.config();
    config.targets = quick.target.update();
    const Comparison fast = compare(
        initial_agrees(config, "5000 m/s"),
        run_example(derived("sar-td-scenario.yaml at 5000 m/s", spotlight_text(5000.0, target))));
    require(fast.agreement == Agreement::bytes,
            "sar-td-scenario.yaml at 5000 m/s: the configuration's dwell is not byte for byte");
    std::printf("initial: the SAR target in the configuration runs the prepared pipeline\n");
  }

  const std::map<std::string, std::function<void()>> kChecks{{"sar.example", example},
                                                             {"sar.initial", initial},
                                                             {"sar.image", image},
                                                             {"sar.refusals", refusals},
                                                             {"sar.dwells", dwells}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }
