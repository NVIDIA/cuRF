// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include "curf/signal/cfar.hpp"
#include "sar_test_support.hpp"

namespace {
  using namespace curf::signal;
  using namespace curf_test;
  using Index = std::int64_t;

  struct StencilSample {
    int side;  // bit 0=top, bit 1=bottom, bit 2=left, bit 3=right
  };

  std::vector<StencilSample> enumerate(CfarStencil spec, int y, int x) {
    std::vector<StencilSample> entries;
    const int ny = static_cast<int>(spec.extent[0]);
    const int nx = spec.dimensions == 2 ? static_cast<int>(spec.extent[1]) : 1;
    for (int i = 0; i < ny; ++i) {
      for (int j = 0; j < nx; ++j) {
        int dy = i - y;
        const int dx = j - x;
        if (spec.boundary == CURF_CFAR_CIRCULAR) {
          if (dy > ny / 2) dy -= ny;
          if (dy < -ny / 2) dy += ny;
        }
        if (std::abs(dy) > spec.guard[0] + spec.training[0] ||
            std::abs(dx) > spec.guard[1] + spec.training[1])
          continue;
        if (std::abs(dy) <= spec.guard[0] && std::abs(dx) <= spec.guard[1]) continue;
        entries.push_back({(dy < 0 ? 1 : dy > 0 ? 2 : 0) | (dx < 0 ? 4 : dx > 0 ? 8 : 0)});
      }
    }
    return entries;
  }

  double noise(std::uint32_t method,
               Index rank,
               const std::vector<StencilSample>& stencil,
               std::vector<double>& samples) {
    if (method == CURF_CFAR_CA)
      return std::accumulate(samples.begin(), samples.end(), 0.) / samples.size();
    if (method == CURF_CFAR_OS) {
      const auto which = samples.begin() + std::min<std::size_t>(rank, samples.size() - 1);
      std::nth_element(samples.begin(), which, samples.end());
      return *which;
    }
    const bool go = method == CURF_CFAR_GO;
    double result = go ? 0 : std::numeric_limits<double>::infinity();
    for (int side : {1, 2, 4, 8}) {
      double total = 0;
      int count = 0;
      for (std::size_t i = 0; i < samples.size(); ++i) {
        if (!(stencil[i].side & side)) continue;
        total += samples[i];
        ++count;
      }
      if (count) result = go ? std::max(result, total / count) : std::min(result, total / count);
    }
    return result;
  }

  double exponential(std::mt19937_64& rng) {
    // Independent host generator and transform. The open interval excludes
    // exactly zero power and infinite power from the discretized oracle.
    return -std::log((static_cast<double>(rng() >> 12) + .5) * 0x1p-52);
  }

  struct Result {
    double pfa, error;
    int draws;
  };

  Result holdout(CfarStencil spec,
                 const std::vector<StencilSample>& stencil,
                 const double alpha,
                 int looks,
                 double target,
                 std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> samples(stencil.size());
    const int draws = target <= 1e-4 ? 1048576 : 262144;
    const double shape = looks * static_cast<double>(stencil.size());
    double sum = 0, square = 0;
    for (int i = 0; i < draws; ++i) {
      double radial = 0;
      for (auto& value : samples) {
        value = exponential(rng);
        if (looks == 2) value += exponential(rng);
        radial += value;
      }
      // Gamma proportions are independent of their common total. Condition on
      // proportions and integrate both the total and the independent CUT.
      const double scaled = alpha * noise(spec.method, spec.os_rank, stencil, samples) / radial;
      const double term = std::exp(-shape * std::log1p(scaled));
      const double probability = term * (looks == 1 ? 1 : 1 + shape * scaled / (1 + scaled));
      sum += probability;
      square += probability * probability;
    }
    const double estimate = sum / draws;
    const double error =
        std::sqrt(std::max(0., square / draws - estimate * estimate) / (draws - 1));
    return {estimate, error, draws};
  }

  void check_analytic_extremes(cudaStream_t stream) {
    const double pfa = std::nextafter(1., 0.);
    const auto os = make_cfar_stencil_1d(CfarMethod::os, BoundaryMode::circular, 513, 0, 256, 511);
    const auto small = CfarCalibration::prepare(os, pfa, {}, stream);
    // For the largest of 512 exponentials, the first-order miss probability
    // is alpha times the harmonic number. The omitted relative term is O(alpha).
    long double mean_maximum = 0;
    for (int i = 1; i <= 512; ++i) mean_maximum += 1.L / i;
    const long double expected = (1.L - pfa) / mean_maximum;
    require(std::abs(small.coefficients()[512] / expected - 1) < 1e-14L,
            "analytic OS resolves a multiplier near zero");

    const auto ca = make_cfar_stencil_1d(CfarMethod::ca, BoundaryMode::clipped, 2, 0, 1);
    const auto two_look = CfarCalibration::prepare(ca, pfa, {.independent_looks = 2}, stream);
    const long double alpha = two_look.coefficients()[1];
    const long double z = alpha / (1 + alpha);
    // Ratio of two independent equal-scale Gamma(2) variates. Evaluate the
    // Beta(2,2) lower tail directly to avoid subtracting a probability near one.
    const long double miss_probability = z * z * (3 - 2 * z);
    require(std::abs(miss_probability / (1.L - pfa) - 1) < 1e-9L,
            "analytic multi-look CA retains the near-one false-alarm target");

    const auto min_os = make_cfar_stencil_1d(CfarMethod::os, BoundaryMode::clipped, 2, 0, 1);
    constexpr double tiny_pfa = 0x1.8p-1024;
    const auto large = CfarCalibration::prepare(min_os, tiny_pfa, {}, stream);
    // With one reference the exponential ratio has survival 1 / (1 + alpha).
    require(std::abs(large.coefficients()[1] * tiny_pfa - 1) < 1e-14,
            "analytic OS brackets finite multipliers above the largest power of two");
  }

  void evaluate_case(CfarStencil spec,
                     double pfa,
                     int looks,
                     cudaStream_t stream,
                     std::uint64_t& validation_seed) {
    const auto calibration =
        CfarCalibration::prepare(spec,
                                 pfa,
                                 {.independent_looks = looks, .seed = UINT64_C(19485997)},
                                 stream);
    const auto info = calibration.info();
    const Index ny = spec.extent[0];
    const Index nx = spec.dimensions == 2 ? spec.extent[1] : 1;
    Buffer<double> power(ny * nx), threshold(ny * nx);
    std::fill_n(power.data, ny * nx, 1.);
    std::array<Index, 2> shape{ny, nx};
    const auto rank = static_cast<int>(spec.dimensions);
    const DLTensor
        input{power.data, {kDLCUDAManaged, 0}, rank, {kDLFloat, 64, 1}, shape.data(), nullptr, 0};
    auto output = input;
    output.data = threshold.data;
    cfar<double>(input, calibration, {.thresholds = output}, {}, stream);
    check(cudaStreamSynchronize(stream));
    std::set<std::pair<std::vector<int>, double>> seen;
    double worst_delta = 0, worst_halfwidth = 0;
    int trial_count = 0;
    for (int y = 0; y < ny; ++y) {
      for (int x = 0; x < nx; ++x) {
        const double alpha = threshold[y * nx + x];
        require(alpha > 0, "positive calibration in reachable geometry");
        const auto stencil = enumerate(spec, y, x);
        std::vector<int> sign;
        for (const auto cell : stencil) sign.push_back(cell.side);
        std::sort(sign.begin(), sign.end());
        if (!seen.emplace(std::move(sign), alpha).second) continue;
        const auto result = holdout(spec, stencil, alpha, looks, pfa, ++validation_seed);
        const double relative_error = std::abs(result.pfa - pfa) / pfa;
        const double relative_standard_error = result.error / pfa;
        // The calibrated order statistic has a Beta-distributed true tail
        // probability. Its per-pattern 95% target is not a simultaneous test
        // bound across the matrix. Combine its exact variance with independent
        // holdout variance and allow five standard deviations for the sweep.
        double target_bias = 0;
        double fit_variance = 0;
        if (info.trials_per_geometry) {
          const double samples = static_cast<double>(info.trials_per_geometry);
          const double mean = static_cast<double>(info.tail_rank) / (samples + 1);
          target_bias = std::abs(mean - pfa);
          fit_variance = mean * (1 - mean) / (samples + 2);
        }
        const double tolerance =
            target_bias + 5 * std::sqrt(fit_variance + result.error * result.error) + 1e-8 * pfa;
        if (relative_standard_error > .09 || std::abs(result.pfa - pfa) > tolerance) {
          std::fprintf(stderr,
                       "method=%u looks=%d dim=%d boundary=%u CUT=(%d,%d) target=%g "
                       "holdout=%g se=%g alpha=%g draws=%d\n",
                       spec.method,
                       looks,
                       rank,
                       spec.boundary,
                       y,
                       x,
                       pfa,
                       result.pfa,
                       result.error,
                       alpha,
                       result.draws);
          throw std::runtime_error("held-out false-alarm probability outside allowance");
        }
        worst_delta = std::max(worst_delta, relative_error);
        worst_halfwidth = std::max(worst_halfwidth, 1.96 * relative_standard_error);
        trial_count += result.draws;
      }
    }
    std::printf(
        "method=%u looks=%d dim=%d boundary=%u Pfa=%g patterns=%zu "
        "fit_trials/pattern=%llu fit_coverage=%g holdout_draws=%d "
        "worst_relative_deviation=%g max_relative_95pct_halfwidth=%g\n",
        spec.method,
        looks,
        rank,
        spec.boundary,
        pfa,
        seen.size(),
        static_cast<unsigned long long>(info.trials_per_geometry),
        info.coverage,
        trial_count,
        worst_delta,
        worst_halfwidth);
    std::fflush(stdout);
  }

  void check_cascade_device(cudaStream_t stream) {
    constexpr Index trials = 32768;
    constexpr double range_p = .08, doppler_p = .12;
    const CfarStencil spec{CURF_CFAR_CA, 1, CURF_CFAR_CLIPPED, {2, 0}, {0, 0}, {1, 0}, 0};
    const auto range = CfarCalibration::prepare(spec, range_p, {.seed = 1}, stream);
    const auto doppler = CfarCalibration::prepare(spec, doppler_p, {.seed = 2}, stream);
    Buffer<double> values(trials * 4);
    Buffer<Index> coordinates(trials * 8), written(trials);
    Buffer<std::uint32_t> status(trials);
    Buffer<std::uint8_t> overflow(trials);
    const DLDevice device{kDLCUDAManaged, 0};
    const auto p =
        curf::make_tensor_descriptor(values.data, std::array<Index, 3>{trials, 2, 2}, device);
    const auto out =
        curf::make_tensor_descriptor(coordinates.data, std::array<Index, 3>{trials, 4, 2}, device);
    const auto n = vector_view(written, trials);
    const auto s = vector_view(status, trials);
    const auto o = vector_view(overflow, trials);
    std::mt19937_64 rng(231819);
    for (Index i = 0; i < trials * 4; ++i) values[i] = exponential(rng);
    cfar_detect_range_doppler<double>(p.dl_tensor(),
                                      range,
                                      doppler,
                                      {.coordinates = out.dl_tensor(),
                                       .written_count = n.dl_tensor(),
                                       .overflow = o.dl_tensor(),
                                       .status = s.dl_tensor()},
                                      {},
                                      stream);
    check(cudaStreamSynchronize(stream));

    int detections = 0;
    const double r = (1 - range_p) / range_p, d = (1 - doppler_p) / doppler_p;
    const double joint = 1 - r / (1 + r) - d / (1 + d) + 1 / (1 + 1 / r + 1 / d);
    for (Index i = 0; i < trials; ++i) {
      bool passed = false;
      for (Index j = 0; j < written[i]; ++j)
        passed |= coordinates[i * 8 + j * 2] == 0 && coordinates[i * 8 + j * 2 + 1] == 0;
      const bool expected = values[i * 4] > std::max(r * values[i * 4 + 1], d * values[i * 4 + 2]);
      require(!status[i] && !overflow[i] && passed == expected, "directional cascade CPU parity");
      detections += passed;
    }
    require(std::abs(static_cast<double>(detections) / trials - joint) <
                5 * std::sqrt(joint * (1 - joint) / trials),
            "GPU cascade joint false-alarm rate");
  }

  void check_cascade_joint(cudaStream_t stream) {
    // Two disjoint direction stencils share their CUT. For independent
    // exponential cells and one reference per direction, the event is
    // CUT>max(aR*R,aD*D). Condition on the common CUT to find the joint rate.
    constexpr double range_p = .001;
    constexpr double doppler_p = .0001;
    const CfarStencil spec{CURF_CFAR_CA, 1, CURF_CFAR_CLIPPED, {2, 0}, {0, 0}, {1, 0}, 0};
    const auto range = CfarCalibration::prepare(spec, range_p, {.seed = 1}, stream);
    const auto doppler = CfarCalibration::prepare(spec, doppler_p, {.seed = 2}, stream);
    const auto r = range.coefficients()[1];
    const auto d = doppler.coefficients()[1];
    const double joint = 1 - r / (1 + r) - d / (1 + d) + 1 / (1 + 1 / r + 1 / d);
    require(joint > range_p * doppler_p && joint < doppler_p, "independent CUT integral");
    std::mt19937_64 rng(902015);
    double cumulative = 0, squared = 0;
    constexpr int trials = 131072;
    for (int i = 0; i < trials; ++i) {
      const double cut = exponential(rng);
      const double pass = std::expm1(-cut / r) * std::expm1(-cut / d);
      cumulative += pass;
      squared += pass * pass;
    }
    const double estimate = cumulative / trials;
    const double se = std::sqrt((squared / trials - estimate * estimate) / (trials - 1));
    require(se < joint * .01 && std::abs(estimate - joint) <= 4 * se,
            "held-out shared-CUT directional cascade");
    std::printf("cascade range=%g Doppler=%g joint=%g held_out=%g se=%g\n",
                range_p,
                doppler_p,
                joint,
                estimate,
                se);
  }
}  // namespace

int main() {
  try {
    const Stream stream;
    check_analytic_extremes(stream.value);
    std::uint64_t validation_seed = UINT64_C(0x689c9f3281e0d414);
    for (const auto method : {CURF_CFAR_CA, CURF_CFAR_GO, CURF_CFAR_SO, CURF_CFAR_OS}) {
      const Index rank = method == CURF_CFAR_OS ? 1 : 0;
      const CfarStencil clipped{method, 1, CURF_CFAR_CLIPPED, {5, 0}, {0, 0}, {2, 0}, rank};
      const CfarStencil circular{method, 1, CURF_CFAR_CIRCULAR, {5, 0}, {0, 0}, {2, 0}, rank};
      const CfarStencil guarded{method, 1, CURF_CFAR_CLIPPED, {7, 0}, {1, 0}, {2, 0}, rank};
      const CfarStencil grid{method, 2, CURF_CFAR_CLIPPED, {3, 3}, {0, 0}, {1, 1}, rank};
      for (const auto& spec : {clipped, circular, guarded, grid}) {
        for (const auto target : {1e-3, 1e-4}) {
          for (const auto looks : {1, 2})
            evaluate_case(spec, target, looks, stream.value, validation_seed);
        }
      }
    }
    for (const auto method : {CURF_CFAR_GO, CURF_CFAR_SO}) {
      const auto guarded =
          make_cfar_stencil_2d(static_cast<CfarMethod>(method), {5, 5}, {1, 1}, {1, 1});
      const auto single_axis =
          make_cfar_stencil_2d(static_cast<CfarMethod>(method), {3, 2}, {0, 0}, {1, 0});
      evaluate_case(guarded, 1e-4, 2, stream.value, validation_seed);
      evaluate_case(single_axis, 1e-4, 2, stream.value, validation_seed);
    }
    const auto clamped_os = make_cfar_stencil_2d(CfarMethod::os, {3, 3}, {0, 0}, {1, 1}, 5);
    for (const int looks : {1, 2})
      evaluate_case(clamped_os, 1e-4, looks, stream.value, validation_seed);
    check_cascade_joint(stream.value);
    check_cascade_device(stream.value);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
