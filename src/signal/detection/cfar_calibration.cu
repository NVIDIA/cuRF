// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <curand_kernel.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cub/device/device_radix_sort.cuh>
#include <limits>
#include <map>
#include <memory>
#include <vector>

#include "cfar_calibration.cuh"
#include "checked_layout.cuh"
#include "common/processing/c_api_guard.hpp"
#include "common/processing/metadata_regions.hpp"

namespace curf::detail::detection {
  namespace {
    constexpr std::uint64_t batch_trials = UINT64_C(1) << 20;
    constexpr std::uint64_t max_trials = UINT64_C(1000000000000);
    constexpr std::uint64_t max_retained = UINT64_C(16777216);
    constexpr std::int64_t max_half_width = 8191;
    constexpr std::int64_t max_window_cells = 16384;
    constexpr std::uint64_t geometry_seed_stride = UINT64_C(0x9e3779b97f4a7c15);

    struct Pattern {
      int counts[9]{};
      int references = 0;
      int legacy_index = 0;
      int available_axes = 0;
      int index = 0;
      int representative = 0;
    };

    bool is_goso(std::uint32_t method) { return method == CURF_CFAR_GO || method == CURF_CFAR_SO; }

    int side_count(int negative, int positive) {
      return negative && positive ? std::min(negative, positive) : std::max(negative, positive);
    }

    Pattern pattern_at(const Stencil& stencil, int y, int x) {
      const bool circular = stencil.spec.boundary == CURF_CFAR_CIRCULAR;
      const int coordinates[]{y, x};
      int outer[2][3]{{0, 1, 0}, {0, 1, 0}};
      int inner[2][3]{{0, 1, 0}, {0, 1, 0}};
      for (std::uint32_t axis = 0; axis < stencil.spec.dimensions; ++axis) {
        const int position = coordinates[axis];
        const int right = static_cast<int>(stencil.spec.extent[axis]) - 1 - position;
        const int radius = stencil.half(axis);
        const int guard = static_cast<int>(stencil.spec.guard[axis]);
        outer[axis][0] = circular ? radius : std::min(position, radius);
        outer[axis][2] = circular ? radius : std::min(right, radius);
        inner[axis][0] = circular ? guard : std::min(position, guard);
        inner[axis][2] = circular ? guard : std::min(right, guard);
      }

      Pattern result;
      int sides[4]{};
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
          const int count = outer[0][row] * outer[1][column] - inner[0][row] * inner[1][column];
          result.counts[row * 3 + column] = count;
          result.references += count;
          if (row != 1) sides[row / 2] += count;
          if (column != 1) sides[2 + column / 2] += count;
        }
      }
      result.legacy_index =
          side_count(side_count(sides[0], sides[1]), side_count(sides[2], sides[3]));
      result.available_axes = (sides[0] || sides[1]) + (sides[2] || sides[3]);
      result.index = stencil.index(y, x, result.references);
      result.representative = result.index;
      return result;
    }

    struct CalibrationPlan {
      Stencil stencil;
      curf_cfar_calibration_info info{};
      std::vector<Pattern> patterns;
    };

    CalibrationPlan geometry(const curf_cfar_stencil* spec, std::int64_t looks) {
      if (!spec || spec->dimensions < 1 || spec->dimensions > 2 || spec->method < CURF_CFAR_CA ||
          spec->method > CURF_CFAR_OS ||
          (spec->boundary != CURF_CFAR_CLIPPED &&
           !(spec->dimensions == 1 && spec->boundary == CURF_CFAR_CIRCULAR)) ||
          spec->os_rank < 0 || (spec->method != CURF_CFAR_OS && spec->os_rank != 0) || looks < 1 ||
          looks > 1024)
        throw std::invalid_argument("Invalid CFAR stencil or independent look count");
      if (spec->dimensions == 1 && (spec->extent[1] || spec->guard[1] || spec->training[1]))
        throw std::invalid_argument("Unused CFAR stencil axis must be zero");

      CalibrationPlan plan;
      plan.stencil.spec = *spec;
      plan.info.stencil = *spec;
      plan.info.independent_looks = looks;
      std::int64_t footprint = 1;
      bool training = false;
      for (std::uint32_t axis = 0; axis < spec->dimensions; ++axis) {
        const std::int64_t extent = spec->extent[axis];
        const std::int64_t guard = spec->guard[axis];
        const std::int64_t width = spec->training[axis];
        if (extent <= 0 || extent > INT32_MAX || width < 0 || guard < 0 || guard > max_half_width ||
            width > max_half_width - guard)
          throw std::invalid_argument("Invalid CFAR grid or half-extent");
        const auto full_width = 2 * (guard + width) + 1;
        if (spec->boundary == CURF_CFAR_CIRCULAR && full_width > extent)
          throw std::invalid_argument("Circular CFAR window visits samples more than once");
        footprint *= std::min(extent, full_width);
        training |= width != 0;
        if (spec->boundary != CURF_CFAR_CIRCULAR)
          plan.stencil.patterns[axis] = static_cast<int>(std::min(extent, full_width));
      }
      if (!training) throw std::invalid_argument("CFAR requires a training extent");
      if (footprint > max_window_cells)
        unsupported("CFAR stencil exceeds 16384 reachable window cells");

      int max_references = 0;
      for (int y = 0; y < plan.stencil.patterns[0]; ++y) {
        const int cy = plan.stencil.coordinate(0, y);
        for (int x = 0; x < plan.stencil.patterns[1]; ++x) {
          const Pattern pattern = pattern_at(plan.stencil, cy, plan.stencil.coordinate(1, x));
          plan.patterns.push_back(pattern);
          max_references = std::max(max_references, pattern.references);
        }
      }

      plan.stencil.maximum_references = max_references;
      if (spec->method == CURF_CFAR_OS) {
        if (max_references > max_os_references)
          unsupported("OS-CFAR supports at most 512 references");
        if (spec->os_rank >= std::max(1, max_references))
          throw std::invalid_argument("OS rank exceeds maximum reachable training count");
      }
      const int coefficient_count = is_goso(spec->method)
                                        ? plan.stencil.patterns[0] * plan.stencil.patterns[1]
                                        : max_references + 1;
      plan.info.coefficients = static_cast<std::uint64_t>(coefficient_count);
      std::vector<bool> seen(coefficient_count);
      for (const auto& pattern : plan.patterns) {
        if (pattern.references && !seen[pattern.index]) {
          seen[pattern.index] = true;
          ++plan.info.geometries;
        }
      }
      return plan;
    }

    void share_reflected_geometries(CalibrationPlan& plan) {
      using Signature = std::array<int, 9>;
      std::map<Signature, int> representatives;
      for (auto& pattern : plan.patterns) {
        if (!pattern.references) continue;
        Signature canonical;
        std::copy_n(pattern.counts, canonical.size(), canonical.begin());
        for (int reflect_y : {0, 1}) {
          for (int reflect_x : {0, 1}) {
            Signature signature;
            for (int y = 0; y < 3; ++y)
              for (int x = 0; x < 3; ++x)
                signature[y * 3 + x] =
                    pattern.counts[(reflect_y ? 2 - y : y) * 3 + (reflect_x ? 2 - x : x)];
            canonical = std::min(canonical, signature);
          }
        }
        pattern.representative =
            representatives.try_emplace(canonical, pattern.index).first->second;
      }
      plan.info.geometries = representatives.size();
    }

    // Accumulate a binomial tail relative to the modal mass. Starting at the
    // mode also works for extremes whose individual probabilities underflow.
    long double binomial_cdf(std::uint64_t n, long double p, std::uint64_t upper) {
      if (p <= 0 || upper >= n) return 1;
      if (p >= 1) return 0;
      const auto mode = static_cast<std::uint64_t>((n + 1) * p);
      long double sum = 1;
      long double tail = mode <= upper ? 1 : 0;
      long double mass = 1;
      for (std::uint64_t j = mode; j > 0;) {
        mass *= (j / static_cast<long double>(n - j + 1)) * ((1 - p) / p);
        --j;
        sum += mass;
        if (j <= upper) tail += mass;
        if (mass < sum * 1e-24L) break;
      }
      mass = 1;
      for (std::uint64_t j = mode; j < n;) {
        mass *= ((n - j) / static_cast<long double>(j + 1)) * (p / (1 - p));
        ++j;
        sum += mass;
        if (j <= upper) tail += mass;
        if (mass < sum * 1e-24L) break;
      }
      return tail / sum;
    }

    double tail_event_reference_budget(double pfa) { return std::ceil(100.0 / pfa); }

    void budget(curf_cfar_calibration_info& info, std::uint64_t override_trials) {
      if (override_trials > max_trials) unsupported("CFAR trial count exceeds supported limit");
      const long double p = info.pfa;
      const long double e = info.relative_error;
      const long double confidence = info.confidence;
      long double lo = 0, hi = 16;
      for (int i = 0; i < 80; ++i) {
        const long double middle = (lo + hi) / 2;
        if (std::erfc(middle / std::sqrt(2.0L)) > 1 - confidence)
          lo = middle;
        else
          hi = middle;
      }

      auto n = override_trials;
      if (!n) {
        const long double initial = std::ceil(std::max(4096.0L, hi * hi * (1 - p) / (e * e * p)));
        if (initial > max_trials) unsupported("Automatic CFAR trial count exceeds supported limit");
        n = static_cast<std::uint64_t>(initial);
      }
      for (;;) {
        const auto rank = static_cast<std::uint64_t>(std::max(1.0L, std::round(n * p)));
        if (rank > max_retained) unsupported("CFAR retained quantile exceeds memory limit");
        const long double lower = binomial_cdf(n, (1 - e) * p, rank - 1);
        const long double upper = binomial_cdf(n, (1 + e) * p, rank - 1);
        info.coverage = static_cast<double>(std::max(0.0L, lower - upper));
        if (override_trials || info.coverage >= confidence) {
          info.trials_per_geometry = n;
          info.tail_rank = rank;
          break;
        }
        n += n / 50 + 1;
        if (n > max_trials) unsupported("Automatic CFAR trial count exceeds supported limit");
      }

      info.total_trials = checked_span_multiply(info.geometries, info.trials_per_geometry);
      info.expected_tail_events = static_cast<double>(n * p);
      if (static_cast<double>(n) < tail_event_reference_budget(info.pfa))
        info.warnings |= CURF_CFAR_LOW_TAIL;
      if (info.coverage < confidence) info.warnings |= CURF_CFAR_LOW_COVERAGE;
    }

    bool probability(double value) { return value > 0 && value < 1; }

    CalibrationPlan plan(const curf_cfar_stencil* stencil,
                         std::int64_t looks,
                         double pfa,
                         double relative_error,
                         double confidence,
                         std::uint64_t trials,
                         std::uint64_t seed) {
      if (!probability(pfa) || !probability(relative_error) || !probability(confidence))
        throw std::invalid_argument("Pfa, relative error and confidence must lie in (0,1)");

      if (trials > max_trials) unsupported("CFAR trial count exceeds supported limit");
      auto result = geometry(stencil, looks);
      if (is_goso(stencil->method)) share_reflected_geometries(result);
      auto& info = result.info;
      info.method =
          stencil->method == CURF_CFAR_CA || (stencil->method == CURF_CFAR_OS && looks == 1)
              ? CURF_CFAR_ANALYTIC
              : CURF_CFAR_MONTE_CARLO;
      info.pfa = pfa;
      info.algorithm_version = 2;
      info.table_format = CURF_CFAR_NATIVE_TABLE;
      if (info.method == CURF_CFAR_MONTE_CARLO && info.geometries) {
        info.seed = seed;
        info.relative_error = relative_error;
        info.confidence = confidence;
        budget(info, trials);
      }
      return result;
    }

    double analytic_alpha(const curf_cfar_calibration_info& info, int references) {
      const auto looks = info.independent_looks;
      const auto method = info.stencil.method;
      const int rank =
          static_cast<int>(std::min<std::int64_t>(info.stencil.os_rank, references - 1));
      const long double target = std::log(static_cast<long double>(info.pfa));
      if (method == CURF_CFAR_CA && looks == 1)
        return static_cast<double>(references * std::expm1(-target / references));

      auto log_pfa = [&](long double multiplier) {
        if (method == CURF_CFAR_OS) {
          long double result = 0;
          for (int i = 0; i <= rank; ++i) result -= std::log1p(multiplier / (references - i));
          return result;
        }
        const long double scaled = multiplier / references;
        const long double ratio = scaled / (1 + scaled);
        const long double shape = references * looks;
        long double log_term = 0;
        long double log_sum = 0;
        for (int i = 1; i < looks; ++i) {
          log_term += std::log((shape + i - 1) * ratio / i);
          const auto max_term = std::max(log_sum, log_term);
          log_sum = max_term + std::log1p(std::exp(std::min(log_sum, log_term) - max_term));
        }
        return log_sum - shape * std::log1p(scaled);
      };

      // Start bisection with bounds at most a factor of two apart so its
      // fixed iteration count resolves small multipliers in relative terms.
      constexpr long double maximum = std::numeric_limits<double>::max();
      long double lo = 1;
      long double hi = 1;
      while (log_pfa(lo) < target) {
        hi = lo;
        lo /= 2;
      }
      while (log_pfa(hi) > target) {
        if (hi == maximum) unsupported("CFAR coefficient exceeds float64 range");
        lo = hi;
        hi = std::min(2 * hi, maximum);
      }
      for (int i = 0; i < 70; ++i) {
        const auto middle = (lo + hi) / 2;
        if (log_pfa(middle) > target)
          lo = middle;
        else
          hi = middle;
      }
      return static_cast<double>((lo + hi) / 2);
    }

    __device__ double sample_gamma(int shape, curandStatePhilox4_32_10_t* rng) {
      if (shape == 1) {
        double u = curand_uniform_double(rng);
        while (u == 1) u = curand_uniform_double(rng);
        return -log(u);
      }
      const double d = shape - 1.0 / 3.0;
      const double scale = rsqrt(9 * d);
      for (;;) {
        const double x = curand_normal_double(rng);
        const double t = 1 + scale * x;
        if (t <= 0) continue;
        const double v = t * t * t;
        const double u = curand_uniform_double(rng);
        const double x2 = x * x;
        if (u < 1 - 0.0331 * x2 * x2 || log(u) < 0.5 * x2 + d * (1 - v + log(v))) return d * v;
      }
    }

    template <int OsCapacity>
    __global__ void calibration_ratios(Pattern pattern,
                                       int looks,
                                       int rank,
                                       bool greatest,
                                       std::uint64_t seed,
                                       std::uint64_t start,
                                       int count,
                                       double* ratios) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
           index += gridDim.x * blockDim.x) {
        curandStatePhilox4_32_10_t rng;
        curand_init(seed, start + index, 0, &rng);
        double noise;
        if constexpr (OsCapacity > 0) {
          double references[OsCapacity];
          for (int i = 0; i < pattern.references; ++i) references[i] = sample_gamma(looks, &rng);
          noise =
              order_statistic(references, pattern.references, min(rank, pattern.references - 1));
        } else {
          double sums[4]{};
          int sides[4]{};
          for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
              const int cells = pattern.counts[row * 3 + column];
              if (!cells) continue;
              const double sum = sample_gamma(looks * cells, &rng);
              if (row != 1) {
                sums[row / 2] += sum;
                sides[row / 2] += cells;
              }
              if (column != 1) {
                sums[2 + column / 2] += sum;
                sides[2 + column / 2] += cells;
              }
            }
          }
          for (int side = 0; side < 4; ++side)
            if (sides[side]) sums[side] /= sides[side];
          noise = goso_statistic(sums, sides, greatest);
        }

        const double cut = sample_gamma(looks, &rng);
        ratios[index] = noise > 0 ? cut / noise : (cut > 0 ? CUDART_INF : 0.0);
      }
    }

    double sampled_alpha(const curf_cfar_calibration_info& info,
                         const Pattern& pattern,
                         double* device_batch,
                         std::vector<double>& tail,
                         cudaStream_t stream) {
      const bool os = info.stencil.method == CURF_CFAR_OS;
      const bool greatest = info.stencil.method == CURF_CFAR_GO;
      const int looks = static_cast<int>(info.independent_looks);
      const auto seed = info.seed ^ (geometry_seed_stride * (pattern.index + 1));
      const int batch_size = static_cast<int>(std::min(batch_trials, info.trials_per_geometry));
      const bool sort = info.tail_rank < static_cast<std::uint64_t>(batch_size / 8);
      Scratch sorted(sort ? batch_size * sizeof(double) : 0, stream);
      const auto sort_ratios = [&](void* storage, std::size_t& bytes, int count) {
        return cub::DeviceRadixSort::SortKeysDescending(storage,
                                                        bytes,
                                                        device_batch,
                                                        sorted.as<double>(),
                                                        count,
                                                        0,
                                                        64,
                                                        stream);
      };
      std::size_t sort_bytes = 0;
      if (sort) {
        cuda_check(sort_ratios(nullptr, sort_bytes, batch_size));
        const auto remainder = static_cast<int>(info.trials_per_geometry % batch_size);
        if (info.tail_rank < static_cast<std::uint64_t>(remainder)) {
          std::size_t remainder_bytes = 0;
          cuda_check(sort_ratios(nullptr, remainder_bytes, remainder));
          sort_bytes = std::max(sort_bytes, remainder_bytes);
        }
      }
      Scratch sort_scratch(sort_bytes, stream);
      tail.clear();
      for (std::uint64_t first = 0; first < info.trials_per_geometry;) {
        const auto count =
            static_cast<int>(std::min(batch_trials, info.trials_per_geometry - first));
        const auto launch = [&]<int Capacity>() {
          calibration_ratios<Capacity>
              <<<blocks(count), threads, 0, stream>>>(pattern,
                                                      looks,
                                                      static_cast<int>(info.stencil.os_rank),
                                                      greatest,
                                                      seed,
                                                      first,
                                                      count,
                                                      device_batch);
        };
        if (!os)
          launch.template operator()<0>();
        else if (pattern.references <= 32)
          launch.template operator()<32>();
        else if (pattern.references <= 128)
          launch.template operator()<128>();
        else
          launch.template operator()<max_os_references>();
        cuda_check(cudaGetLastError());
        const double* samples = device_batch;
        std::size_t keep = count;
        if (sort && info.tail_rank < static_cast<std::uint64_t>(count)) {
          std::size_t bytes = sort_bytes;
          cuda_check(sort_ratios(sort_scratch.as<void>(), bytes, count));
          samples = sorted.as<double>();
          keep = info.tail_rank;
        }
        const std::size_t retained = tail.size();
        tail.resize(retained + keep);
        cuda_check(cudaMemcpyAsync(tail.data() + retained,
                                   samples,
                                   keep * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        cuda_check(cudaStreamSynchronize(stream));
        if (tail.size() > info.tail_rank) {
          std::nth_element(tail.begin(),
                           tail.begin() + info.tail_rank,
                           tail.end(),
                           std::greater<double>{});
          tail.resize(info.tail_rank);
        }
        first += count;
      }
      sort_scratch.close();
      sorted.close();
      return *std::min_element(tail.begin(), tail.end());
    }

    void warn(const curf_cfar_calibration_info& info) {
      if (!info.warnings) return;
      constexpr const char* names[]{"CA", "GO", "SO", "OS"};
      const char* method = names[info.stencil.method - CURF_CFAR_CA];
      const double reference = tail_event_reference_budget(info.pfa);
      char budget_text[48]{};
      if (reference < 0x1p64L)
        std::snprintf(budget_text,
                      sizeof(budget_text),
                      "%llu",
                      static_cast<unsigned long long>(reference));
      else
        std::snprintf(budget_text, sizeof(budget_text), "exceeds uint64 range");
      std::fprintf(stderr,
                   "cuRF CFAR calibration warning for %s at Pfa %.9g: %llu trials per "
                   "geometry, %.9g expected tail events (100-event reference budget %s), "
                   "coverage %.6g requested %.6g\n",
                   method,
                   info.pfa,
                   static_cast<unsigned long long>(info.trials_per_geometry),
                   info.expected_tail_events,
                   budget_text,
                   info.coverage,
                   info.confidence);
    }

    void upload(CalibrationPlan& plan,
                std::vector<double> coefficients,
                cudaStream_t stream,
                curf_cfar_calibration** output) {
      auto calibration = std::make_unique<curf_cfar_calibration>();
      calibration->stencil = plan.stencil;
      calibration->host_coefficients = std::move(coefficients);
      calibration->info = plan.info;
      driver_check(driver::context_current(&calibration->context));
      const std::size_t bytes = calibration->host_coefficients.size() * sizeof(double);
      double* device = nullptr;
      cuda_check(cudaMalloc(&device, bytes));
      try {
        cuda_check(cudaMemcpyAsync(device,
                                   calibration->host_coefficients.data(),
                                   bytes,
                                   cudaMemcpyHostToDevice,
                                   stream));
        cuda_check(cudaStreamSynchronize(stream));
      } catch (...) {
        static_cast<void>(cudaFree(device));
        throw;
      }
      calibration->device_coefficients = device;
      *output = calibration.release();
    }

    void prepare(CalibrationPlan& plan, cudaStream_t stream, curf_cfar_calibration** output) {
      if (!output) throw std::invalid_argument("Calibration output is required");
      check_stream_context(stream);
      reject_capture(stream);
      warn(plan.info);
      std::vector<double> coefficients(plan.info.coefficients, 0);
      Scratch batch(std::min(batch_trials, plan.info.trials_per_geometry) * sizeof(double), stream);
      std::vector<double> tail;
      for (const auto& pattern : plan.patterns) {
        if (!pattern.references || coefficients[pattern.index] > 0) continue;
        if (pattern.representative != pattern.index) {
          coefficients[pattern.index] = coefficients[pattern.representative];
          continue;
        }
        const double alpha =
            plan.info.method == CURF_CFAR_ANALYTIC
                ? analytic_alpha(plan.info, pattern.references)
                : sampled_alpha(plan.info, pattern, batch.as<double>(), tail, stream);
        if (!(alpha > 0) || !std::isfinite(alpha))
          unsupported("CFAR generated coefficient is outside the representable positive range");
        coefficients[pattern.index] = alpha;
      }
      batch.close();
      upload(plan, std::move(coefficients), stream, output);
    }
  }  // namespace
}  // namespace curf::detail::detection

using namespace curf::detail;
using namespace curf::detail::detection;

extern "C" curf_status curf_cfar_plan(const curf_cfar_stencil* stencil,
                                      std::int64_t looks,
                                      double pfa,
                                      double relative_error,
                                      double confidence,
                                      std::uint64_t trials,
                                      std::uint64_t seed,
                                      curf_cfar_calibration_info* info,
                                      curf_error* error) {
  return guard_call("curf_cfar_plan", error, [&] {
    if (!info) throw std::invalid_argument("Calibration plan output is required");
    *info = plan(stencil, looks, pfa, relative_error, confidence, trials, seed).info;
  });
}

extern "C" curf_status curf_cfar_prepare(const curf_cfar_stencil* stencil,
                                         std::int64_t looks,
                                         double pfa,
                                         double relative_error,
                                         double confidence,
                                         std::uint64_t trials,
                                         std::uint64_t seed,
                                         cudaStream_t stream,
                                         curf_cfar_calibration** output,
                                         curf_error* error) {
  return guard_call("curf_cfar_prepare", error, [&] {
    auto description = plan(stencil, looks, pfa, relative_error, confidence, trials, seed);
    prepare(description, stream, output);
  });
}

extern "C" curf_status curf_cfar_import(const curf_cfar_stencil* stencil,
                                        std::int64_t looks,
                                        std::uint32_t format,
                                        const double* coefficients,
                                        std::uint64_t count,
                                        cudaStream_t stream,
                                        curf_cfar_calibration** output,
                                        curf_error* error) {
  return guard_call("curf_cfar_import", error, [&] {
    if (!output || !coefficients ||
        (format != CURF_CFAR_NATIVE_TABLE && format != CURF_CFAR_HOLOSCAN_TABLE &&
         format != CURF_CFAR_HOLOSCAN_LEGACY_TABLE))
      throw std::invalid_argument("Invalid CFAR coefficient import arguments");
    auto description = geometry(stencil, looks);
    const bool compact = format != CURF_CFAR_NATIVE_TABLE && is_goso(stencil->method);
    if (compact && stencil->dimensions != 2)
      throw std::invalid_argument("Holoscan GO/SO table import requires a 2D stencil");
    if (!compact && count < description.info.coefficients)
      throw std::invalid_argument("CFAR coefficient import does not cover the stencil");

    std::vector<double> table(description.info.coefficients, 0);
    for (const auto& pattern : description.patterns) {
      if (!pattern.references) continue;
      if (format == CURF_CFAR_HOLOSCAN_LEGACY_TABLE && stencil->method == CURF_CFAR_SO &&
          pattern.available_axes != 2)
        throw std::invalid_argument("Legacy Holoscan SO uses a different empty-axis statistic");
      const auto index = static_cast<std::uint64_t>(compact ? pattern.legacy_index : pattern.index);
      if (index >= count || !(coefficients[index] > 0) || !std::isfinite(coefficients[index]))
        throw std::invalid_argument("A reachable CFAR coefficient is missing or invalid");
      table[pattern.index] = coefficients[index];
    }
    description.info.method = CURF_CFAR_IMPORTED;
    description.info.table_format = format;
    description.info.pfa = std::numeric_limits<double>::quiet_NaN();
    check_stream_context(stream);
    reject_capture(stream);
    upload(description, std::move(table), stream, output);
  });
}

extern "C" curf_status curf_cfar_get(const curf_cfar_calibration* calibration,
                                     curf_cfar_calibration_info* info,
                                     const double** coefficients,
                                     curf_error* error) {
  return guard_call("curf_cfar_get", error, [&] {
    if (!calibration || (!info && !coefficients))
      throw std::invalid_argument("Calibration and at least one query output are required");
    if (info && coefficients) {
      const auto info_region =
          make_metadata_region(reinterpret_cast<std::uintptr_t>(info), sizeof(*info));
      const auto coefficients_region =
          make_metadata_region(reinterpret_cast<std::uintptr_t>(coefficients),
                               sizeof(*coefficients));
      require_disjoint_metadata(info_region, coefficients_region);
    }
    if (info) *info = calibration->info;
    if (coefficients) *coefficients = calibration->host_coefficients.data();
  });
}

extern "C" curf_status curf_cfar_destroy(curf_cfar_calibration* calibration, curf_error* error) {
  return guard_call("curf_cfar_destroy", error, [&] {
    if (!calibration) return;
    CUcontext current = nullptr;
    driver_check(driver::context_current(&current));
    if (current != calibration->context)
      throw std::invalid_argument("Calibration destruction requires its original CUDA context");
    const std::unique_ptr<curf_cfar_calibration> owner(calibration);
    cuda_check(cudaFree(const_cast<double*>(owner->device_coefficients)));
  });
}
