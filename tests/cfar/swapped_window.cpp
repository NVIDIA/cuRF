// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CA-CFAR with a training window larger than the map.
 *
 * A 3 x 4 f64 map with a 3 x 7 mask (doppler_train 1, doppler_guard 0,
 * range_train 2, range_guard 1) has more mask elements than map cells, so the
 * detector uses the reverse order of the original swapped convolution. One
 * cell is +Inf. The noise map
 * must equal the host sum over the nonzero mask entries with zero padding,
 * the unswapped order: +Inf where the Inf cell lies under a training cell and
 * the exact integer sum elsewhere, never NaN. The power values are small
 * integers, so every finite sum is exact in any order.
 */
#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <curf/core/allocator.hpp>
#include <curf/core/tensor.hpp>
#include <detection/cfar_internal.hpp>
#include <limits>
#include <string>
#include <vector>

namespace {
  using namespace curf;

  constexpr std::int64_t kRows = 3, kColumns = 4;
  constexpr std::int64_t kInfRow = 1, kInfColumn = 1;

  int failures = 0;

  void check(bool condition, const std::string& what) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
  }

  bool ok(Status status, const char* what) {
    check(is_ok(status), what);
    return is_ok(status);
  }

  bool cuda_ok(cudaError_t error, const char* what) {
    check(error == cudaSuccess, std::string(what) + ": " + cudaGetErrorString(error));
    return error == cudaSuccess;
  }

  // Training mask [2*(dt+dg)+1, 2*(rt+rg)+1]: ones with the guard rectangle,
  // including the cell under test, cleared.
  std::vector<double> host_mask(const dsp::CfarOptions& options,
                                std::int64_t& rows,
                                std::int64_t& columns) {
    rows = 2 * (std::int64_t{options.doppler_train} + options.doppler_guard) + 1;
    columns = 2 * (std::int64_t{options.range_train} + options.range_guard) + 1;
    std::vector<double> mask(static_cast<std::size_t>(rows * columns), 1.0);
    for (std::int64_t r = options.doppler_train;
         r < std::int64_t{options.doppler_train} + 2 * options.doppler_guard + 1;
         ++r)
      for (std::int64_t c = options.range_train;
           c < std::int64_t{options.range_train} + 2 * options.range_guard + 1;
           ++c)
        mask[static_cast<std::size_t>(r * columns + c)] = 0.0;
    return mask;
  }
  bool coefficient_table(Stream& stream, MemoryPool& pool) {
    namespace cfar = dsp::cfar_detail;
    constexpr std::array<std::int64_t, 3> shape{1, 4, 8};
    dsp::CfarOptions options{1, 0, 1, 0, 1, 8, std::nextafter(1., 0.)};
    const auto count = cfar::stage_coefficient_count(options);
    check(count == 3, "configured row broadcasts and needs three coefficients");
    Tensor input, power, noise, metric, alpha;
    for (Tensor* role : {&input, &power, &noise, &metric})
      if (!ok(Tensor::allocate(pool, DType::f64, shape, stream, *role), "compact CFAR map"))
        return false;
    if (!ok(Tensor::allocate(pool, DType::f64, std::array{count}, stream, alpha), "compact table"))
      return false;
    const cfar::Outputs output{cfar::array(power), cfar::array(noise), cfar::array(metric)};
    const auto source = cfar::array(input);
    check(!is_ok(cfar::prepare_stage(options, {}, stream)), "required table refused");
    check(!is_ok(cfar::prepare_stage(options, metric, stream)), "wrong table layout refused");
    auto invalid = options;
    invalid.false_alarm_probability = 0;
    check(!is_ok(cfar::stage_preflight(DType::f64, source, output, invalid, alpha, stream)),
          "preflight refuses invalid Pfa");

    std::array<double, 32> values;
    values.fill(1.);
    if (!cuda_ok(cudaMemcpyAsync(input.data(),
                                 values.data(),
                                 sizeof(values),
                                 cudaMemcpyHostToDevice,
                                 stream.handle()),
                 "unit input") ||
        !ok(cfar::prepare_stage(options, alpha, stream), "prepare compact table") ||
        !ok(cfar::stage_preflight(DType::f64, source, output, options, alpha, stream),
            "broadcast preflight") ||
        !ok(cfar::run(DType::f64, source, output, alpha, options, stream), "broadcast run") ||
        !ok(stream.synchronize(), "broadcast synchronize"))
      return false;
    std::array<double, 32> metrics;
    if (!cuda_ok(cudaMemcpy(metrics.data(), metric.data(), sizeof(metrics), cudaMemcpyDeviceToHost),
                 "broadcast metric"))
      return false;
    for (int row = 0; row < 4; ++row)
      for (int col = 0; col < 8; ++col) {
        const int configured_training = col == 0 || col == 7 ? 1 : 2;
        const int actual_training = (1 + configured_training) * (row == 0 || row == 3 ? 2 : 3) - 1;
        const double scale =
            std::expm1(-std::log(options.false_alarm_probability) / configured_training);
        check(std::abs(metrics[row * 8 + col] * actual_training * scale - 1.) < 1e-14,
              "compact table indexes the broadcast configured count");
      }
    for (const std::int64_t columns : {1, 8}) {
      options = {0, 0, 0, 0, 1, columns, .5};
      const bool table = cfar::stage_coefficient_count(options) == 1;
      check(table == (columns > 1), "zero-training setup chooses correct storage path");
      Tensor zero_table;
      if (table && !ok(Tensor::allocate(pool,
                                        DType::f64,
                                        std::array<std::int64_t, 1>{1},
                                        stream,
                                        zero_table),
                       "zero table"))
        return false;
      if (!table)
        check(!is_ok(cfar::prepare_stage(options, alpha, stream)), "unused table refused");
      if (!ok(cfar::prepare_stage(options, zero_table, stream), "zero-training prepare") ||
          !ok(cfar::stage_preflight(DType::f64, source, output, options, zero_table, stream),
              "zero-training preflight") ||
          !ok(cfar::run(DType::f64, source, output, zero_table, options, stream),
              "zero-training run") ||
          !ok(stream.synchronize(), "zero-training sync") ||
          !cuda_ok(
              cudaMemcpy(metrics.data(), metric.data(), sizeof(metrics), cudaMemcpyDeviceToHost),
              "zero-training metric"))
        return false;
      for (double value : metrics) check(std::isnan(value), "zero training publishes a NaN");
    }
    return true;
  }
}  // namespace

int main() {
  dsp::CfarOptions options{};
  options.doppler_train = 1;
  options.doppler_guard = 0;
  options.range_train = 2;
  options.range_guard = 1;
  options.num_pulses = kRows;
  options.num_samples = kColumns;
  options.false_alarm_probability = std::nextafter(1.0, 0.0);

  // Admit a mask and plane above the former weight limit without allocating them.
  dsp::CfarOptions large = options;
  large.doppler_train = 8192;
  large.range_train = 8192;
  large.num_pulses = 16384;
  large.num_samples = 16384;
  const std::array<std::int64_t, 3> large_shape{1, large.num_pulses, large.num_samples};
  ok(dsp::cfar_detail::stage_configuration(DType::f64, large_shape, large), "large configuration");

  std::int64_t mask_rows = 0, mask_columns = 0;
  const std::vector<double> mask = host_mask(options, mask_rows, mask_columns);
  check(mask_rows * mask_columns > kRows * kColumns, "the mask is larger than the map");

  // Input amplitudes 1..5; power is their square. One cell is +Inf.
  std::vector<double> input(static_cast<std::size_t>(kRows * kColumns));
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<double>(i % 5 + 1);
  input[static_cast<std::size_t>(kInfRow * kColumns + kInfColumn)] =
      std::numeric_limits<double>::infinity();
  std::vector<double> power(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) power[i] = input[i] * input[i];

  // Unswapped SAME convolution: each nonzero mask entry adds the power under
  // it, or nothing outside the map.
  std::vector<double> expected(input.size(), 0.0);
  for (std::int64_t r = 0; r < kRows; ++r)
    for (std::int64_t c = 0; c < kColumns; ++c) {
      double sum = 0.0;
      for (std::int64_t u = 0; u < mask_rows; ++u)
        for (std::int64_t v = 0; v < mask_columns; ++v) {
          if (mask[static_cast<std::size_t>(u * mask_columns + v)] == 0.0) continue;
          const std::int64_t row = r + u - mask_rows / 2, column = c + v - mask_columns / 2;
          if (row < 0 || row >= kRows || column < 0 || column >= kColumns) continue;
          sum += power[static_cast<std::size_t>(row * kColumns + column)];
        }
      expected[static_cast<std::size_t>(r * kColumns + c)] = sum;
    }

  Stream stream;
  MemoryPool pool;
  if (!ok(Stream::create(0, stream), "stream") ||
      !ok(MemoryPool::create({Device::cuda, 0, 1 << 20}, pool), "pool"))
    return 1;

  namespace cfar = dsp::cfar_detail;
  const std::array<std::int64_t, 1> table_shape{cfar::stage_coefficient_count(options)};
  const std::array<std::int64_t, 3> map_shape{1, kRows, kColumns};
  Tensor map, alpha, power_map, noise_map, metric_map;
  if ((table_shape[0] &&
       !ok(Tensor::allocate(pool, DType::f64, table_shape, stream, alpha), "alpha")) ||
      !ok(Tensor::allocate(pool, DType::f64, map_shape, stream, map), "map") ||
      !ok(Tensor::allocate(pool, DType::f64, map_shape, stream, power_map), "power") ||
      !ok(Tensor::allocate(pool, DType::f64, map_shape, stream, noise_map), "noise") ||
      !ok(Tensor::allocate(pool, DType::f64, map_shape, stream, metric_map), "metric"))
    return 1;

  const std::size_t bytes = input.size() * sizeof(double);
  if (!cuda_ok(
          cudaMemcpyAsync(map.data(), input.data(), bytes, cudaMemcpyHostToDevice, stream.handle()),
          "upload map") ||
      !ok(stream.synchronize(), "upload synchronize"))
    return 1;

  const auto source = cfar::array(map);
  const cfar::Outputs outputs{cfar::array(power_map),
                              cfar::array(noise_map),
                              cfar::array(metric_map)};
  dsp::CfarOptions invalid_options = options;
  invalid_options.doppler_train = std::numeric_limits<std::uint32_t>::max();
  check(!is_ok(cfar::prepare_stage(invalid_options, alpha, stream)),
        "prepare rejects geometry outside the index domain");
  invalid_options = options;
  invalid_options.false_alarm_probability = 1;
  check(!is_ok(cfar::prepare_stage(invalid_options, alpha, stream)),
        "prepare rejects invalid false-alarm probability");
  if (!ok(cfar::stage_configuration(DType::f64, map_shape, options), "configuration") ||
      !ok(cfar::prepare_stage(options, alpha, stream), "prepare") ||
      !ok(cfar::stage_preflight(DType::f64, source, outputs, options, alpha, stream),
          "preflight") ||
      !ok(cfar::stream_admission(stream, true), "stream admission") ||
      !ok(cfar::run(DType::f64, source, outputs, alpha, options, stream), "run") ||
      !ok(stream.synchronize(), "run synchronize"))
    return 1;

  std::vector<double> noise(input.size());
  if (!cuda_ok(cudaMemcpy(noise.data(), noise_map.data(), bytes, cudaMemcpyDeviceToHost),
               "download noise"))
    return 1;

  std::size_t infinite = 0;
  for (std::size_t i = 0; i < noise.size(); ++i) {
    const std::string cell = "cell " + std::to_string(i);
    check(!std::isnan(noise[i]), cell + " noise is not NaN");
    check(noise[i] == expected[i],
          cell + " noise " + std::to_string(noise[i]) + " equals the unswapped sum " +
              std::to_string(expected[i]));
    infinite += std::isinf(expected[i]);
  }
  check(infinite > 0 && infinite < noise.size(),
        "the Inf cell reaches some training windows and not others");

  // The neighbor in the guard protects this cell's finite training sum from Inf.
  // Subtracting one from pow(Pfa, -1/N) rounds to zero at this Pfa.
  const auto* metrics = static_cast<const double*>(metric_map.data());
  double metric = 0;
  if (!cuda_ok(cudaMemcpy(&metric, metrics + kColumns, sizeof(metric), cudaMemcpyDeviceToHost),
               "download metric at row 1, column 0"))
    return 1;
  check(std::isfinite(metric) && metric > 1, "near-one Pfa gives a finite detection");

  if (!coefficient_table(stream, pool) || failures) return 1;
  std::printf("CFAR swapped-window checks passed\n");
  return 0;
}
