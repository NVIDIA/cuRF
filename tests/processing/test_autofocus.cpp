// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <ios>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "curf/signal/autofocus.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using curf_test::Buffer;
  using curf_test::c_success;
  using curf_test::check;
  using curf_test::L;
  using curf_test::matrix;
  using curf_test::pi;
  using curf_test::polar;
  using curf_test::require;
  using curf_test::Stream;
  using curf_test::vector_view;
  using curf_test::wide;
  using curf_test::Z;

  // Optional local before/after snapshots; ordinary tests create no files. The binary layout is
  // specific to this executable/toolchain, not a public product or interchange format.
  std::ofstream snapshot;

  template <typename T>
  void record_value(const T& value) {
    if (snapshot.is_open()) snapshot.write(reinterpret_cast<const char*>(&value), sizeof(value));
  }

  /// @brief Measure phase residual after independently removing the unobservable affine component.
  L affine_residual(const std::vector<L>& phase) {
    L sx = 0, sy = 0, sxx = 0, sxy = 0;
    const auto size = static_cast<int>(phase.size());
    for (int i = 0; i < size; ++i) {
      const L x = i;
      sx += x;
      sy += phase[i];
      sxx += x * x;
      sxy += x * phase[i];
    }
    const L slope = (sxy - sx * sy / size) / (sxx - sx * sx / size);
    const L intercept = (sy - slope * sx) / size;
    L sum = 0;
    for (int i = 0; i < size; ++i) sum += std::pow(phase[i] - intercept - slope * i, 2);
    return std::sqrt(sum / size);
  }

  /// @brief Build defocused point rows with an independent long-double DFT, including odd/even
  /// order.
  template <typename T>
  void phantom(int azimuth, int axis, cudaStream_t stream, L amplitude_scale = 1) {
    constexpr int ranges = 5, budget = 5;
    const int rows = axis == 1 ? ranges : azimuth, columns = axis == 1 ? azimuth : ranges;
    Buffer<std::complex<T>> input(2 * rows * columns + 3), output(3 * rows * columns + 3);
    Buffer<T> phase(2 * azimuth + 1), phase_only(azimuth);
    Buffer<double> sharpness(2 * (budget + 1) + 1);
    Buffer<std::int32_t> termination(1), iterations(1);
    const auto image = matrix(input, rows, columns, 2, 2 * rows, 1);
    const auto corrected = matrix(output, rows, columns, 3 * columns, 3, 1);
    const auto estimate = curf::make_tensor_descriptor(phase.data,
                                                       std::array<std::int64_t, 1>{azimuth},
                                                       std::array<std::int64_t, 1>{2},
                                                       DLDevice{kDLCUDAManaged, 0},
                                                       sizeof(T));
    const auto trace = curf::make_tensor_descriptor(sharpness.data,
                                                    std::array<std::int64_t, 1>{budget + 1},
                                                    std::array<std::int64_t, 1>{2},
                                                    DLDevice{kDLCUDAManaged, 0},
                                                    sizeof(double));
    const auto reason = curf::make_tensor_descriptor(termination.data,
                                                     std::array<std::int64_t, 0>{},
                                                     DLDevice{kDLCUDAManaged, 0});
    const auto count = curf::make_tensor_descriptor(iterations.data,
                                                    std::array<std::int64_t, 0>{},
                                                    DLDevice{kDLCUDAManaged, 0});
    std::vector<L> errors(azimuth);
    for (int q = 0; q < azimuth; ++q) {
      const L x = static_cast<L>(q) / azimuth;
      errors[q] = 0.6L * std::cos(2 * pi * x + pi / 4) + 0.25L * (x - 0.5L) * (x - 0.5L);
    }
    const auto input_index = [axis, rows](int range, int az) {
      const int row = axis == 1 ? range : az, column = axis == 1 ? az : range;
      return 1 + 2 * row + 2 * rows * column;
    };
    const auto output_index = [axis, columns](int range, int az) {
      const int row = axis == 1 ? range : az, column = axis == 1 ? az : range;
      return 1 + 3 * columns * row + 3 * column;
    };
    L initial_metric = 0;
    for (int range = 0; range < ranges; ++range) {
      const int peak = 3 + 7 * range;
      for (int az = 0; az < azimuth; ++az) {
        Z pixel{};
        for (int k = 0; k < azimuth; ++k) {
          const int q = ((azimuth - 1) / 2 - k + azimuth) % azimuth;
          pixel += polar(2 * pi * k * (az - peak) / azimuth + errors[q]);
        }
        pixel *= amplitude_scale * static_cast<L>(range + 1) * polar(0.13L * range) /
                 static_cast<L>(azimuth);
        const std::complex<T> rounded{static_cast<T>(pixel.real()), static_cast<T>(pixel.imag())};
        input[input_index(range, az)] = rounded;
        initial_metric += std::pow(std::abs(wide(rounded)), 4);
      }
    }
    const auto sizes = curf::signal::pga_autofocus_requirements<T>(image.dl_tensor(), axis, budget);
    require(sizes.corrected_image.shape == std::vector<std::int64_t>{rows, columns} &&
                sizes.phase_error.shape == std::vector<std::int64_t>{azimuth} &&
                sizes.sharpness.dtype.bits == 64 &&
                sizes.sharpness.storage_bytes == 8 * (budget + 1) &&
                sizes.termination.shape.empty(),
            "PGA requirements mismatch");
    auto run = [&](const DLTensor* destination,
                   const DLTensor* errors_out,
                   double max_span,
                   std::int64_t scatterers = 3) {
      curf::signal::pga_autofocus<T>(image.dl_tensor(),
                                     destination,
                                     errors_out,
                                     &trace.dl_tensor(),
                                     &reason.dl_tensor(),
                                     &count.dl_tensor(),
                                     axis,
                                     budget,
                                     0.5,
                                     scatterers,
                                     max_span,
                                     stream);
    };
    run(&corrected.dl_tensor(), &estimate.dl_tensor(), std::numeric_limits<double>::infinity());
    require(iterations[0] > 0 && iterations[0] <= budget && termination[0] <= 1,
            "Independent point phantom did not accept PGA corrections");
    require(
        initial_metric > 0 && std::abs(static_cast<L>(sharpness[1]) / initial_metric - 1) < 3e-13L,
        "Initial sharpness disagreed with independent sum");
    for (int slot = 1; slot <= budget; ++slot) {
      require(sharpness[1 + 2 * slot] >= sharpness[1 + 2 * (slot - 1)],
              "Sharpness trace decreased or was uninitialized");
      if (slot > iterations[0])
        require(sharpness[1 + 2 * slot] == sharpness[1 + 2 * iterations[0]], "Trace tail changed");
    }
    require(sharpness[1 + 2 * budget] > 1.1 * sharpness[1], "PGA did not improve point focus");
    std::vector<L> residual(azimuth);
    for (int q = 0; q < azimuth; ++q) residual[q] = static_cast<L>(phase[1 + 2 * q]) - errors[q];
    const auto rms = affine_residual(residual);
    std::cout << "PGA bytes=" << sizeof(T) << " A=" << azimuth << " axis=" << axis
              << " scale=" << amplitude_scale << " accepted=" << iterations[0]
              << " phase RMS=" << rms << '\n';
    require(rms < 0.002L, "PGA phase sign/order exceeded independent affine-ambiguity budget");
    record_value(azimuth);
    record_value(axis);
    record_value(sizeof(T));
    record_value(termination[0]);
    record_value(iterations[0]);
    for (int range = 0; range < ranges; ++range)
      for (int az = 0; az < azimuth; ++az) {
        const auto pixel = output[output_index(range, az)];
        record_value(pixel.real());
        record_value(pixel.imag());
      }
    for (int q = 0; q < azimuth; ++q) record_value(phase[1 + 2 * q]);
    for (int slot = 0; slot <= budget; ++slot) record_value(sharpness[1 + 2 * slot]);
    // A rejected later attempt must leave exactly the last accepted image, phase and metric.
    // Repeating only the accepted prefix exercises both candidate buffer roles without copying
    // the estimator into this test. The independent DFT/phase checks above remain the truth oracle.
    if (iterations[0] < budget) {
      require(termination[0] == CURF_PGA_CONVERGED,
              "Point phantom stopped for an unexpected reason");
      const auto accepted_steps = iterations[0];
      Buffer<std::complex<T>> prefix(rows * columns);
      Buffer<double> prefix_metrics(accepted_steps + 1);
      const auto prefix_image = matrix(prefix, rows, columns, columns, 1);
      const auto prefix_phase = vector_view(phase_only, azimuth);
      const auto prefix_trace = vector_view(prefix_metrics, accepted_steps + 1);
      curf::signal::pga_autofocus<T>(image.dl_tensor(),
                                     &prefix_image.dl_tensor(),
                                     &prefix_phase.dl_tensor(),
                                     &prefix_trace.dl_tensor(),
                                     nullptr,
                                     nullptr,
                                     axis,
                                     accepted_steps,
                                     0.5,
                                     3,
                                     std::numeric_limits<double>::infinity(),
                                     stream);
      for (int range = 0; range < ranges; ++range)
        for (int az = 0; az < azimuth; ++az) {
          const int row = axis == 1 ? range : az, column = axis == 1 ? az : range;
          require(prefix[row * columns + column] == output[output_index(range, az)],
                  "Rejected candidate changed the last accepted image");
        }
      for (int q = 0; q < azimuth; ++q)
        require(phase_only[q] == phase[1 + 2 * q], "Rejected candidate changed the accepted phase");
      for (int slot = 0; slot <= accepted_steps; ++slot)
        require(prefix_metrics[slot] == sharpness[1 + 2 * slot],
                "Rejected candidate changed the accepted sharpness prefix");
    }
    const auto compact_phase = vector_view(phase_only, azimuth);
    run(nullptr, &compact_phase.dl_tensor(), std::numeric_limits<double>::infinity());
    for (int q = 0; q < azimuth; ++q)
      require(phase_only[q] == phase[1 + 2 * q],
              "Selective phase computation changed the estimate");
    // A full phase-span refusal resets every diagnostic and returns the original image.
    run(&corrected.dl_tensor(), &estimate.dl_tensor(), 1e-8);
    require(termination[0] == CURF_PGA_REFUSED_MAX_CORRECTION && iterations[0] == 0,
            "Maximum-span refusal retained iterations");
    for (int q = 0; q < azimuth; ++q)
      require(phase[1 + 2 * q] == 0, "Maximum-span refusal did not zero phase");
    for (int range = 0; range < ranges; ++range)
      for (int az = 0; az < azimuth; ++az)
        require(output[output_index(range, az)] == input[input_index(range, az)],
                "Refusal changed image");
    for (int slot = 0; slot <= budget; ++slot)
      require(sharpness[1 + 2 * slot] == sharpness[1], "Refusal trace was not flat");
    run(&corrected.dl_tensor(),
        &estimate.dl_tensor(),
        std::numeric_limits<double>::infinity(),
        ranges + 1);
    require(termination[0] == CURF_PGA_REFUSED_SCATTERERS && iterations[0] == 0,
            "Insufficient-scatterer refusal missing");
    // Exact primary alias is supported after the complete input has been packed privately.
    run(&image.dl_tensor(), nullptr, std::numeric_limits<double>::infinity());
    require(iterations[0] > 0, "Corrected-only exact alias failed");
  }

  /// @brief Exercise host rejection, preservation, capture refusal and large finite metrics.
  void validation_cases(cudaStream_t stream) {
    Buffer<std::complex<float>> pixels(65);
    Buffer<float> phase(32);
    Buffer<double> trace(3);
    pixels[3] = {1e10F, 0};
    auto image = matrix(pixels, 2, 32, 32, 1);
    auto errors = vector_view(phase, 32);
    auto metrics = vector_view(trace, 3);
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto call = [&](const DLTensor* result,
                          const DLTensor* estimate,
                          int axis,
                          std::int64_t steps,
                          double fraction,
                          double span) {
      return curf_pga_autofocus(&image.dl_tensor(),
                                result,
                                estimate,
                                &metrics.dl_tensor(),
                                nullptr,
                                nullptr,
                                axis,
                                steps,
                                fraction,
                                3,
                                span,
                                stream,
                                &diagnostic);
    };
    curf::signal::pga_autofocus<float>(image.dl_tensor(), nullptr, &errors.dl_tensor(), 1, stream);
    for (int bin = 0; bin < 32; ++bin)
      require(phase[bin] == 0, "Short PGA overload did not preserve initial refusal");
    c_success(call(nullptr, &errors.dl_tensor(), 1, 2, 0.5, 1), diagnostic);
    require(trace[0] > std::numeric_limits<float>::max() && std::isfinite(trace[0]) &&
                trace[1] == trace[0] && trace[2] == trace[0],
            "Double sharpness lost a finite metric above float range");
    for (int i = 0; i < 32; ++i) phase[i] = 42;
    for (const auto& [axis, steps, fraction, span] :
         {std::tuple{2, 2, 0.5, 1.0},
          std::tuple{1, 0, 0.5, 1.0},
          std::tuple{1, 2, 0.0, 1.0},
          std::tuple{1, 2, 0.5, -1.0},
          std::tuple{1, 2, std::numeric_limits<double>::quiet_NaN(), 1.0}})
      require(call(nullptr, &errors.dl_tensor(), axis, steps, fraction, span) ==
                  CURF_ERROR_INVALID_ARGUMENT,
              "PGA accepted invalid controls");
    require(call(nullptr, nullptr, 1, 2, 0.5, 1) == CURF_ERROR_INVALID_ARGUMENT,
            "PGA accepted no primary output");
    const auto overlap = matrix(pixels, 2, 32, 32, 1, 1);
    require(call(&overlap.dl_tensor(), &errors.dl_tensor(), 1, 2, 0.5, 1) ==
                CURF_ERROR_INVALID_ARGUMENT,
            "PGA accepted partial primary alias");
    for (int i = 0; i < 32; ++i) require(phase[i] == 42, "PGA preflight failure wrote an output");
    curf_pga_requirements sizing{};
    std::array<std::int64_t, 4> shape{42, 42, 42, 42};
    require(curf_pga_autofocus_requirements(&image.dl_tensor(),
                                            &sizing,
                                            shape.data(),
                                            3,
                                            1,
                                            2,
                                            &diagnostic) == CURF_ERROR_INVALID_ARGUMENT &&
                shape[0] == 42,
            "PGA sizing failure published partial shape");
    auto* alias = reinterpret_cast<std::int64_t*>(&sizing);
    require(
        curf_pga_autofocus_requirements(&image.dl_tensor(), &sizing, alias, 4, 1, 2, &diagnostic) ==
            CURF_ERROR_INVALID_ARGUMENT,
        "PGA sizing accepted overlapping writable metadata");
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const auto status = call(nullptr, &errors.dl_tensor(), 1, 2, 0.5, 1);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphDestroy(graph));
    require(status == CURF_ERROR_NOT_SUPPORTED, "Host-driven PGA accepted capture");
  }

  /// @brief Preserve requested outputs on metric overflow/underflow; retain subnormals and zero.
  void metric_range(cudaStream_t stream) {
    constexpr int bins = 32;
    Buffer<std::complex<double>> pixels(bins);
    Buffer<double> phase(bins), trace(3);
    const auto image = matrix(pixels, 1, bins, bins, 1);
    const auto errors = vector_view(phase, bins);
    const auto metrics = vector_view(trace, 3);
    for (const double amplitude : {1e-100, 1e100, 1e-80, 0.0}) {
      for (int bin = 0; bin < bins; ++bin) {
        pixels[bin] = {amplitude, 0};
        phase[bin] = 42;
      }
      for (int slot = 0; slot < 3; ++slot) trace[slot] = 42;
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_pga_autofocus(&image.dl_tensor(),
                                             nullptr,
                                             &errors.dl_tensor(),
                                             &metrics.dl_tensor(),
                                             nullptr,
                                             nullptr,
                                             1,
                                             2,
                                             0.5,
                                             1,
                                             1,
                                             stream,
                                             &error);
      if (amplitude == 1e-100 || amplitude == 1e100) {
        require(status == CURF_ERROR_NOT_SUPPORTED, "Unrepresentable PGA metric was published");
        for (int bin = 0; bin < bins; ++bin)
          require(phase[bin] == 42, "Metric range failure published phase output");
        for (int slot = 0; slot < 3; ++slot)
          require(trace[slot] == 42, "Metric range failure published a trace");
      } else {
        c_success(status, error);
        const L expected = bins * std::pow(static_cast<L>(amplitude), 4);
        const L rounding = std::numeric_limits<double>::denorm_min();
        require(std::abs(static_cast<L>(trace[0]) - expected) <= rounding,
                "Representable subnormal/zero sharpness lost its original units");
        require(trace[1] == trace[0] && trace[2] == trace[0], "Refused trace did not remain flat");
      }
      // Optional diagnostics do not limit a representable phase-only result's amplitude domain.
      curf::signal::pga_autofocus<double>(image.dl_tensor(),
                                          nullptr,
                                          &errors.dl_tensor(),
                                          1,
                                          stream);
    }
  }

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 2) throw std::invalid_argument("Usage: curf_autofocus_tests [local-snapshot-file]");
    if (argc == 2) {
      snapshot.exceptions(std::ios::failbit | std::ios::badbit);
      snapshot.open(argv[1], std::ios::binary);
    }
    Stream stream;
    phantom<float>(64, 1, stream.value, 1e-14L);
    phantom<float>(64, 1, stream.value, 1e19L);
    phantom<double>(64, 1, stream.value, 1e-50L);
    phantom<double>(64, 1, stream.value, 1e70L);
    validation_cases(stream.value);
    metric_range(stream.value);
    for (int azimuth : {63, 64, 127, 128})
      for (int axis : {0, 1}) {
        phantom<float>(azimuth, axis, stream.value);
        phantom<double>(azimuth, axis, stream.value);
      }
    if (snapshot.is_open()) snapshot.close();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
