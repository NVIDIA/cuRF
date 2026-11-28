// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_CONSUMERS_SAR_AUTOFOCUS_SCENE_HPP_
#define CURF_TESTS_CONSUMERS_SAR_AUTOFOCUS_SCENE_HPP_

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <stdexcept>

#include "common/cuda.hpp"
#include "curf/coordinates/polar.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/tensor.hpp"

namespace curf_example {
  /** @brief Caller-owned physical point-target fixture; this is application data, not a library
   * model. */
  class AutofocusScene {
   public:
    using Complex = std::complex<float>;
    using Wide = std::complex<long double>;
    static constexpr int pulses = 128, frequencies = 64, bins = 257;
    static constexpr int rows = 64, auxiliary_columns = 128, product_columns = 512,
                         max_iterations = 8;
    static constexpr double range_m = 1e6, pulse_step_m = 2, frequency_step_hz = 1e5;
    static constexpr double carrier_hz = 299792458.0 / 0.03;
    static constexpr long double pi = std::numbers::pi_v<long double>;

    Stream stream;

   private:
    Buffer<Complex> history_{pulses * frequencies, stream.value};
    Buffer<Complex> clean_history_{pulses * frequencies, stream.value};
    Buffer<Complex> profiles_{pulses * bins, stream.value};
    Buffer<Complex> clean_profiles_{pulses * bins, stream.value};
    Buffer<Complex> corrected_profiles_{pulses * bins, stream.value};
    Buffer<Complex> auxiliary_{rows * auxiliary_columns, stream.value};
    Buffer<Complex> truth_{rows * product_columns, stream.value};
    Buffer<Complex> dirty_{rows * product_columns, stream.value};
    Buffer<Complex> product_{rows * product_columns, stream.value};
    Buffer<double> positions_{pulses * 3, stream.value};
    Buffer<double> references_{pulses * 3, stream.value};
    Buffer<double> points_{rows * auxiliary_columns * 3, stream.value};
    Buffer<float> phase_{auxiliary_columns, stream.value};
    Buffer<float> pulse_phase_{pulses, stream.value};
    Buffer<double> sharpness_{max_iterations + 1, stream.value};
    Buffer<std::int32_t> termination_{1, stream.value};
    Buffer<std::int32_t> accepted_{1, stream.value};
    std::array<long double, pulses> injected_{};

    /// @brief Copy logical matrix metadata while borrowing the application's managed storage.
    template <typename T>
    static curf::TensorDescriptor matrix(T* data, int height, int width) {
      return curf::make_tensor_descriptor(data,
                                          std::array<std::int64_t, 2>{height, width},
                                          DLDevice{kDLCUDAManaged, 0});
    }

    /// @brief Describe one caller-owned vector without introducing a library payload owner.
    template <typename T>
    static curf::TensorDescriptor vector(T* data, int count) {
      return curf::make_tensor_descriptor(data,
                                          std::array<std::int64_t, 1>{count},
                                          DLDevice{kDLCUDAManaged, 0});
    }

    /// @brief Describe one independently stored numerical diagnostic.
    template <typename T>
    static curf::TensorDescriptor scalar(T* data) {
      return curf::make_tensor_descriptor(data,
                                          std::array<std::int64_t, 0>{},
                                          DLDevice{kDLCUDAManaged, 0});
    }

   public:
    const curf::coordinates::SarRangeProfileSampling sampling =
        curf::coordinates::derive_sar_range_sampling(
            carrier_hz - (frequencies / 2) * frequency_step_hz,
            frequency_step_hz,
            frequencies,
            bins);
    const curf::coordinates::CoordinateFrame frame{
        curf::coordinates::CoordinateFrameType::scene_local,
        curf::coordinates::Ellipsoid::wgs84};
    // Explicit DFT-spaced bearing, not the inherited endpoint-derived automatic geometry.
    const double bearing_step = 299792458.0 / sampling.phase_reference_frequency_hz /
                                (2 * auxiliary_columns * pulse_step_m);
    const curf::coordinates::PolarAuxiliaryGrid auxiliary_grid{frame,
                                                               {0, -range_m, 0},
                                                               {0, 1, 0},
                                                               {1, 0, 0},
                                                               range_m,
                                                               sampling.range_spacing_m,
                                                               bearing_step,
                                                               rows,
                                                               auxiliary_columns};
    // Resolve subpixel translations from PGA's unobservable linear phase before scoring focus.
    const double product_step = range_m * bearing_step / 4;
    const curf::coordinates::ImageGrid product_grid{
        frame,
        {-product_columns / 2 * product_step, -rows / 2 * sampling.range_spacing_m, 0},
        {0, sampling.range_spacing_m, 0},
        {product_step, 0, 0},
        rows,
        product_columns};
    const double pulse_origin = -((pulses - 1) / 2) * pulse_step_m;

    const curf::TensorDescriptor raw = matrix(history_.data(), pulses, frequencies);
    const curf::TensorDescriptor clean_raw = matrix(clean_history_.data(), pulses, frequencies);
    const curf::TensorDescriptor profiles = matrix(profiles_.data(), pulses, bins);
    const curf::TensorDescriptor clean_profiles = matrix(clean_profiles_.data(), pulses, bins);
    const curf::TensorDescriptor corrected_profiles =
        matrix(corrected_profiles_.data(), pulses, bins);
    const curf::TensorDescriptor auxiliary = matrix(auxiliary_.data(), rows, auxiliary_columns);
    const curf::TensorDescriptor truth = matrix(truth_.data(), rows, product_columns);
    const curf::TensorDescriptor dirty = matrix(dirty_.data(), rows, product_columns);
    const curf::TensorDescriptor product = matrix(product_.data(), rows, product_columns);
    const curf::TensorDescriptor positions = matrix(positions_.data(), pulses, 3);
    const curf::TensorDescriptor references = matrix(references_.data(), pulses, 3);
    const curf::TensorDescriptor points =
        curf::make_tensor_descriptor(points_.data(),
                                     std::array<std::int64_t, 3>{rows, auxiliary_columns, 3},
                                     DLDevice{kDLCUDAManaged, 0});
    const curf::TensorDescriptor phase = vector(phase_.data(), auxiliary_columns);
    const curf::TensorDescriptor pulse_phase = vector(pulse_phase_.data(), pulses);
    const curf::TensorDescriptor sharpness = vector(sharpness_.data(), max_iterations + 1);
    const curf::TensorDescriptor termination = scalar(termination_.data());
    const curf::TensorDescriptor accepted = scalar(accepted_.data());

    /// @brief Synthesize clean/corrupted histories independently of the library phase-application
    /// call.
    AutofocusScene() {
      constexpr std::array<int, 5> range_rows{16, 24, 32, 40, 48};
      constexpr std::array<int, 5> azimuth_columns{50, 58, 64, 72, 80};
      std::array<std::array<double, 3>, 5> targets{};
      for (int target = 0; target < 5; ++target)
        targets[target] = auxiliary_grid.position(range_rows[target], azimuth_columns[target]);
      for (int pulse = 0; pulse < pulses; ++pulse) {
        const long double x = static_cast<long double>(pulse) / pulses;
        injected_[pulse] = 2 * std::cos(2 * pi * x + pi / 4) + 0.25L * (x - 0.5L) * (x - 0.5L);
        // This even-length centre matches k(q)=(floor((A-1)/2)-q) mod A. It is caller policy.
        const double along_track = pulse_origin + pulse * pulse_step_m;
        positions_[pulse * 3] = along_track;
        positions_[pulse * 3 + 1] = -range_m;
        positions_[pulse * 3 + 2] = 0;
        for (int axis = 0; axis < 3; ++axis) references_[pulse * 3 + axis] = 0;
        const long double reference_range =
            std::sqrt(static_cast<long double>(along_track) * along_track +
                      static_cast<long double>(range_m) * range_m);
        for (int sample = 0; sample < frequencies; ++sample) {
          const long double hz = carrier_hz - (frequencies / 2) * frequency_step_hz +
                                 static_cast<long double>(sample) * frequency_step_hz;
          Wide value{};
          for (int target = 0; target < 5; ++target) {
            long double squared_range = 0;
            for (int axis = 0; axis < 3; ++axis) {
              const long double delta =
                  static_cast<long double>(targets[target][axis]) - positions_[pulse * 3 + axis];
              squared_range += delta * delta;
            }
            const long double phase_radians =
                0.1L * target -
                4 * pi * hz / 299792458.0L * (std::sqrt(squared_range) - reference_range);
            value += (1 + 0.17L * target) * phasor(phase_radians);
          }
          const auto index = pulse * frequencies + sample;
          clean_history_[index] = narrow(value);
          history_[index] = narrow(value * phasor(injected_[pulse]));
        }
      }
    }

    /// @brief Report independent phase truth after affine removal and resolved-grid focus recovery.
    void report() {
      check(cudaStreamSynchronize(stream.value));
      long double sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (int pulse = 0; pulse < pulses; ++pulse) {
        const long double error = static_cast<long double>(phase_[pulse]) - injected_[pulse];
        sx += pulse;
        sy += error;
        sxx += pulse * pulse;
        sxy += pulse * error;
      }
      const long double slope = (sxy - sx * sy / pulses) / (sxx - sx * sx / pulses);
      const long double intercept = (sy - slope * sx) / pulses;
      long double residual = 0;
      for (int pulse = 0; pulse < pulses; ++pulse) {
        const long double error = phase_[pulse] - injected_[pulse] - intercept - slope * pulse;
        residual += error * error;
      }
      residual = std::sqrt(residual / pulses);
      const auto clean = metric(truth_.data()), dirty_metric = metric(dirty_.data()),
                 corrected = metric(product_.data());
      std::printf("autofocus phase RMS %.8Lg rad, %d accepted, focus recovery %.8Lg\n",
                  residual,
                  accepted_[0],
                  corrected / clean);
      if (accepted_[0] < 1 || residual > 0.05L || corrected < 1.1L * dirty_metric ||
          corrected < 0.95L * clean)
        throw std::runtime_error("Autofocus fixture exceeded its phase/focus qualification budget");
    }

   private:
    /// @brief Evaluate the independent analytic signal model in extended precision.
    static Wide phasor(long double radians) { return {std::cos(radians), std::sin(radians)}; }

    /// @brief Round simulated complex samples once into the chosen application sample precision.
    static Complex narrow(Wide value) {
      return {static_cast<float>(value.real()), static_cast<float>(value.imag())};
    }

    /// @brief Compute a host reporting metric; it neither forms nor corrects images.
    static long double metric(const Complex* image) {
      long double sum = 0;
      for (int pixel = 0; pixel < rows * product_columns; ++pixel) {
        const long double real = image[pixel].real(), imaginary = image[pixel].imag();
        const auto power = real * real + imaginary * imaginary;
        sum += power * power;
      }
      return sum;
    }
  };
}  // namespace curf_example
#endif  // CURF_TESTS_CONSUMERS_SAR_AUTOFOCUS_SCENE_HPP_
