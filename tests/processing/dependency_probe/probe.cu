// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// These orders are the test inputs; formatting must not reorder them.
// clang-format off
#ifdef CURF_CANONICAL_FIRST
#include <dlpack/dlpack.h>
#include <matx.h>
#else
#include <matx.h>
#include <dlpack/dlpack.h>  // NOLINT(build/include_order): test MatX before canonical DLPack.
#endif
// clang-format on

#include <thrust/version.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cub/version.cuh>
#include <cuda/version>
#include <exception>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>

static_assert(DLPACK_MAJOR_VERSION == 1 && DLPACK_MINOR_VERSION == 3);
static_assert(THRUST_VERSION == 300304);
static_assert(CUB_VERSION == 300304 && CCCL_VERSION == 3003004);
static_assert(std::is_standard_layout_v<DLTensor>);
static_assert(sizeof(DLDataType) == 4);

namespace {

  void check_cuda(cudaError_t code) {
    if (code != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(code));
    }
  }

  template <typename T>
  void check_fft() {
    constexpr matx::index_t size = 8;
    using Complex = cuda::std::complex<T>;
    auto input = matx::make_tensor<Complex>({size});
    auto output = matx::make_tensor<Complex>({size});
    for (matx::index_t i = 0; i < size; ++i) {
      input(i) = Complex(static_cast<T>(i * i - 3 * i) / T{7}, static_cast<T>(i - 2) / T{5});
    }
    (output = matx::fft(input)).run(cudaStreamPerThread);
    const auto completion = cudaStreamSynchronize(cudaStreamPerThread);
    if (completion != cudaSuccess) {
      // Avoid unwinding GPU owners after an unresolved completion failure.
      std::cerr << cudaGetErrorString(completion) << '\n';
      std::terminate();
    }

    long double total_magnitude = 0;
    for (matx::index_t i = 0; i < size; ++i) {
      total_magnitude += std::abs(std::complex<long double>(input(i).real(), input(i).imag()));
    }
    // Conservative roundoff bound for this small FFT probe, not a SAR error budget.
    const long double budget = 32 * size * std::numeric_limits<T>::epsilon() * total_magnitude;
    long double worst = 0;
    for (matx::index_t k = 0; k < size; ++k) {
      std::complex<long double> expected{};
      for (matx::index_t n = 0; n < size; ++n) {
        const long double phase = -2 * std::numbers::pi_v<long double> * k * n / size;
        const std::complex<long double> sample(input(n).real(), input(n).imag());
        expected += sample * std::complex<long double>(std::cos(phase), std::sin(phase));
      }
      const std::complex<long double> actual(output(k).real(), output(k).imag());
      const auto error = std::abs(actual - expected);
      if (!std::isfinite(error) || error > budget) {
        throw std::runtime_error("MatX FFT disagrees with independent long-double DFT");
      }
      if (error > worst) {
        worst = error;
      }
    }
    std::cout << "component bytes=" << sizeof(T) << " max complex error=" << worst
              << " probe budget=" << budget << '\n';
  }

}  // namespace

int main() {
  try {
    int devices = 0;
    check_cuda(cudaGetDeviceCount(&devices));
    if (devices < 1) {
      throw std::runtime_error("A CUDA-capable GPU is required");
    }
    check_fft<float>();
    check_fft<double>();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
