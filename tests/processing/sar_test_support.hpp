// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_SAR_TEST_SUPPORT_HPP_
#define CURF_TESTS_SAR_TEST_SUPPORT_HPP_

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <stdexcept>

#include "curf/coordinates/image_grid.hpp"
#include "curf/error.hpp"
#include "curf/tensor.hpp"

namespace curf_test {
  using L = long double;
  using Z = std::complex<L>;
  inline constexpr L pi = std::numbers::pi_v<L>;
  inline constexpr L speed = 299792458;

  inline void require(bool value, const char* message) {
    if (!value) {
      throw std::runtime_error(message);
    }
  }

  inline void check(cudaError_t status) {
    if (status != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(status));
    }
  }

  struct Stream {
    cudaStream_t value{};

    Stream() { check(cudaStreamCreate(&value)); }

    ~Stream() {
      if (cudaStreamSynchronize(value) == cudaSuccess) {
        static_cast<void>(cudaStreamDestroy(value));
      }
    }
  };

  template <typename T>
  struct Buffer {
    T* data = nullptr;
    std::size_t size = 0;

    explicit Buffer(std::size_t n) : size(n) {
      if (n) {
        check(cudaMallocManaged(reinterpret_cast<void**>(&data), n * sizeof(T)));
        for (std::size_t i = 0; i < n; ++i) {
          std::construct_at(data + i);
        }
      }
    }

    ~Buffer() {
      if (data && cudaDeviceSynchronize() == cudaSuccess) {
        std::destroy_n(data, size);
        static_cast<void>(cudaFree(data));
      }
    }

    T& operator[](std::size_t i) { return data[i]; }
  };

  // Device-only storage, deliberately left uninitialized for initcheck fixtures.
  template <typename T>
  struct DeviceBuffer {
    T* data = nullptr;

    explicit DeviceBuffer(std::size_t size) {
      check(cudaMalloc(reinterpret_cast<void**>(&data), size * sizeof(T)));
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { static_cast<void>(cudaFree(data)); }
  };

  template <typename T>
  auto matrix(Buffer<T>& data,
              std::int64_t rows,
              std::int64_t columns,
              std::int64_t row_stride,
              std::int64_t column_stride,
              std::size_t offset = 0) {
    const std::array<std::int64_t, 2> shape{rows, columns}, strides{row_stride, column_stride};
    return curf::make_tensor_descriptor(data.data,
                                        shape,
                                        strides,
                                        DLDevice{kDLCUDAManaged, 0},
                                        offset * sizeof(T));
  }

  template <typename T>
  auto vector_view(Buffer<T>& data, std::int64_t n) {
    const std::array<std::int64_t, 1> shape{n};
    return curf::make_tensor_descriptor(data.data, shape, DLDevice{kDLCUDAManaged, 0});
  }

  inline Z polar(L phase) { return {std::cos(phase), std::sin(phase)}; }

  // Spectrum of a target exactly at stored bin floor(N/2) in an N-bin profile.
  inline std::complex<float> central_bin_spectrum(int sample, int length, float amplitude) {
    const L offset = length / 2 - (length - 1) / 2.0L;
    const L phase = -2 * pi * (sample - length / 2) * offset / length;
    return static_cast<std::complex<float>>(static_cast<L>(amplitude) * polar(phase));
  }

  template <typename T>
  Z wide(std::complex<T> x) {
    return {static_cast<L>(x.real()), static_cast<L>(x.imag())};
  }

  inline void c_success(curf_status status, const curf_error& error) {
    if (status != CURF_SUCCESS) {
      throw curf::Error(status, error);
    }
  }

  inline curf::coordinates::CoordinateFrame frame() {
    return {curf::coordinates::CoordinateFrameType::scene_local,
            curf::coordinates::Ellipsoid::wgs84};
  }

  inline L distance(const std::array<L, 3>& a, const std::array<L, 3>& b) {
    return std::hypot(std::hypot(a[0] - b[0], a[1] - b[1]), a[2] - b[2]);
  }
}  // namespace curf_test
#endif  // CURF_TESTS_SAR_TEST_SUPPORT_HPP_
