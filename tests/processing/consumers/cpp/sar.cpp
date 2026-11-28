// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>

#include "curf/curf.hpp"

namespace {
  void check(cudaError_t status) {
    if (status != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(status));
    }
  }

  // Application-owned payloads: cuRF descriptors borrow storage and own only metadata.
  template <typename T, std::size_t Size>
  class Buffer {
   public:
    Buffer() {
      check(cudaMallocManaged(reinterpret_cast<void**>(&data_), sizeof(T) * Size));
      for (std::size_t i = 0; i < Size; ++i) {
        std::construct_at(data_ + i);
      }
    }

    ~Buffer() {
      if (cudaDeviceSynchronize() == cudaSuccess) {
        std::destroy_n(data_, Size);
        cudaFree(data_);
      }
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    T* data() const { return data_; }

    T& operator[](std::size_t i) { return data_[i]; }

   private:
    T* data_ = nullptr;
  };

  class Stream {
   public:
    Stream() { check(cudaStreamCreate(&value)); }

    ~Stream() {
      if (cudaStreamSynchronize(value) == cudaSuccess) {
        cudaStreamDestroy(value);
      }
    }

    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t value{};
  };
}  // namespace

int main() {
  try {
    curf::check_contract();
    constexpr int pulses = 3, frequencies = 8, bins = 17, pixels = 9;
    Stream stream;
    Buffer<std::complex<float>, pulses * frequencies> history;
    Buffer<std::complex<float>, pulses * bins> profiles;
    Buffer<std::complex<float>, pixels> image;
    Buffer<double, pulses * 3> positions, references;
    for (int p = 0; p < pulses; ++p) {
      // A 15 km standoff keeps the small grid within the Taylor profile's far-field domain.
      positions[p * 3] = -20 + 20 * p;
      positions[p * 3 + 1] = -12000;
      positions[p * 3 + 2] = 9000;
      for (int j = 0; j < frequencies; ++j) {
        history[p * frequencies + j] = {0.75f, -0.25f};
      }
    }
    const DLDevice device{kDLCUDAManaged, 0};
    const auto input =
        curf::make_tensor_descriptor(history.data(),
                                     std::array<std::int64_t, 2>{pulses, frequencies},
                                     device);
    const auto compressed = curf::make_tensor_descriptor(profiles.data(),
                                                         std::array<std::int64_t, 2>{pulses, bins},
                                                         device);
    const auto pos = curf::make_tensor_descriptor(positions.data(),
                                                  std::array<std::int64_t, 2>{pulses, 3},
                                                  device);
    const auto ref = curf::make_tensor_descriptor(references.data(),
                                                  std::array<std::int64_t, 2>{pulses, 3},
                                                  device);
    const auto out =
        curf::make_tensor_descriptor(image.data(), std::array<std::int64_t, 2>{3, 3}, device);
    const curf::coordinates::CoordinateFrame frame(
        curf::coordinates::CoordinateFrameType::scene_local,
        curf::coordinates::Ellipsoid::wgs84);
    const curf::coordinates::ImageGrid grid(frame, {-1, -1, 0}, {0, 1, 0}, {1, 0, 0}, 3, 3);
    const auto sampling =
        curf::coordinates::derive_sar_range_sampling(1e9, 20e6, frequencies, bins);
    curf::signal::sar_range_compress<float>(input.dl_tensor(),
                                            compressed.dl_tensor(),
                                            curf::signal::WindowSpec{},
                                            bins,
                                            curf::signal::FftNormalization::backward,
                                            stream.value);
    curf::signal::backproject<float, double>(compressed.dl_tensor(),
                                             pos.dl_tensor(),
                                             ref.dl_tensor(),
                                             grid,
                                             out.dl_tensor(),
                                             sampling.range_spacing_m,
                                             sampling.range_origin_m,
                                             sampling.phase_reference_frequency_hz,
                                             curf::signal::BackprojectionBackend::block_taylor_fast,
                                             stream.value);
    check(cudaStreamSynchronize(stream.value));
    if (std::abs(image[4] - std::complex<float>(0.75f * pulses * frequencies / bins,
                                                -0.25f * pulses * frequencies / bins)) > 2e-6f) {
      std::fprintf(stderr,
                   "Unexpected target pixel: %.9g %.9g\n",
                   static_cast<double>(image[4].real()),
                   static_cast<double>(image[4].imag()));
      return 1;
    }
    for (int i = 0; i < pixels; ++i) {
      std::printf("pixel %d %.9g %.9g\n",
                  i,
                  static_cast<double>(image[i].real()),
                  static_cast<double>(image[i].imag()));
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
