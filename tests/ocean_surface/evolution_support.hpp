// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the tile-field tests: the closed-form fields of a sparse spectrum (each nonzero
// h0 bin is one Airy wave), device buffers and streams, and the test's own
// analysis transform (cuFFT R2C forward), used only to measure what the evaluator produced.

#pragma once

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <string>
#include <utility>
#include <vector>

#include "evolution/tile_fields.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace ocean_surface_test {

  using curf::ocean_surface::TileField;

  inline constexpr int kFieldCount = curf::ocean_surface::kTileFieldCount;
  inline constexpr std::uint32_t kAllFields = (1u << kFieldCount) - 1u;

  inline std::uint32_t field_bit(TileField field) { return 1u << static_cast<int>(field); }

  inline TileField field_at(int index) { return static_cast<TileField>(index); }

  inline std::string field_name(TileField field) {
    switch (field) {
      case TileField::elevation:
        return "elevation";
      case TileField::slope_x:
        return "slope_x";
      case TileField::slope_y:
        return "slope_y";
      case TileField::displacement_x:
        return "displacement_x";
      case TileField::displacement_y:
        return "displacement_y";
      case TileField::displacement_xx:
        return "displacement_xx";
      case TileField::displacement_yy:
        return "displacement_yy";
      case TileField::displacement_xy:
        return "displacement_xy";
      case TileField::velocity_u:
        return "velocity_u";
      case TileField::velocity_v:
        return "velocity_v";
      case TileField::velocity_w:
        return "velocity_w";
      case TileField::elevation_xx:
        return "elevation_xx";
      case TileField::elevation_yy:
        return "elevation_yy";
      case TileField::elevation_xy:
        return "elevation_xy";
    }
    return "field " + std::to_string(static_cast<int>(field));
  }

  // The evaluator's fixed transform pairs, two real fields per complex FP32 transform:
  // (eta, Dx), (Dy, none), (slope_x, slope_y), (Dxx, Dyy), (Dxy, w), (u, v),
  // (eta_xx, eta_yy), (eta_xy, none), as the
  // implementation reports them. A field's FP32 error scales with its pair's magnitude, so
  // the GPU tolerance uses the pair's RMS. -1 means the field has no partner.
  inline int transform_partner(int field_index) {
    switch (field_at(field_index)) {
      case TileField::elevation:
        return static_cast<int>(TileField::displacement_x);
      case TileField::displacement_x:
        return static_cast<int>(TileField::elevation);
      case TileField::displacement_y:
        return -1;
      case TileField::slope_x:
        return static_cast<int>(TileField::slope_y);
      case TileField::slope_y:
        return static_cast<int>(TileField::slope_x);
      case TileField::displacement_xx:
        return static_cast<int>(TileField::displacement_yy);
      case TileField::displacement_yy:
        return static_cast<int>(TileField::displacement_xx);
      case TileField::displacement_xy:
        return static_cast<int>(TileField::velocity_w);
      case TileField::velocity_w:
        return static_cast<int>(TileField::displacement_xy);
      case TileField::velocity_u:
        return static_cast<int>(TileField::velocity_v);
      case TileField::velocity_v:
        return static_cast<int>(TileField::velocity_u);
      case TileField::elevation_xx:
        return static_cast<int>(TileField::elevation_yy);
      case TileField::elevation_yy:
        return static_cast<int>(TileField::elevation_xx);
      case TileField::elevation_xy:
        return -1;
    }
    return -1;
  }

  // ---- The closed form of a sparse spectrum ----

  // One nonzero h0 bin of a hand-built spectrum.
  struct Mode {
    int i;
    int j;
    std::complex<double> h0;
  };

  inline Spectrum spectrum_from_modes(const std::vector<Mode>& modes, int n) {
    Spectrum h0(static_cast<std::size_t>(n) * n);
    for (const Mode& mode : modes) {
      h0[bin_offset(mode.i, mode.j, n)] = mode.h0;
    }
    return h0;
  }

  // The fields of a spectrum whose nonzero bins are `modes`, by superposition. With
  // z = h0 e^(i (k.x - Omega(k) t)), each bin is one Airy wave:
  //   eta = 2 Re z;  d eta/dx_a = -2 k_a Im z;  D_a = -2 (k_a/k) Im z;
  //   dD_a/dx_b = -2 (k_a k_b / k) Re z;  u_a = 2 omega (k_a/k) Re z (+ U_a once);
  //   w = 2 omega Im z;  d2 eta/dx_a dx_b = -2 k_a k_b Re z;
  //   omega = sqrt(g |k|), Omega(k) = omega + k.U.
  // k.x = 2 pi ((i ix + j jy) mod N) / N is formed from integers, Omega t in FP64 mod 2 pi.
  class ModalOracle {
   public:
    ModalOracle(std::vector<Mode> modes, double size_m, int n, const double current_mps[2])
        : modes_(std::move(modes)), size_m_(size_m), n_(n) {
      current_mps_[0] = current_mps[0];
      current_mps_[1] = current_mps[1];
    }

    // Every field at every grid point at t_s: [field][jy * N + ix].
    std::vector<std::vector<double>> evaluate(double t_s) const {
      const std::size_t point_count = static_cast<std::size_t>(n_) * n_;
      std::vector<std::vector<double>> fields(kFieldCount, std::vector<double>(point_count, 0.0));
      std::vector<std::complex<double>> grid_phases(n_);
      for (int m = 0; m < n_; ++m) {
        grid_phases[m] = std::polar(1.0, kTwoPi * m / n_);
      }
      const double bin_rad_m = bin_spacing_rad_m(size_m_);
      for (const Mode& mode : modes_) {
        const double kx = mode.i * bin_rad_m;
        const double ky = mode.j * bin_rad_m;
        const double k = std::hypot(kx, ky);
        const double omega = intrinsic_frequency_rad_s(kx, ky);
        const std::complex<double> at_origin =
            mode.h0 * rotation(doppler_frequency_rad_s(kx, ky, current_mps_), t_s);
        for (int jy = 0; jy < n_; ++jy) {
          for (int ix = 0; ix < n_; ++ix) {
            const int m = (((mode.i * ix + mode.j * jy) % n_) + n_) % n_;
            const std::complex<double> z = at_origin * grid_phases[m];
            const double real = z.real();
            const double imaginary = z.imag();
            const std::size_t point = static_cast<std::size_t>(jy) * n_ + ix;
            add(fields, TileField::elevation, point, 2.0 * real);
            add(fields, TileField::slope_x, point, -2.0 * kx * imaginary);
            add(fields, TileField::slope_y, point, -2.0 * ky * imaginary);
            add(fields, TileField::displacement_x, point, -2.0 * (kx / k) * imaginary);
            add(fields, TileField::displacement_y, point, -2.0 * (ky / k) * imaginary);
            add(fields, TileField::displacement_xx, point, -2.0 * (kx * kx / k) * real);
            add(fields, TileField::displacement_yy, point, -2.0 * (ky * ky / k) * real);
            add(fields, TileField::displacement_xy, point, -2.0 * (kx * ky / k) * real);
            add(fields, TileField::velocity_u, point, 2.0 * omega * (kx / k) * real);
            add(fields, TileField::velocity_v, point, 2.0 * omega * (ky / k) * real);
            add(fields, TileField::velocity_w, point, 2.0 * omega * imaginary);
            add(fields, TileField::elevation_xx, point, -2.0 * kx * kx * real);
            add(fields, TileField::elevation_yy, point, -2.0 * ky * ky * real);
            add(fields, TileField::elevation_xy, point, -2.0 * kx * ky * real);
          }
        }
      }
      for (std::size_t point = 0; point < point_count; ++point) {
        add(fields, TileField::velocity_u, point, current_mps_[0]);
        add(fields, TileField::velocity_v, point, current_mps_[1]);
      }
      return fields;
    }

    // The largest |Omega t| over the modes (rad), which sets the FP64 phase rounding.
    double largest_phase_rad(double t_s) const {
      double largest = 0.0;
      const double bin_rad_m = bin_spacing_rad_m(size_m_);
      for (const Mode& mode : modes_) {
        largest = std::max(
            largest,
            std::abs(doppler_frequency_rad_s(mode.i * bin_rad_m, mode.j * bin_rad_m, current_mps_) *
                     t_s));
      }
      return largest;
    }

    // Sum over the modes of 2 |h0| max(1, |k|, k^2, omega): a magnitude scale that bounds every
    // field's orbital part (m, rad/m and 1/s units mixed on purpose; k and omega are O(1) here).
    double amplitude_scale() const {
      double scale = 0.0;
      const double bin_rad_m = bin_spacing_rad_m(size_m_);
      for (const Mode& mode : modes_) {
        const double k = bin_rad_m * std::hypot(mode.i, mode.j);
        const double omega = std::sqrt(curf::kStandardGravity * k);
        scale += 2.0 * std::abs(mode.h0) * std::max({1.0, k, k * k, omega});
      }
      return scale;
    }

   private:
    static void add(std::vector<std::vector<double>>& fields,
                    TileField field,
                    std::size_t point,
                    double value) {
      fields[static_cast<int>(field)][point] += value;
    }

    std::vector<Mode> modes_;
    double size_m_;
    int n_;
    double current_mps_[2];
  };

  // ---- Device resources ----

  inline bool cuda_ok(CheckLog& log, const std::string& what, cudaError_t error) {
    if (error == cudaSuccess) {
      return true;
    }
    log.is_true(what, false, cudaGetErrorString(error));
    return false;
  }

  class CudaStream {
   public:
    CudaStream() = default;
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    ~CudaStream() {
      if (stream_ != nullptr) {
        cudaStreamDestroy(stream_);
      }
    }

    bool create(CheckLog& log) {
      return cuda_ok(log,
                     "create stream",
                     cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }

    cudaStream_t get() const { return stream_; }

   private:
    cudaStream_t stream_ = nullptr;
  };

  template <typename Value>
  class DeviceArray {
   public:
    DeviceArray() = default;
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() {
      if (data_ != nullptr) {
        cudaFree(data_);
      }
    }

    bool allocate(CheckLog& log, std::size_t count) {
      count_ = count;
      return cuda_ok(log,
                     "allocate device memory",
                     cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(Value)));
    }

    Value* data() const { return data_; }
    std::size_t count() const { return count_; }

   private:
    Value* data_ = nullptr;
    std::size_t count_ = 0;
  };

  // One N*N float buffer per tile field.
  class DeviceFields {
   public:
    bool allocate(CheckLog& log, int n) {
      n_ = n;
      for (int index = 0; index < kFieldCount; ++index) {
        if (!buffers_[index].allocate(log, static_cast<std::size_t>(n) * n)) {
          return false;
        }
      }
      return true;
    }

    // The pointer table for evaluate(): the masked fields set, every other entry null.
    std::array<float*, kFieldCount> table(std::uint32_t mask) const {
      std::array<float*, kFieldCount> pointers{};
      for (int index = 0; index < kFieldCount; ++index) {
        pointers[index] = (mask >> index) & 1u ? buffers_[index].data() : nullptr;
      }
      return pointers;
    }

    float* field(int index) const { return buffers_[index].data(); }
    int size() const { return n_; }

   private:
    std::array<DeviceArray<float>, kFieldCount> buffers_;
    int n_ = 0;
  };

  using HostFields = std::vector<std::vector<float>>;

  // Evaluates the masked fields at t_s, then copies each to host[field] (N*N floats). Fields
  // outside the mask are left empty.
  inline bool evaluate_fields(CheckLog& log,
                              curf::ocean_surface::TileEvaluator& evaluator,
                              const DeviceFields& device_fields,
                              double t_s,
                              std::uint32_t mask,
                              cudaStream_t stream,
                              HostFields& host) {
    const std::array<float*, kFieldCount> pointers = device_fields.table(mask);
    if (!quiet_status_ok(log,
                         "TileEvaluator::evaluate at t " + format(t_s, 12) + " s",
                         evaluator.evaluate(t_s, mask, pointers.data(), stream))) {
      return false;
    }
    const std::size_t point_count =
        static_cast<std::size_t>(device_fields.size()) * device_fields.size();
    host.assign(kFieldCount, {});
    for (int index = 0; index < kFieldCount; ++index) {
      if (((mask >> index) & 1u) == 0) {
        continue;
      }
      host[index].resize(point_count);
      if (!cuda_ok(log,
                   "copy " + field_name(field_at(index)) + " to host",
                   cudaMemcpyAsync(host[index].data(),
                                   device_fields.field(index),
                                   point_count * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream))) {
        return false;
      }
    }
    return cuda_ok(log, "synchronize after evaluate", cudaStreamSynchronize(stream));
  }

  // ---- The test's analysis transform ----

  // cuFFT R2C forward of a real N x N field stored [jy][ix], divided by N^2. With the field
  // eta(x) = sum_k h~(k) e^(+i k.x), bin (i, j) of the result is h~(k).
  class ForwardSpectrum {
   public:
    ForwardSpectrum() = default;
    ForwardSpectrum(const ForwardSpectrum&) = delete;
    ForwardSpectrum& operator=(const ForwardSpectrum&) = delete;
    ~ForwardSpectrum() {
      if (plan_created_) {
        cufftDestroy(plan_);
      }
    }

    bool create(CheckLog& log, int n, cudaStream_t stream) {
      n_ = n;
      stream_ = stream;
      const std::size_t half_count = static_cast<std::size_t>(n) * (n / 2 + 1);
      if (!input_.allocate(log, static_cast<std::size_t>(n) * n) ||
          !output_.allocate(log, half_count)) {
        return false;
      }
      half_.resize(half_count);
      plan_created_ = cufft_ok(log, "cufftPlan2d R2C", cufftPlan2d(&plan_, n, n, CUFFT_R2C));
      return plan_created_ && cufft_ok(log, "cufftSetStream", cufftSetStream(plan_, stream));
    }

    bool transform(CheckLog& log, const std::vector<float>& field) {
      const std::size_t point_count = static_cast<std::size_t>(n_) * n_;
      return cuda_ok(log,
                     "upload field for analysis",
                     cudaMemcpyAsync(input_.data(),
                                     field.data(),
                                     point_count * sizeof(float),
                                     cudaMemcpyHostToDevice,
                                     stream_)) &&
             cufft_ok(log, "cufftExecR2C", cufftExecR2C(plan_, input_.data(), output_.data())) &&
             cuda_ok(log,
                     "download analysis spectrum",
                     cudaMemcpyAsync(half_.data(),
                                     output_.data(),
                                     half_.size() * sizeof(cufftComplex),
                                     cudaMemcpyDeviceToHost,
                                     stream_)) &&
             cuda_ok(log, "synchronize analysis", cudaStreamSynchronize(stream_));
    }

    // h~ at bin (i, j), i and j in [-N/2, N/2]; the half spectrum holds i >= 0, and
    // h~(-k) = conj(h~(k)) for a real field gives the rest.
    std::complex<double> bin(int i, int j) const {
      if (i < 0) {
        return std::conj(bin(-i, -j));
      }
      const cufftComplex value =
          half_[static_cast<std::size_t>(fft_position(j, n_)) * (n_ / 2 + 1) + i];
      const double scale = 1.0 / (static_cast<double>(n_) * n_);
      return {value.x * scale, value.y * scale};
    }

   private:
    static bool cufft_ok(CheckLog& log, const std::string& what, cufftResult result) {
      if (result == CUFFT_SUCCESS) {
        return true;
      }
      log.is_true(what, false, "cufftResult " + std::to_string(static_cast<int>(result)));
      return false;
    }

    int n_ = 0;
    cudaStream_t stream_ = nullptr;
    cufftHandle plan_{};
    bool plan_created_ = false;
    DeviceArray<float> input_;
    DeviceArray<cufftComplex> output_;
    std::vector<cufftComplex> half_;
  };

}  // namespace ocean_surface_test
