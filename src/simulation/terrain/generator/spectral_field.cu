// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Spectrally filtered Gaussian fields: white noise, in-place R2C, a real isotropic
 * filter, in-place C2R (Gaussian amplitudes as the DFT of real white noise).
 */
#include <algorithm>
#include <cmath>
#include <curf/core/constants.hpp>
#include <curf_internal/cufft_status.hpp>

#include "generator/spectral_field.hpp"

namespace curf::terrain {
  namespace {
    enum FilterKind : int { kPowerLaw = 0, kSmooth = 1 };

    // One standard normal per cell, keyed by the cell index (never by the launch).
    __global__ void white_noise_kernel(RngKey key,
                                       std::int32_t nx,
                                       std::int32_t ny,
                                       std::int64_t stride,
                                       float* field) {
      const std::size_t cells = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride()) {
        const std::size_t j = cell / static_cast<std::size_t>(nx);
        const std::size_t i = cell - j * static_cast<std::size_t>(nx);
        field[j * static_cast<std::size_t>(stride) + i] = raster::normal_draw(key, cell, 0);
      }
    }

    struct FilterArguments {
      int kind;
      std::int32_t nx;
      std::int32_t ny;
      double wavenumber_step_x;  // rad/m per frequency index
      double wavenumber_step_y;
      double a;  // power law: 1 / k_c^2; smooth: l^2 / 4
      double b;  // power law: beta / 4; smooth: l_detail^2 / 4
      double c;  // smooth: detail weight
    };

    // Multiplies the half spectrum [ny, nx/2 + 1] by the real filter gain of each mode.
    __global__ void filter_kernel(FilterArguments f, cufftComplex* spectrum) {
      const std::int64_t half = f.nx / 2 + 1;
      const std::size_t modes = static_cast<std::size_t>(half) * static_cast<std::size_t>(f.ny);
      const std::int64_t nx = f.nx;
      const std::int64_t ny = f.ny;
      for (std::size_t mode = raster::first_index(); mode < modes; mode += raster::index_stride()) {
        const std::int64_t row = static_cast<std::int64_t>(mode / static_cast<std::size_t>(half));
        const std::int64_t fx = static_cast<std::int64_t>(mode) - row * half;
        const std::int64_t fy = row <= ny / 2 ? row : row - ny;
        const double kx = static_cast<double>(fx) * f.wavenumber_step_x;
        const double ky = static_cast<double>(fy) * f.wavenumber_step_y;
        const double k2 = kx * kx + ky * ky;
        double gain = 0.0;
        if (fx != 0 || fy != 0) {
          if (f.kind == kPowerLaw) {
            // k <= k_N, in exact integers: (fx/nx)^2 + (fy/ny)^2 <= 1/4.
            const bool inside = 4 * (fx * fx * ny * ny + fy * fy * nx * nx) <= nx * nx * ny * ny;
            gain = inside ? ::pow(1.0 + k2 * f.a, -f.b) : 0.0;
          } else {
            gain = ::exp(-k2 * f.a) + f.c * ::exp(-k2 * f.b);
          }
        }
        const cufftComplex value = spectrum[mode];
        spectrum[mode] = make_float2(static_cast<float>(static_cast<double>(value.x) * gain),
                                     static_cast<float>(static_cast<double>(value.y) * gain));
      }
    }

    struct PaddedValue {
      const float* field;
      std::int32_t nx;
      std::int64_t stride;
      __device__ bool operator()(std::size_t cell, double& value) const {
        const std::size_t j = cell / static_cast<std::size_t>(nx);
        const std::size_t i = cell - j * static_cast<std::size_t>(nx);
        value = field[j * static_cast<std::size_t>(stride) + i];
        return true;
      }
    };

    __global__ void standardize_kernel(float* field,
                                       std::int32_t nx,
                                       std::int32_t ny,
                                       std::int64_t stride,
                                       double mean,
                                       double scale) {
      const std::size_t cells = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride()) {
        const std::size_t j = cell / static_cast<std::size_t>(nx);
        const std::size_t i = cell - j * static_cast<std::size_t>(nx);
        float& value = field[j * static_cast<std::size_t>(stride) + i];
        value = static_cast<float>((static_cast<double>(value) - mean) * scale);
      }
    }

    __global__ void copy_dense_kernel(const float* field,
                                      std::int32_t nx,
                                      std::int32_t ny,
                                      std::int64_t stride,
                                      float* out) {
      const std::size_t cells = static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride()) {
        const std::size_t j = cell / static_cast<std::size_t>(nx);
        const std::size_t i = cell - j * static_cast<std::size_t>(nx);
        out[cell] = field[j * static_cast<std::size_t>(stride) + i];
      }
    }

    using internal::cufft_status;
  }  // namespace

  SpectralField::SpectralField(const GenerationContext& context) noexcept
      : context_(context), field_(context), work_(context) {}

  SpectralField::~SpectralField() { release_plans(); }

  void SpectralField::release_plans() noexcept {
    if (has_forward_) cufftDestroy(forward_);
    if (has_inverse_) cufftDestroy(inverse_);
    has_forward_ = false;
    has_inverse_ = false;
  }

  Status SpectralField::create(const LayerGrid& grid) noexcept {
    release_plans();
    grid_ = grid;
    degenerate_ = grid.nx < 2 || grid.ny < 2;
    stride_ = 2 * (static_cast<std::int64_t>(grid.nx) / 2 + 1);
    const std::size_t floats =
        static_cast<std::size_t>(stride_) * static_cast<std::size_t>(grid.ny);
    Status status = field_.allocate(floats * sizeof(float));
    if (!is_ok(status) || degenerate_) return status;

    status = cufft_status(cufftCreate(&forward_), "terrain cufftCreate failed");
    has_forward_ = is_ok(status);
    if (is_ok(status)) {
      status = cufft_status(cufftCreate(&inverse_), "terrain cufftCreate failed");
      has_inverse_ = is_ok(status);
    }
    std::size_t forward_bytes = 0;
    std::size_t inverse_bytes = 0;
    if (is_ok(status))
      status = cufft_status(cufftSetAutoAllocation(forward_, 0),
                            "terrain cufftSetAutoAllocation failed");
    if (is_ok(status))
      status = cufft_status(cufftSetAutoAllocation(inverse_, 0),
                            "terrain cufftSetAutoAllocation failed");
    if (is_ok(status))
      status = cufft_status(cufftMakePlan2d(forward_, grid.ny, grid.nx, CUFFT_R2C, &forward_bytes),
                            "terrain cufftMakePlan2d (R2C) failed");
    if (is_ok(status))
      status = cufft_status(cufftMakePlan2d(inverse_, grid.ny, grid.nx, CUFFT_C2R, &inverse_bytes),
                            "terrain cufftMakePlan2d (C2R) failed");
    if (is_ok(status)) status = work_.allocate(std::max(forward_bytes, inverse_bytes));
    void* work = work_.as<void>();
    if (is_ok(status) && work != nullptr) {
      status = cufft_status(cufftSetWorkArea(forward_, work), "terrain cufftSetWorkArea failed");
      if (is_ok(status))
        status = cufft_status(cufftSetWorkArea(inverse_, work), "terrain cufftSetWorkArea failed");
    }
    if (is_ok(status))
      status =
          cufft_status(cufftSetStream(forward_, context_.stream), "terrain cufftSetStream failed");
    if (is_ok(status))
      status =
          cufft_status(cufftSetStream(inverse_, context_.stream), "terrain cufftSetStream failed");
    return status;
  }

  Status SpectralField::transform(RngKey key, int filter, double a, double b, double c) noexcept {
    const std::size_t floats =
        static_cast<std::size_t>(stride_) * static_cast<std::size_t>(grid_.ny);
    if (degenerate_)
      return cuda_status(
          cudaMemsetAsync(field_.as<float>(), 0, floats * sizeof(float), context_.stream));
    const std::size_t cells = grid_.cell_count();
    float* field = field_.as<float>();
    white_noise_kernel<<<raster::blocks_for(cells), raster::kThreads, 0, context_.stream>>>(
        key,
        grid_.nx,
        grid_.ny,
        stride_,
        field);
    Status status = launch_status();
    if (is_ok(status))
      status = cufft_status(cufftExecR2C(forward_,
                                         reinterpret_cast<cufftReal*>(field),
                                         reinterpret_cast<cufftComplex*>(field)),
                            "terrain cufftExecR2C failed");
    const FilterArguments arguments{filter,
                                    grid_.nx,
                                    grid_.ny,
                                    2.0 * kPi / (static_cast<double>(grid_.nx) * grid_.spacing_m),
                                    2.0 * kPi / (static_cast<double>(grid_.ny) * grid_.spacing_m),
                                    a,
                                    b,
                                    c};
    const std::size_t modes =
        static_cast<std::size_t>(grid_.nx / 2 + 1) * static_cast<std::size_t>(grid_.ny);
    if (is_ok(status)) {
      filter_kernel<<<raster::blocks_for(modes), raster::kThreads, 0, context_.stream>>>(
          arguments,
          reinterpret_cast<cufftComplex*>(field));
      status = launch_status();
    }
    if (is_ok(status))
      status = cufft_status(cufftExecC2R(inverse_,
                                         reinterpret_cast<cufftComplex*>(field),
                                         reinterpret_cast<cufftReal*>(field)),
                            "terrain cufftExecC2R failed");
    return status;
  }

  Status SpectralField::synthesize_power_law(RngKey key,
                                             double beta,
                                             double rolloff_length_m) noexcept {
    const double rolloff_wavenumber = 2.0 * kPi / rolloff_length_m;
    return transform(key,
                     kPowerLaw,
                     1.0 / (rolloff_wavenumber * rolloff_wavenumber),
                     0.25 * beta,
                     0.0);
  }

  Status SpectralField::synthesize_smooth(RngKey key,
                                          double length_m,
                                          double detail_length_m,
                                          double detail_ratio) noexcept {
    // In 2-D a Gaussian filter exp(-k^2 l^2 / 4) passes a variance proportional to 1 / l^2, so
    // a detail gain of ratio * l_detail / l gives the detail component ratio times the main
    // component's standard deviation.
    Status status = transform(key,
                              kSmooth,
                              0.25 * length_m * length_m,
                              0.25 * detail_length_m * detail_length_m,
                              detail_ratio * detail_length_m / length_m);
    if (!is_ok(status) || degenerate_) return status;
    raster::Workspace workspace(context_);
    status = workspace.allocate();
    raster::Moments moments{};
    if (is_ok(status))
      status = raster::reduce_moments(workspace,
                                      PaddedValue{field_.as<float>(), grid_.nx, stride_},
                                      grid_.cell_count(),
                                      moments);
    if (!is_ok(status)) return status;
    const double scale = moments.standard_deviation > 0.0 ? 1.0 / moments.standard_deviation : 0.0;
    standardize_kernel<<<raster::blocks_for(grid_.cell_count()),
                         raster::kThreads,
                         0,
                         context_.stream>>>(field_.as<float>(),
                                            grid_.nx,
                                            grid_.ny,
                                            stride_,
                                            moments.mean,
                                            scale);
    return launch_status();
  }

  Status SpectralField::copy_to(float* out) const noexcept {
    copy_dense_kernel<<<raster::blocks_for(grid_.cell_count()),
                        raster::kThreads,
                        0,
                        context_.stream>>>(field_.as<float>(), grid_.nx, grid_.ny, stride_, out);
    return launch_status();
  }
}  // namespace curf::terrain
