// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FP32 GPU evaluator for the fields of one tile. For each requested field pair, one
 * kernel builds the packed spectrum at time t, cuFFT inverts it in place, and a second
 * kernel unpacks the two fields.
 *
 * Two real fields A and B share one transform: F = A^ + i B^ is inverted, and since A^
 * and B^ are Hermitian, the real part of the result is A and the imaginary part B. The
 * kernels read the time from device memory or a launch argument, and zero the bins at or
 * above the band limit.
 */
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <curf_internal/cufft_status.hpp>
#include <vector>

#include "cascade/initial_spectrum.hpp"
#include "evolution/bin_wavenumber.hpp"
#include "evolution/tile_fields.hpp"

namespace curf::ocean_surface {
  namespace {

    constexpr int kThreadsPerBlock = 256;
    constexpr int kNoField = -1;
    // The velocity divergence, evaluated alongside the TileFields but not one of them.
    constexpr int kDivergenceField = kTileFieldCount;

    // The fixed field pairs. A field's pair never depends on the request, so its values do
    // not either. Partners have similar magnitudes, so the FP32 rounding of the shared
    // transform does not scale with a much larger partner: on a fine tile eta ~ D,
    // slopes ~ dD/da ~ k eta, w ~ omega eta and curvatures ~ k^2 eta, which is far from
    // Dy, so elevation_xy has its own transform. The second field is the imaginary part.
    struct FieldPair {
      int real_field;
      int imaginary_field;  // kNoField when the pair holds one field
    };
    constexpr FieldPair kFieldPairs[] = {
        {static_cast<int>(TileField::elevation), static_cast<int>(TileField::displacement_x)},
        {static_cast<int>(TileField::displacement_y), kNoField},
        {static_cast<int>(TileField::slope_x), static_cast<int>(TileField::slope_y)},
        {static_cast<int>(TileField::displacement_xx),
         static_cast<int>(TileField::displacement_yy)},
        {static_cast<int>(TileField::displacement_xy), static_cast<int>(TileField::velocity_w)},
        {static_cast<int>(TileField::velocity_u), static_cast<int>(TileField::velocity_v)},
        {static_cast<int>(TileField::elevation_xx), static_cast<int>(TileField::elevation_yy)},
        {static_cast<int>(TileField::elevation_xy), kNoField},
        {kDivergenceField, kNoField},
    };

    constexpr std::uint32_t kAllFieldsMask = (1u << kTileFieldCount) - 1u;

    struct SpectrumArguments {
      const float2* h0;
      const double* omega_rad_s;
      float2* spectrum;  // n*n bins
      int n;
      double wavenumber_step_rad_m;
      double current_mps[2];
      EvaluationTime time;
      double k_max_rad_m;  // bins with |k| >= k_max are zero
      FieldPair pair;
    };

    struct UnpackArguments {
      const float2* spectrum;
      int n;
      float* real_output;
      float* imaginary_output;  // null when the pair holds one field
      float real_offset;        // the current for u and v, otherwise 0
      float imaginary_offset;
    };

    // The FP32 multipliers of one bin, rounded from FP64 (tile_fields.hpp lists them).
    struct BinMultipliers {
      float kx;
      float ky;
      float kx_over_k;
      float ky_over_k;
      float kxx_over_k;
      float kyy_over_k;
      float kxy_over_k;
      float omega;
      float omega_kx_over_k;
      float omega_ky_over_k;
      float omega_k;
      float kxx;
      float kyy;
      float kxy;
    };

    __device__ float2 scale(float factor, float2 value) {
      return make_float2(factor * value.x, factor * value.y);
    }

    // i * factor * value.
    __device__ float2 scale_by_i(float factor, float2 value) {
      return make_float2(-factor * value.y, factor * value.x);
    }

    __device__ float2 field_spectrum(int field,
                                     const BinMultipliers& multipliers,
                                     float2 sum,
                                     float2 difference) {
      // du/dx + dv/dy: i k . (omega k / |k|) = i omega |k| on (h+ - h-).
      if (field == kDivergenceField) return scale_by_i(multipliers.omega_k, difference);
      switch (static_cast<TileField>(field)) {
        case TileField::elevation:
          return sum;
        case TileField::slope_x:
          return scale_by_i(multipliers.kx, sum);
        case TileField::slope_y:
          return scale_by_i(multipliers.ky, sum);
        case TileField::displacement_x:
          return scale_by_i(multipliers.kx_over_k, sum);
        case TileField::displacement_y:
          return scale_by_i(multipliers.ky_over_k, sum);
        case TileField::displacement_xx:
          return scale(-multipliers.kxx_over_k, sum);
        case TileField::displacement_yy:
          return scale(-multipliers.kyy_over_k, sum);
        case TileField::displacement_xy:
          return scale(-multipliers.kxy_over_k, sum);
        case TileField::velocity_u:
          return scale(multipliers.omega_kx_over_k, difference);
        case TileField::velocity_v:
          return scale(multipliers.omega_ky_over_k, difference);
        case TileField::velocity_w:
          return scale_by_i(-multipliers.omega, difference);
        case TileField::elevation_xx:
          return scale(-multipliers.kxx, sum);
        case TileField::elevation_yy:
          return scale(-multipliers.kyy, sum);
        case TileField::elevation_xy:
          return scale(-multipliers.kxy, sum);
      }
      return make_float2(0.0f, 0.0f);
    }

    // One thread per bin: h+ and h- at time t, then the pair's packed spectrum A^ + i B^.
    __global__ void build_pair_spectrum_kernel(SpectrumArguments args) {
      const std::int64_t n = args.n;
      const std::int64_t bin = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (bin >= n * n) return;
      const int ix = static_cast<int>(bin % n);
      const int jy = static_cast<int>(bin / n);
      const int i = ix < n / 2 ? ix : ix - static_cast<int>(n);
      const int j = jy < n / 2 ? jy : jy - static_cast<int>(n);
      const double kx = i * args.wavenumber_step_rad_m;
      const double ky = j * args.wavenumber_step_rad_m;
      const double k = hypot(kx, ky);

      BinMultipliers multipliers{};
      float2 sum = make_float2(0.0f, 0.0f);
      float2 difference = make_float2(0.0f, 0.0f);
      if (k > 0.0 && k < args.k_max_rad_m) {
        const double omega = args.omega_rad_s[bin];
        const double t_s = args.time.device_t_s != nullptr ? *args.time.device_t_s : args.time.t_s;
        const BinPhases phases =
            bin_phases(kx, ky, omega, args.current_mps[0], args.current_mps[1], t_s);
        float sin_plus = 0.0f;
        float cos_plus = 0.0f;
        float sin_minus = 0.0f;
        float cos_minus = 0.0f;
        sincosf(static_cast<float>(phases.plus_rad), &sin_plus, &cos_plus);
        sincosf(static_cast<float>(phases.minus_rad), &sin_minus, &cos_minus);

        // h+ = h0(k) e^(-i phase+); h- = conj(h0(-k)) e^(+i phase-).
        const std::int64_t negated_bin = ((n - jy) % n) * n + (n - ix) % n;
        const float2 h0_k = args.h0[bin];
        const float2 h0_negated = args.h0[negated_bin];
        const float2 h_plus = make_float2(h0_k.x * cos_plus + h0_k.y * sin_plus,
                                          h0_k.y * cos_plus - h0_k.x * sin_plus);
        const float2 h_minus = make_float2(h0_negated.x * cos_minus + h0_negated.y * sin_minus,
                                           h0_negated.x * sin_minus - h0_negated.y * cos_minus);
        sum = make_float2(h_plus.x + h_minus.x, h_plus.y + h_minus.y);
        difference = make_float2(h_plus.x - h_minus.x, h_plus.y - h_minus.y);

        multipliers.kx = static_cast<float>(kx);
        multipliers.ky = static_cast<float>(ky);
        multipliers.kx_over_k = static_cast<float>(kx / k);
        multipliers.ky_over_k = static_cast<float>(ky / k);
        multipliers.kxx_over_k = static_cast<float>(kx * kx / k);
        multipliers.kyy_over_k = static_cast<float>(ky * ky / k);
        multipliers.kxy_over_k = static_cast<float>(kx * ky / k);
        multipliers.omega = static_cast<float>(omega);
        multipliers.omega_kx_over_k = static_cast<float>(omega * kx / k);
        multipliers.omega_ky_over_k = static_cast<float>(omega * ky / k);
        multipliers.omega_k = static_cast<float>(omega * k);
        multipliers.kxx = static_cast<float>(kx * kx);
        multipliers.kyy = static_cast<float>(ky * ky);
        multipliers.kxy = static_cast<float>(kx * ky);
      }

      const float2 real_part = field_spectrum(args.pair.real_field, multipliers, sum, difference);
      float2 imaginary_part = make_float2(0.0f, 0.0f);
      if (args.pair.imaginary_field != kNoField)
        imaginary_part = field_spectrum(args.pair.imaginary_field, multipliers, sum, difference);
      args.spectrum[bin] =
          make_float2(real_part.x - imaginary_part.y, real_part.y + imaginary_part.x);
    }

    // One thread per point: the pair's fields from the real and imaginary parts.
    __global__ void unpack_pair_kernel(UnpackArguments args) {
      const std::int64_t n = args.n;
      const std::int64_t point = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (point >= n * n) return;
      const float2 value = args.spectrum[point];
      if (args.real_output != nullptr) args.real_output[point] = value.x + args.real_offset;
      if (args.imaginary_output != nullptr)
        args.imaginary_output[point] = value.y + args.imaginary_offset;
    }

    using internal::cufft_status;

    unsigned int block_count(std::int64_t thread_count) {
      return static_cast<unsigned int>((thread_count + kThreadsPerBlock - 1) / kThreadsPerBlock);
    }

    bool requested(std::uint32_t field_mask, int field) {
      return field != kNoField && field != kDivergenceField && (field_mask & (1u << field)) != 0;
    }

  }  // namespace

  TileEvaluator::TileEvaluator() = default;

  TileEvaluator::~TileEvaluator() { release(); }

  int TileEvaluator::size() const noexcept { return n_; }

  std::size_t TileEvaluator::device_bytes() const noexcept {
    const std::size_t bin_count = static_cast<std::size_t>(n_) * n_;
    return bin_count * (sizeof(cufftComplex) + sizeof(double) + sizeof(cufftComplex)) +
           work_area_bytes_;
  }

  void TileEvaluator::release() noexcept {
    if (has_plan_) cufftDestroy(plan_);
    has_plan_ = false;
    cudaFree(device_h0_);
    cudaFree(device_omega_rad_s_);
    cudaFree(device_spectrum_);
    cudaFree(device_work_area_);
    device_h0_ = nullptr;
    device_omega_rad_s_ = nullptr;
    device_spectrum_ = nullptr;
    device_work_area_ = nullptr;
    work_area_bytes_ = 0;
    n_ = 0;
  }

  Status TileEvaluator::create(const SeaParameters& parameters,
                               const TileBand& tile,
                               const std::vector<std::complex<double>>& h0,
                               cudaStream_t stream) {
    release();
    const Status tile_status = check_tile_band(tile);
    if (!is_ok(tile_status)) return tile_status;
    const int n = tile.n;
    const std::size_t bin_count = static_cast<std::size_t>(n) * n;
    if (h0.size() != bin_count) return invalid("h0 must hold N*N bins");

    const double step_rad_m = 2.0 * kPi / tile.size_m;
    std::vector<cufftComplex> h0_float(bin_count, make_float2(0.0f, 0.0f));
    std::vector<double> omega_rad_s(bin_count);
    for (int jy = 0; jy < n; ++jy) {
      for (int ix = 0; ix < n; ++ix) {
        const std::size_t bin = static_cast<std::size_t>(jy) * n + ix;
        if (!is_excluded_bin(ix, jy, n))
          h0_float[bin] =
              make_float2(static_cast<float>(h0[bin].real()), static_cast<float>(h0[bin].imag()));
        omega_rad_s[bin] = bin_wavenumber(ix, jy, n, step_rad_m).omega_rad_s;
      }
    }

    Status status = cuda_status(
        cudaMalloc(reinterpret_cast<void**>(&device_h0_), bin_count * sizeof(cufftComplex)));
    if (is_ok(status))
      status = cuda_status(
          cudaMalloc(reinterpret_cast<void**>(&device_omega_rad_s_), bin_count * sizeof(double)));
    if (is_ok(status))
      status = cuda_status(cudaMalloc(reinterpret_cast<void**>(&device_spectrum_),
                                      bin_count * sizeof(cufftComplex)));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_h0_,
                                           h0_float.data(),
                                           bin_count * sizeof(cufftComplex),
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_omega_rad_s_,
                                           omega_rad_s.data(),
                                           bin_count * sizeof(double),
                                           cudaMemcpyHostToDevice,
                                           stream));
    // The host staging vectors end with this call.
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));

    // The evaluator owns the work area, so device_bytes can report it.
    if (is_ok(status)) {
      status = cufft_status(cufftCreate(&plan_), "tile evaluator cufftCreate failed");
      has_plan_ = is_ok(status);
    }
    if (is_ok(status))
      status = cufft_status(cufftSetAutoAllocation(plan_, 0),
                            "tile evaluator cufftSetAutoAllocation failed");
    std::size_t work_bytes = 0;
    if (is_ok(status))
      status = cufft_status(cufftMakePlan2d(plan_, n, n, CUFFT_C2C, &work_bytes),
                            "tile evaluator cufftMakePlan2d failed");
    if (is_ok(status) && work_bytes > 0) {
      status = cuda_status(cudaMalloc(&device_work_area_, work_bytes));
      if (is_ok(status)) work_area_bytes_ = work_bytes;
    }
    if (is_ok(status))
      status = cufft_status(cufftSetWorkArea(plan_, device_work_area_),
                            "tile evaluator cufftSetWorkArea failed");
    if (!is_ok(status)) {
      release();
      return status;
    }

    n_ = n;
    wavenumber_step_rad_m_ = step_rad_m;
    current_mps_[0] = parameters.current_mps[0];
    current_mps_[1] = parameters.current_mps[1];
    return success();
  }

  Status TileEvaluator::evaluate(double t_s,
                                 std::uint32_t field_mask,
                                 float* const* device_fields,
                                 cudaStream_t stream) {
    if (n_ == 0) return failure(StatusCode::not_supported, "tile evaluator is not created");
    if ((field_mask & ~kAllFieldsMask) != 0) return invalid("unknown tile field in mask");
    if (!std::isfinite(t_s)) return invalid("t_s must be finite");
    return evaluate({nullptr, t_s},
                    kUnlimitedBand_rad_m,
                    field_mask,
                    device_fields,
                    nullptr,
                    stream);
  }

  Status TileEvaluator::evaluate(const EvaluationTime& time,
                                 double k_max_rad_m,
                                 std::uint32_t field_mask,
                                 float* const* device_fields,
                                 float* device_divergence,
                                 cudaStream_t stream) {
    if (n_ == 0) return failure(StatusCode::not_supported, "tile evaluator is not created");
    if ((field_mask & ~kAllFieldsMask) != 0) return invalid("unknown tile field in mask");
    if (time.device_t_s == nullptr && !std::isfinite(time.t_s))
      return invalid("t_s must be finite");
    if (!(k_max_rad_m > 0.0)) return invalid("k_max must be > 0");
    if (field_mask == 0 && device_divergence == nullptr) return success();
    if (field_mask != 0 && device_fields == nullptr)
      return invalid("device_fields must not be null");
    for (int field = 0; field < kTileFieldCount; ++field) {
      if (requested(field_mask, field) && device_fields[field] == nullptr)
        return invalid("a requested tile field has a null output");
    }

    const std::int64_t bin_count = static_cast<std::int64_t>(n_) * n_;
    const auto offset_of = [&](int field) {
      if (field == static_cast<int>(TileField::velocity_u))
        return static_cast<float>(current_mps_[0]);
      if (field == static_cast<int>(TileField::velocity_v))
        return static_cast<float>(current_mps_[1]);
      return 0.0f;
    };
    const auto output_of = [&](int field) -> float* {
      if (field == kDivergenceField) return device_divergence;
      return requested(field_mask, field) ? device_fields[field] : nullptr;
    };
    SpectrumArguments spectrum{};
    spectrum.h0 = device_h0_;
    spectrum.omega_rad_s = device_omega_rad_s_;
    spectrum.spectrum = device_spectrum_;
    spectrum.n = n_;
    spectrum.wavenumber_step_rad_m = wavenumber_step_rad_m_;
    spectrum.current_mps[0] = current_mps_[0];
    spectrum.current_mps[1] = current_mps_[1];
    spectrum.time = time;
    spectrum.k_max_rad_m = k_max_rad_m;
    Status status =
        cufft_status(cufftSetStream(plan_, stream), "tile evaluator cufftSetStream failed");
    if (!is_ok(status)) return status;

    // Each requested pair in turn through the one scratch spectrum; CUFFT_INVERSE is the
    // unnormalized sum with e^(+i k.x).
    for (const FieldPair& pair : kFieldPairs) {
      float* const real_output = output_of(pair.real_field);
      float* const imaginary_output =
          pair.imaginary_field == kNoField ? nullptr : output_of(pair.imaginary_field);
      if (real_output == nullptr && imaginary_output == nullptr) continue;

      spectrum.pair = pair;
      build_pair_spectrum_kernel<<<block_count(bin_count), kThreadsPerBlock, 0, stream>>>(spectrum);
      status = cuda_status(cudaGetLastError());
      if (!is_ok(status)) return status;

      status = cufft_status(cufftExecC2C(plan_, device_spectrum_, device_spectrum_, CUFFT_INVERSE),
                            "tile evaluator cufftExecC2C failed");
      if (!is_ok(status)) return status;

      UnpackArguments unpack{};
      unpack.spectrum = device_spectrum_;
      unpack.n = n_;
      unpack.real_output = real_output;
      unpack.imaginary_output = imaginary_output;
      unpack.real_offset = offset_of(pair.real_field);
      unpack.imaginary_offset = offset_of(pair.imaginary_field);
      unpack_pair_kernel<<<block_count(bin_count), kThreadsPerBlock, 0, stream>>>(unpack);
      status = cuda_status(cudaGetLastError());
      if (!is_ok(status)) return status;
    }
    return success();
  }

}  // namespace curf::ocean_surface
