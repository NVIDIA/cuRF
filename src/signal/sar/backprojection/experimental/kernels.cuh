// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_EXPERIMENTAL_BACKPROJECTION_KERNELS_CUH_
#define CURF_SRC_DETAIL_EXPERIMENTAL_BACKPROJECTION_KERNELS_CUH_

#include <cuda_runtime.h>

namespace curf::detail::experimental {
  // Imported from the NVRadar profiles in cuRF commit 8f172a2.
  constexpr int CURF_BP_TAYLOR_SIDE = 16;
  constexpr int CURF_BP_TAYLOR_PIXELS = CURF_BP_TAYLOR_SIDE * CURF_BP_TAYLOR_SIDE;
  constexpr int CURF_BP_LUT_SIDE = CURF_BP_TAYLOR_SIDE;
  constexpr int CURF_BP_LUT_PIXELS = CURF_BP_TAYLOR_PIXELS;

  // Phase table at integer bin b,
  //   phi = pc_partial * (rmin + b * dr)   (fp64)
  //   lut[2*b]     = (float)cos(phi)
  //   lut[2*b + 1] = (float)sin(phi)
  // Interleaved complex64. Distinct from MatX's LUT fill.
  // Launch as 1-D: one thread per bin.
  __host__ __device__ inline void range_phase_table_bin(float* lut,
                                                        int b,
                                                        double pc_partial,
                                                        double rmin,
                                                        double dr) {
    const double phi = (static_cast<double>(b) * dr + rmin) * pc_partial;
    lut[2 * b] = static_cast<float>(cos(phi));
    lut[2 * b + 1] = static_cast<float>(sin(phi));
  }

  /// @brief Evaluate the fill range phase table numerical profile.
  __global__ void fill_range_phase_table_kernel(float* lut,
                                                double pc_partial,
                                                double rmin,
                                                double dr,
                                                int Nfft) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= Nfft) {
      return;
    }
    range_phase_table_bin(lut, b, pc_partial, rmin, dr);
  }

  __global__ void block_taylor_expanded_fused_kernel(  // NOLINT
      int fcount,
      int img_width,
      int img_height,
      const int Np,
      const int phase_center_stride,
      const double rmin,
      const double dr,
      const float dr_inv,
      const double pc_partial,
      float* __restrict__ simg,
      const double* __restrict__ fvec,
      const double* __restrict__ ximg_grid,
      const double* __restrict__ yimg_grid,
      const double* __restrict__ zimg_grid,
      const double* __restrict__ phase_center,
      const double* __restrict__ R0,
      const float* __restrict__ vph,
      int Nfft) {
    (void)fcount;
    (void)fvec;
    const double TWOPI_D = 6.283185307179586476925286766559;
    const double INV_TWOPI_D = 0.15915494309189534560822210096757;
    const float INV_TWOPI_F = 0.15915494309189534f;
    const float TWOPI_HI = 6.28125f;
    const float TWOPI_LO = 1.9353071693e-3f;

    __shared__ int s_anchor_int[CURF_BP_TAYLOR_PIXELS];
    __shared__ float s_anchor_frac[CURF_BP_TAYLOR_PIXELS];
    __shared__ float s_ux_hi[CURF_BP_TAYLOR_PIXELS];
    __shared__ float s_uy_hi[CURF_BP_TAYLOR_PIXELS];
    __shared__ float s_uz_hi[CURF_BP_TAYLOR_PIXELS];
    __shared__ float s_ux_lo[CURF_BP_TAYLOR_PIXELS];
    __shared__ float s_uy_lo[CURF_BP_TAYLOR_PIXELS];
    __shared__ float s_uz_lo[CURF_BP_TAYLOR_PIXELS];
    __shared__ float s_inv_R[CURF_BP_TAYLOR_PIXELS];
    __shared__ float s_phi_anchor[CURF_BP_TAYLOR_PIXELS];
    __shared__ double s_ax_d;
    __shared__ double s_ay_d;
    __shared__ double s_az_d;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int xi = blockIdx.x * CURF_BP_TAYLOR_SIDE + threadIdx.x;
    const int yi = blockIdx.y * CURF_BP_TAYLOR_SIDE + threadIdx.y;
    const bool in_image = (xi < img_width) && (yi < img_height);
    const int image_loc = yi * img_width + xi;

    if (tid == 0) {
      const int ax = blockIdx.x * CURF_BP_TAYLOR_SIDE + CURF_BP_TAYLOR_SIDE / 2;
      const int ay = blockIdx.y * CURF_BP_TAYLOR_SIDE + CURF_BP_TAYLOR_SIDE / 2;
      const int ax_c = ax < img_width ? ax : (img_width - 1);
      const int ay_c = ay < img_height ? ay : (img_height - 1);
      const int anchor_idx = ay_c * img_width + ax_c;
      s_ax_d = ximg_grid[anchor_idx];
      s_ay_d = yimg_grid[anchor_idx];
      s_az_d = zimg_grid[anchor_idx];
    }
    __syncthreads();

    double x_d = 0.0;
    double y_d = 0.0;
    double z_d = 0.0;
    if (in_image) {
      x_d = ximg_grid[image_loc];
      y_d = yimg_grid[image_loc];
      z_d = zimg_grid[image_loc];
    }
    const double dx_full_d = x_d - s_ax_d;
    const double dy_full_d = y_d - s_ay_d;
    const double dz_full_d = z_d - s_az_d;
    const float dx_hi = in_image ? static_cast<float>(dx_full_d) : 0.0f;
    const float dy_hi = in_image ? static_cast<float>(dy_full_d) : 0.0f;
    const float dz_hi = in_image ? static_cast<float>(dz_full_d) : 0.0f;
    const float dx_lo =
        in_image ? static_cast<float>(dx_full_d - static_cast<double>(dx_hi)) : 0.0f;
    const float dy_lo =
        in_image ? static_cast<float>(dy_full_d - static_cast<double>(dy_hi)) : 0.0f;
    const float dz_lo =
        in_image ? static_cast<float>(dz_full_d - static_cast<double>(dz_hi)) : 0.0f;

    const float pc_partial_hi = static_cast<float>(pc_partial);
    const float pc_partial_lo = static_cast<float>(pc_partial - static_cast<double>(pc_partial_hi));

    float acc_r = 0.0f;
    float acc_i = 0.0f;

    for (int chunk = 0; chunk < Np; chunk += CURF_BP_TAYLOR_PIXELS) {
      const int remain = Np - chunk;
      const int chunk_size = remain < CURF_BP_TAYLOR_PIXELS ? remain : CURF_BP_TAYLOR_PIXELS;

      if (tid < chunk_size) {
        const int p = chunk + tid;
        const double pcx = phase_center[p];
        const double pcy = phase_center[p + phase_center_stride];
        const double pcz = phase_center[p + phase_center_stride * 2];
        const double R0_p_d = R0[p];

        const double dxa = s_ax_d - pcx;
        const double dya = s_ay_d - pcy;
        const double dza = s_az_d - pcz;
        const double R_anchor_pure = sqrt(dxa * dxa + dya * dya + dza * dza);
        const double R_anchor = R_anchor_pure - R0_p_d;
        const double bin_anchor = (R_anchor - rmin) / dr;
        const double bin_floor = floor(bin_anchor);
        const double inv_R_d = 1.0 / R_anchor_pure;

        const double ux_full = dxa * inv_R_d;
        const double uy_full = dya * inv_R_d;
        const double uz_full = dza * inv_R_d;
        const float ux_hi = static_cast<float>(ux_full);
        const float uy_hi = static_cast<float>(uy_full);
        const float uz_hi = static_cast<float>(uz_full);

        const double phi_anchor_d = pc_partial * R_anchor;
        const double k_a = trunc(phi_anchor_d * INV_TWOPI_D);
        const double phi_anchor_w = fma(-k_a, TWOPI_D, phi_anchor_d);

        s_anchor_int[tid] = static_cast<int>(bin_floor);
        s_anchor_frac[tid] = static_cast<float>(bin_anchor - bin_floor);
        s_ux_hi[tid] = ux_hi;
        s_uy_hi[tid] = uy_hi;
        s_uz_hi[tid] = uz_hi;
        s_ux_lo[tid] = static_cast<float>(ux_full - static_cast<double>(ux_hi));
        s_uy_lo[tid] = static_cast<float>(uy_full - static_cast<double>(uy_hi));
        s_uz_lo[tid] = static_cast<float>(uz_full - static_cast<double>(uz_hi));
        s_inv_R[tid] = static_cast<float>(inv_R_d);
        s_phi_anchor[tid] = static_cast<float>(phi_anchor_w);
      }
      __syncthreads();

      if (in_image) {
#pragma unroll 4
        for (int j = 0; j < chunk_size; ++j) {
          const float ux_hi = s_ux_hi[j];
          const float uy_hi = s_uy_hi[j];
          const float uz_hi = s_uz_hi[j];
          const float ux_lo = s_ux_lo[j];
          const float uy_lo = s_uy_lo[j];
          const float uz_lo = s_uz_lo[j];
          const float invR = s_inv_R[j];

          const float t1_hi = ux_hi * dx_hi;
          const float t1_lo = fmaf(ux_hi, dx_hi, -t1_hi);
          const float t1_off = fmaf(ux_lo, dx_hi, ux_hi * dx_lo);
          const float t2_hi = uy_hi * dy_hi;
          const float t2_lo = fmaf(uy_hi, dy_hi, -t2_hi);
          const float t2_off = fmaf(uy_lo, dy_hi, uy_hi * dy_lo);
          const float t3_hi = uz_hi * dz_hi;
          const float t3_lo = fmaf(uz_hi, dz_hi, -t3_hi);
          const float t3_off = fmaf(uz_lo, dz_hi, uz_hi * dz_lo);

          const float s12 = t1_hi + t2_hi;
          const float s12_b = s12 - t1_hi;
          const float e12 = (t1_hi - (s12 - s12_b)) + (t2_hi - s12_b);
          const float dot_hi = s12 + t3_hi;
          const float s_hi_b = dot_hi - s12;
          const float e3 = (s12 - (dot_hi - s_hi_b)) + (t3_hi - s_hi_b);

          const float dot_lo =
              ((t1_lo + t2_lo) + t3_lo) + ((t1_off + t2_off) + t3_off) + (e12 + e3);

          // perp_sq: explicit fmaf to fold the dsq - dot_hi*dot_hi
          // cancellation into a single rounding step.
          const float dsq = fmaf(dx_hi, dx_hi, fmaf(dy_hi, dy_hi, dz_hi * dz_hi));
          const float perp_sq = fmaf(-dot_hi, dot_hi, dsq);
          const float corr = perp_sq * 0.5f * invR * fmaf(-dot_hi, invR, 1.0f);

          const float dR_hi = dot_hi + corr;
          const float dR_corr_err = corr - (dR_hi - dot_hi);
          const float dR_lo = dot_lo + dR_corr_err;

          // bin_loc: fold dR_hi*dr_inv + frac into one fmaf.
          const float bin_loc = fmaf(dR_hi, dr_inv, s_anchor_frac[j]);
          const float bf_floor = floorf(bin_loc);
          const int b1 = s_anchor_int[j] + static_cast<int>(bf_floor);
          const float w = bin_loc - bf_floor;
          if ((b1 < 0) || (b1 >= Nfft - 1)) {
            continue;
          }

          // vph linear interp: fold v1 + w*(v2 - v1) into one fmaf.
          const int p = chunk + j;
          const int pulse_offset = p * Nfft * 2;
          const float v1r = vph[pulse_offset + b1 * 2];
          const float v1i = vph[pulse_offset + b1 * 2 + 1];
          const float v2r = vph[pulse_offset + b1 * 2 + 2];
          const float v2i = vph[pulse_offset + b1 * 2 + 3];
          const float vr = fmaf(w, v2r - v1r, v1r);
          const float vi = fmaf(w, v2i - v1i, v1i);

          // p_hi / p_lo: collapse (p_err + p_cross) + p_corr into
          // a single accumulator updated by chained fmafs.
          const float p_hi = pc_partial_hi * dR_hi;
          float p_lo = fmaf(pc_partial_hi, dR_hi, -p_hi);
          p_lo = fmaf(pc_partial_hi, dR_lo, p_lo);
          p_lo = fmaf(pc_partial_lo, dR_hi, p_lo);

          const float k1 = truncf(p_hi * INV_TWOPI_F);
          const float w1 = fmaf(-k1, TWOPI_HI, p_hi);
          const float p_hi_w = fmaf(-k1, TWOPI_LO, w1);

          const float phi_t = (s_phi_anchor[j] + p_hi_w) + p_lo;
          const float mfr = cosf(phi_t);
          const float mfi = sinf(phi_t);

          acc_r = fmaf(vr, mfr, fmaf(-vi, mfi, acc_r));
          acc_i = fmaf(vr, mfi, fmaf(vi, mfr, acc_i));
        }
      }
      __syncthreads();
    }

    if (in_image) {
      simg[2 * image_loc] += acc_r;
      simg[2 * image_loc + 1] += acc_i;
    }
  }

  __global__ void __launch_bounds__(CURF_BP_LUT_PIXELS)
      block_taylor_expanded_fused_phase_lut_vectorized_kernel(  // NOLINT
          int fcount,
          int img_width,
          int img_height,
          const int Np,
          const int phase_center_stride,
          const double rmin,
          const double dr,
          const float dr_inv,
          const float pc_partial_dr,
          float* __restrict__ simg,
          const double* __restrict__ fvec,
          const double* __restrict__ ximg_grid,
          const double* __restrict__ yimg_grid,
          const double* __restrict__ zimg_grid,
          const double* __restrict__ phase_center,
          const double* __restrict__ R0,
          const float* __restrict__ vph,
          const float* __restrict__ phase_lut,
          int Nfft) {
    (void)fcount;
    (void)fvec;
    // Packed per-pulse shared state: one float4 {ux,uy,uz,1/R} + one
    // float2 {anchor_frac, __int_as_float(anchor_int)}.
    __shared__ float4 s_u[CURF_BP_LUT_PIXELS];
    __shared__ float2 s_anchor[CURF_BP_LUT_PIXELS];
    __shared__ double s_ax_d;
    __shared__ double s_ay_d;
    __shared__ double s_az_d;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int xi = blockIdx.x * CURF_BP_LUT_SIDE + threadIdx.x;
    const int yi = blockIdx.y * CURF_BP_LUT_SIDE + threadIdx.y;
    const bool in_image = (xi < img_width) && (yi < img_height);
    const int image_loc = yi * img_width + xi;

    if (tid == 0) {
      const int ax = blockIdx.x * CURF_BP_LUT_SIDE + CURF_BP_LUT_SIDE / 2;
      const int ay = blockIdx.y * CURF_BP_LUT_SIDE + CURF_BP_LUT_SIDE / 2;
      const int ax_c = ax < img_width ? ax : (img_width - 1);
      const int ay_c = ay < img_height ? ay : (img_height - 1);
      const int anchor_idx = ay_c * img_width + ax_c;
      s_ax_d = ximg_grid[anchor_idx];
      s_ay_d = yimg_grid[anchor_idx];
      s_az_d = zimg_grid[anchor_idx];
    }
    __syncthreads();

    double x_d = 0.0;
    double y_d = 0.0;
    double z_d = 0.0;
    if (in_image) {
      x_d = ximg_grid[image_loc];
      y_d = yimg_grid[image_loc];
      z_d = zimg_grid[image_loc];
    }
    const float dx_hi = in_image ? static_cast<float>(x_d - s_ax_d) : 0.0f;
    const float dy_hi = in_image ? static_cast<float>(y_d - s_ay_d) : 0.0f;
    const float dz_hi = in_image ? static_cast<float>(z_d - s_az_d) : 0.0f;

    const float2* __restrict__ vph2 = reinterpret_cast<const float2*>(vph);
    const float2* __restrict__ lut2 = reinterpret_cast<const float2*>(phase_lut);

    float acc_r = 0.0f;
    float acc_i = 0.0f;

    for (int chunk = 0; chunk < Np; chunk += CURF_BP_LUT_PIXELS) {
      const int remain = Np - chunk;
      const int chunk_size = remain < CURF_BP_LUT_PIXELS ? remain : CURF_BP_LUT_PIXELS;

      if (tid < chunk_size) {
        const int p = chunk + tid;
        const double pcx = phase_center[p];
        const double pcy = phase_center[p + phase_center_stride];
        const double pcz = phase_center[p + phase_center_stride * 2];
        const double R0_p_d = R0[p];

        const double dxa = s_ax_d - pcx;
        const double dya = s_ay_d - pcy;
        const double dza = s_az_d - pcz;
        const double R_anchor_pure = sqrt(dxa * dxa + dya * dya + dza * dza);
        const double R_anchor = R_anchor_pure - R0_p_d;
        const double bin_anchor = (R_anchor - rmin) / dr;
        const double bin_floor = floor(bin_anchor);
        const double inv_R_d = 1.0 / R_anchor_pure;

        s_u[tid] = make_float4(static_cast<float>(dxa * inv_R_d),
                               static_cast<float>(dya * inv_R_d),
                               static_cast<float>(dza * inv_R_d),
                               static_cast<float>(inv_R_d));
        s_anchor[tid] = make_float2(static_cast<float>(bin_anchor - bin_floor),
                                    __int_as_float(static_cast<int>(bin_floor)));
      }
      __syncthreads();

      if (in_image) {
#pragma unroll 4
        for (int j = 0; j < chunk_size; ++j) {
          const float4 u = s_u[j];
          const float2 a = s_anchor[j];
          const float ux_hi = u.x;
          const float uy_hi = u.y;
          const float uz_hi = u.z;
          const float invR = u.w;

          // Keep the parent's exact summation order: rewriting this
          // as an explicit fmaf chain changes the fp32 rounding.
          const float t1_hi = ux_hi * dx_hi;
          const float t2_hi = uy_hi * dy_hi;
          const float t3_hi = uz_hi * dz_hi;
          const float s12 = t1_hi + t2_hi;
          const float dot_hi = s12 + t3_hi;

          const float dsq = fmaf(dx_hi, dx_hi, fmaf(dy_hi, dy_hi, dz_hi * dz_hi));
          const float perp_sq = fmaf(-dot_hi, dot_hi, dsq);
          const float corr = perp_sq * 0.5f * invR * fmaf(-dot_hi, invR, 1.0f);
          const float dR_hi = dot_hi + corr;

          const float bin_loc = fmaf(dR_hi, dr_inv, a.x);
          const float bf_floor = floorf(bin_loc);
          const int b1 = __float_as_int(a.y) + static_cast<int>(bf_floor);
          const float w = bin_loc - bf_floor;
          if ((b1 < 0) || (b1 >= Nfft - 1)) {
            continue;
          }

          const int p = chunk + j;
          const int row = p * Nfft;
          const float2 v1 = vph2[row + b1];
          const float2 v2 = vph2[row + b1 + 1];
          const float vr = fmaf(w, v2.x - v1.x, v1.x);
          const float vi = fmaf(w, v2.y - v1.y, v1.y);

          const float2 base = lut2[b1];
          float incr_sin = 0.0f;
          float incr_cos = 0.0f;
          __sincosf(pc_partial_dr * w, &incr_sin, &incr_cos);
          const float mfr = base.x * incr_cos - base.y * incr_sin;
          const float mfi = base.x * incr_sin + base.y * incr_cos;

          acc_r = fmaf(vr, mfr, fmaf(-vi, mfi, acc_r));
          acc_i = fmaf(vr, mfi, fmaf(vi, mfr, acc_i));
        }
      }
      __syncthreads();
    }

    if (in_image) {
      simg[2 * image_loc] += acc_r;
      simg[2 * image_loc + 1] += acc_i;
    }
  }

}  // namespace curf::detail::experimental

#endif  // CURF_SRC_DETAIL_EXPERIMENTAL_BACKPROJECTION_KERNELS_CUH_
