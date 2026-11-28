// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Band moments of the expected spectrum (spectral_moments.hpp) by a 2-D quadrature on
 * the GPU: Gauss-Legendre panels in u = ln(omega / omega_p) = (ln k + ln g) / 2 - ln omega_p
 * and tanh-sinh nodes in the half angle t = theta / 2.
 *
 * The spectrum is that of spectrum/spectrum.cpp. With x = omega / omega_p = e^u and
 * S(omega) d omega = A_gamma (hs^2 / 16) p(x) gamma^r(x) x du, p(x) = 5 x^-5 exp(-1.25 x^-4),
 * the moment densities per du are, with q(u) = A_gamma (hs^2 / 16) 5 exp(-1.25 x^-4)
 * gamma^r(x):
 *   elevation             q x^-4
 *   vertical velocity     q omega_p^2 x^-2            (omega^2)
 *   horizontal velocity   q omega_p^2 x^-2 <cos^2>, <sin^2>
 *   slope                 q (omega_p^2 / g)^2 <cos^2>, <sin^2>   (k^2 = omega^4 / g^2)
 * where <cos^2>, <sin^2> are the means of cos^2 theta and sin^2 theta over the cos-2s
 * spreading D(theta; omega) about direction_rad. No power of x is formed outside these
 * products, so no term overflows for any finite band. The current does not enter: the
 * moments describe the wave field.
 *
 * Radial resolution. The integrand is analytic in u on each side of u = 0 (x = 1, where the
 * JONSWAP width and s(omega) change form), so the band is split there and each side cut
 * into equal panels of width at most kRadialPanelWidth = 1/32 with 8-point Gauss-Legendre.
 * Its error on a panel of half-width a is c_8 a^17 max|f^(16)|, c_8 = 2^17 (8!)^4 /
 * (17 (16!)^3) = 2.2e-18. The narrowest feature is the peak enhancement, a Gaussian of
 * width sigma = 0.07 in x (and so in u at x = 1) inside exp(ln(gamma) r) with gamma <= 10:
 * |f^(16)| <= 1e9 sigma^-16 = 3e27 relative to its peak value, so with a = 1/64 a panel's
 * relative error is below 2.2e-18 * 1.9e-31 * 3e27 = 1e-21. The low-frequency edge
 * exp(-1.25 x^-4) = exp(-E) has |f^(16)| <= (4E)^16 e^-E <= 9e21, which gives 3e-32. Below
 * x_floor = (1.25 / 745)^(1/4) the spectrum is exactly 0 (spectrum.cpp), so u starts there.
 *
 * Angular resolution. D is even about the wind and depends on |cos t|^(2s), which is not
 * analytic at t = pi/2 for non-integer s, so a uniform rule in theta converges only
 * algebraically when s is small (as 2 s / N for s -> 0). Tanh-sinh on t in [0, pi/2],
 * t = (pi/4)(1 + tanh((pi/2) sinh tau)), handles both endpoints: the transformed integrand
 * is analytic in |Im tau| < d for d < pi/2, where |cos t|^(2s) grows at most as
 * cosh(Im t)^(2s); at d = 0.25, Im t <= 0.32, a factor e^(0.051 * 2 s) <= e^10 for s <= 100
 * (the largest s_max). The discretization error e^(-2 pi d / h) at h = 1/32 is e^-50, so the
 * total is below e^-40 = 4e-18 of the integral (>= 0.06 for s = 100). The nodes stop at
 * |tau| = 3.5, where the weight is below 2e-21. Dividing by the quadrature of D itself makes
 * the mean of 1 exact, so only the split between along and across depends on these nodes.
 *
 * Every error above is far below the required 1e-5 relative accuracy, and below the FP64
 * rounding of the sums (about 1e-14).
 */
#include <cmath>
#include <curf/core/constants.hpp>
#include <limits>

#include "spectrum/constants.hpp"
#include "spectrum/spectral_moments.hpp"
#include "spectrum/spectrum.hpp"

namespace curf::ocean_surface {
  namespace {

    constexpr int kThreadsPerBlock = 256;

    // Radial: panel width in u = ln x (1/16 in ln k) and 8-point Gauss-Legendre per panel.
    constexpr double kRadialPanelWidth = 1.0 / 32.0;
    constexpr int kGaussNodes = 8;
    // Nodes on [-1, 1] and weights; the four of each pair at -node and +node.
    __constant__ double kGaussNodeHalf[4] = {0.183434642495649805,
                                             0.525532409916328986,
                                             0.796666477413626740,
                                             0.960289856497536232};
    __constant__ double kGaussWeightHalf[4] = {0.362683783378361983,
                                               0.313706645877887287,
                                               0.222381034453374471,
                                               0.101228536290376259};

    // Angular: tanh-sinh step and node count on each side of tau = 0 (|tau| <= 3.5).
    constexpr double kTanhSinhStep = 1.0 / 32.0;
    constexpr int kTanhSinhHalfNodes = 112;
    constexpr int kTanhSinhNodes = 2 * kTanhSinhHalfNodes + 1;

    // The band in u: below and above u = 0, each with its own panel count.
    struct MomentGrid {
      MomentSpectrum spectrum;
      double low[2];
      double high[2];
      int panels[2];
    };

    // The tanh-sinh nodes of t in [0, pi/2] with v = pi/2 - t formed separately, so cos t,
    // cos 2t and sin 2t keep their relative accuracy at both ends. weight drops the common
    // factor h pi^2 / 8, which cancels in the ratio to the quadrature of D.
    struct AngleNode {
      double log_cos_half;  // ln cos t
      double cos2;          // cos^2 theta = cos^2 2t
      double sin2;          // sin^2 theta = sin^2 2t
      double weight;        // cosh(tau) / cosh^2((pi/2) sinh tau)
    };

    __device__ AngleNode angle_node(int index) {
      const double tau = (index - kTanhSinhHalfNodes) * kTanhSinhStep;
      const double z = 0.5 * kPi * sinh(tau);
      const double growth = exp(2.0 * z);
      const double t = 0.5 * kPi * growth / (1.0 + growth);
      const double v = 0.5 * kPi / (1.0 + growth);
      const bool near_zero = t <= v;
      const double cos_half = near_zero ? cos(t) : sin(v);
      const double cos_full = near_zero ? cos(2.0 * t) : -cos(2.0 * v);
      const double sin_full = near_zero ? sin(2.0 * t) : sin(2.0 * v);
      const double cosh_z = cosh(z);
      AngleNode node;
      node.log_cos_half = log(cos_half);
      node.cos2 = cos_full * cos_full;
      node.sin2 = sin_full * sin_full;
      node.weight = cosh(tau) / (cosh_z * cosh_z);
      return node;
    }

    // The six moment densities per du at one radial node, added to sums in
    // SpectralMoment order.
    __device__ void add_radial_node(const MomentSpectrum& spectrum,
                                    double u,
                                    double weight,
                                    const AngleNode* angles,
                                    double (&sums)[kSpectralMomentCount]) {
      const double x = exp(u);
      const double inverse_x4 = exp(-4.0 * u);
      const double offset = x - 1.0;
      const double sigma = x <= 1.0 ? kJonswapSigmaBelowPeak : kJonswapSigmaAbovePeak;
      const double peak_shape = exp(-(offset * offset) / (2.0 * sigma * sigma));
      const double q = weight * spectrum.variance_m2 * 5.0 * exp(-1.25 * inverse_x4) *
                       exp(peak_shape * spectrum.log_gamma);

      // s(omega) of spectrum.cpp, then the means of cos^2 and sin^2 theta over D.
      const double s = x <= 1.0 ? spectrum.spreading_s_max * pow(x, 5.0)
                                : spectrum.spreading_s_max * pow(x, -2.5);
      double total = 0.0;
      double along = 0.0;
      double across = 0.0;
      for (int index = 0; index < kTanhSinhNodes; ++index) {
        const double density = angles[index].weight * exp(2.0 * s * angles[index].log_cos_half);
        total += density;
        along += density * angles[index].cos2;
        across += density * angles[index].sin2;
      }
      along /= total;
      across /= total;

      const double peak2 = spectrum.peak_rad_s * spectrum.peak_rad_s;
      const double velocity = q * peak2 * exp(-2.0 * u);
      const double slope_scale = peak2 / curf::kStandardGravity;
      const double slope = q * slope_scale * slope_scale;
      sums[static_cast<int>(SpectralMoment::slope_along)] += slope * along;
      sums[static_cast<int>(SpectralMoment::slope_across)] += slope * across;
      sums[static_cast<int>(SpectralMoment::velocity_along)] += velocity * along;
      sums[static_cast<int>(SpectralMoment::velocity_across)] += velocity * across;
      sums[static_cast<int>(SpectralMoment::velocity_vertical)] += velocity;
      sums[static_cast<int>(SpectralMoment::elevation)] += q * inverse_x4;
    }

    // One block: the angle nodes into shared memory, a block-stride loop over the radial
    // nodes, then a fixed-order tree reduction, so the result does not depend on scheduling.
    __global__ void __launch_bounds__(kThreadsPerBlock)
        spectral_moments_kernel(MomentGrid grid, double* out) {
      __shared__ AngleNode angles[kTanhSinhNodes];
      __shared__ double partial[kSpectralMomentCount][kThreadsPerBlock];
      for (int index = threadIdx.x; index < kTanhSinhNodes; index += blockDim.x)
        angles[index] = angle_node(index);
      __syncthreads();

      double sums[kSpectralMomentCount] = {};
      const long long node_count =
          static_cast<long long>(kGaussNodes) * (grid.panels[0] + grid.panels[1]);
      for (long long node = threadIdx.x; node < node_count; node += blockDim.x) {
        int panel = static_cast<int>(node / kGaussNodes);
        const int gauss = static_cast<int>(node % kGaussNodes);
        const int segment = panel < grid.panels[0] ? 0 : 1;
        if (segment == 1) panel -= grid.panels[0];
        const double half_width =
            0.5 * (grid.high[segment] - grid.low[segment]) / grid.panels[segment];
        const double center = grid.low[segment] + half_width * (2.0 * panel + 1.0);
        const int pair = gauss / 2;
        const double side = gauss % 2 == 0 ? -1.0 : 1.0;
        add_radial_node(grid.spectrum,
                        center + side * half_width * kGaussNodeHalf[pair],
                        half_width * kGaussWeightHalf[pair],
                        angles,
                        sums);
      }

      for (int moment = 0; moment < kSpectralMomentCount; ++moment)
        partial[moment][threadIdx.x] = sums[moment];
      __syncthreads();
      for (int stride = kThreadsPerBlock / 2; stride > 0; stride /= 2) {
        if (static_cast<int>(threadIdx.x) < stride)
          for (int moment = 0; moment < kSpectralMomentCount; ++moment)
            partial[moment][threadIdx.x] += partial[moment][threadIdx.x + stride];
        __syncthreads();
      }
      if (threadIdx.x < kSpectralMomentCount) out[threadIdx.x] = partial[threadIdx.x][0];
    }

    // u = ln(omega / omega_p) of k under omega^2 = g k, formed in logs so no k overflows.
    double log_frequency_ratio(double k_rad_m, double log_peak) {
      return 0.5 * (std::log(curf::kStandardGravity) + std::log(k_rad_m)) - log_peak;
    }

    int panel_count(double low, double high) {
      if (!(high > low)) return 0;
      return static_cast<int>(std::ceil((high - low) / kRadialPanelWidth));
    }

  }  // namespace

  MomentSpectrum moment_spectrum(const SeaParameters& parameters) {
    return {jonswap_normalization(parameters.gamma) * parameters.hs_m * parameters.hs_m / 16.0,
            parameters.peak_angular_frequency_rad_s,
            std::log(parameters.gamma),
            parameters.spreading_s_max};
  }

  Status launch_spectral_moments(const MomentSpectrum& spectrum,
                                 double k_lo_rad_m,
                                 double k_hi_rad_m,
                                 double* out_device,
                                 cudaStream_t stream) {
    // Launch parameters only: the band in u, cut at the spectrum's zero below x_floor and at
    // the peak. An empty band gets no panels, so the kernel writes exact zeros. The largest
    // finite k_hi gives u < 360, at most about 12000 panels.
    const double log_peak = std::log(spectrum.peak_rad_s);
    const double floor_u = 0.25 * std::log(1.25 / kExpUnderflowArgument);
    const double low =
        k_lo_rad_m > 0.0 ? std::fmax(log_frequency_ratio(k_lo_rad_m, log_peak), floor_u) : floor_u;
    const double high = k_hi_rad_m > 0.0 ? log_frequency_ratio(k_hi_rad_m, log_peak)
                                         : -std::numeric_limits<double>::infinity();
    MomentGrid grid{spectrum, {low, std::fmax(low, 0.0)}, {std::fmin(high, 0.0), high}, {0, 0}};
    if (high > low) {
      grid.panels[0] = panel_count(grid.low[0], grid.high[0]);
      grid.panels[1] = panel_count(grid.low[1], grid.high[1]);
    }
    spectral_moments_kernel<<<1, kThreadsPerBlock, 0, stream>>>(grid, out_device);
    return cuda_status(cudaGetLastError());
  }

}  // namespace curf::ocean_surface
