// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The sigma0 table build (sigma0_tables.hpp), all on the stream, in FP64.
 * Sigma0Tables::create launches the kernels in dependency order: B_K's transition function and
 * breaking source, then wind and band integrals give each physics model's surface parameters,
 * which give the patch tables and the physics means; the breaking level and the calibration to
 * the empirical mean follow, then the node tables for download, and the film elasticity axis.
 * There are three physics models: the patch tables (actual wind, intermediate tilt band) and the
 * calibration's mean for HH and VV (each polarization's clamped wind, full tilt band). An X-band
 * build first runs C band's models and breaking level at the C calibration frequency and U10 held
 * to C's HH wind box, since X takes its breaking calibration from C. Every reduction has a fixed
 * order, so a build is bitwise reproducible on any stream.
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <curf/core/constants.hpp>
#include <curf/simulation/environment/sea_surface/sea_water_permittivity.hpp>
#include <limits>
#include <utility>
#include <vector>

#include "physics/empirical_mean.cuh"
#include "physics/local_bragg.cuh"
#include "physics/short_wave_spectrum.cuh"
#include "physics/sigma0_tables.hpp"

namespace curf::sea_clutter {
  namespace {

    constexpr int kThreadsPerBlock = 256;
    constexpr int kBraggThreadsPerBlock = 128;

    // Wavenumber integrals: Gauss-Legendre panels of at most 0.05 in ln k between the kinks of
    // B_K, times a midpoint rule in the wave direction. B_K is periodic in phi with one kink,
    // at phi = pi, where it is at most 0.14 of its peak.
    constexpr double kLogPanelWidth = 0.05;
    constexpr int kAngleNodes = 256;

    // B_K may have kinks where beta_nu(k) changes sign, at their parasitic images
    // k_gamma^2 / k, and at the two ends of the breaking source's k_m = min(k / 10, k_wb),
    // 10 k_lo and 10 k_wb. The sign changes are bracketed on a log grid of 1000 points per decade
    // and bisected; the clean models resolve kMaxGrowthRoots of them, a film (whose resonance can
    // open a band of negative growth) kMaxDampedRoots.
    constexpr int kMaxGrowthRoots = kMaxGrowthCrossings;
    constexpr int kMaxDampedRoots = 2 * kMaxGrowthRoots;
    constexpr int kMaxBreakpoints = 2 * kMaxDampedRoots + 2;
    constexpr double kRootScanLow_rad_m = 1e-3;
    constexpr double kRootScanDecades = 8.0;
    constexpr int kRootScanIntervals = 8000;
    constexpr int kBisectionSteps = 100;

    enum ModelIndex { kPatchModel, kHhMeanModel, kVvMeanModel };
    constexpr int kModelCount = 3;

    enum StatisticsTask { kTaskTiltSlopes, kTaskBreaking };
    constexpr int kStatisticsTaskCount = 2;
    constexpr int kStatisticsSumCount = kModelCount * kStatisticsTaskCount * 2;

    struct ModelWinds {
      double speed_mps[kModelCount];
    };

    // The wind of one physics model, the kinks of its B_K, ascending, and the sign changes of
    // beta_nu(k) along the wind, ascending.
    struct ModelWind {
      sea_surface::KhccWind wind;
      int breakpoint_count;
      double breakpoints_rad_m[kMaxBreakpoints];
      int root_count;
      double roots_rad_m[kMaxDampedRoots];
    };

    // The wavenumber ranges of the statistics: [join_k, k_r / 4) and [k_wb / 100, k_wb].
    struct StatisticsRanges {
      double low_rad_m[kStatisticsTaskCount];
      double high_rad_m[kStatisticsTaskCount];
    };

    struct NodeGrid {
      double radar_wavenumber_rad_m;
      int incidence_count;
      int azimuth_count;

      __device__ double incidence_rad(int i) const {
        return i * (kMaxIncidence_rad / (incidence_count - 1));
      }
      __device__ double azimuth_rad(int j) const { return j * (kTwoPi / azimuth_count); }
      __device__ long long plane() const {
        return static_cast<long long>(incidence_count) * azimuth_count;
      }
      // B(k, phi) = B(k, -phi), so every look-dependent table is even in azimuth: the kernels
      // compute azimuths 0 .. pi and write node j and its mirror (count - j) mod count.
      __device__ int half_azimuth_count() const { return azimuth_count / 2 + 1; }
      __device__ int mirror(int j) const { return (azimuth_count - j) % azimuth_count; }
    };

    // The calibration's per-polarization setup, from the band's validity boxes.
    struct CalibrationSetup {
      Band band;
      int mean_model[kPolCount];        // the physics model of each polarization's mean
      double edge_wind_mps[kPolCount];  // U10 clamped to the wind box
      double incidence_low_deg[kPolCount];
      double incidence_high_deg[kPolCount];
      int low_node[kPolCount];  // the incidence nodes at the box edges
      int high_node[kPolCount];
    };

    // The clean spectrum of one physics model: its wind, the shared transition table and the
    // model's row of the breaking-source integrals [model][node].
    __device__ CleanSpectrum model_spectrum(const SurfaceParameters& surface,
                                            sea_surface::KhccTransitionTable transition,
                                            const double* source_integrals,
                                            int model) {
      return {{surface.friction_velocity_mps, surface.roughness_length_m},
              transition,
              {source_integrals + model * sea_surface::kKhccSourceNodeCount}};
    }

    // The table behind B_K's f, in the order of sea_surface::build_khcc_transition_table.
    __global__ void transition_kernel(double* cumulative, double* density) {
      constexpr int kPanels = sea_surface::kKhccTransitionPanels;
      const double width = sea_surface::kTransitionNormalizationX / kPanels;
      for (int panel = threadIdx.x; panel <= kPanels; panel += blockDim.x) {
        density[panel] = sea_surface::khcc_transition_density(panel * width);
        if (panel < kPanels) {
          cumulative[panel + 1] = transition_panel_integral(panel * width, (panel + 1) * width);
        }
      }
      __syncthreads();
      if (threadIdx.x != 0) return;
      cumulative[0] = 0.0;
      for (int panel = 1; panel <= kPanels; ++panel) {
        cumulative[panel] += cumulative[panel - 1];
      }
    }

    // The sign changes of beta_nu(k) along the wind (at most root_cap), their parasitic images
    // and the ends of the breaking source's k_m, with the spectrum's wind.
    __device__ ModelWind scan_growth(const sea_surface::KhccSpectrum& spectrum, int root_cap) {
      double roots[kMaxDampedRoots];
      int root_count = 0;
      const double step = kRootScanDecades * log(10.0) / kRootScanIntervals;
      double previous_k = kRootScanLow_rad_m;
      bool previous_positive = spectrum.growth(previous_k) > 0.0;
      for (int interval = 1; interval <= kRootScanIntervals && root_count < root_cap; ++interval) {
        const double k = kRootScanLow_rad_m * exp(interval * step);
        const bool positive = spectrum.growth(k) > 0.0;
        if (positive != previous_positive) {
          double low = previous_k;
          double high = k;
          for (int iteration = 0; iteration < kBisectionSteps; ++iteration) {
            const double middle = sqrt(low * high);
            if ((spectrum.growth(middle) > 0.0) == previous_positive) {
              low = middle;
            } else {
              high = middle;
            }
          }
          roots[root_count++] = sqrt(low * high);
        }
        previous_k = k;
        previous_positive = positive;
      }

      ModelWind result{};
      result.wind = spectrum.wind;
      result.root_count = root_count;
      const double k_gamma = sea_surface::khcc_capillary_wavenumber_rad_m();
      for (int root = 0; root < root_count; ++root) {
        result.roots_rad_m[root] = roots[root];
        result.breakpoints_rad_m[result.breakpoint_count++] = roots[root];
        result.breakpoints_rad_m[result.breakpoint_count++] = k_gamma * k_gamma / roots[root];
      }
      const double source_high =
          sea_surface::kSpectralBreakingWavenumber_rad_m / sea_surface::kBreakingSourceRatio;
      result.breakpoints_rad_m[result.breakpoint_count++] = kBreakingLowerRatio * source_high;
      result.breakpoints_rad_m[result.breakpoint_count++] = source_high;
      sort_ascending(result.breakpoints_rad_m, result.breakpoint_count);
      return result;
    }

    // One thread per model: u* and z0, then the sign changes of beta_nu(k).
    __global__ void wind_kernel(ModelWinds winds, ModelWind* out) {
      const int model = threadIdx.x;
      if (model >= kModelCount) return;
      sea_surface::KhccSpectrum spectrum{};
      spectrum.wind = sea_surface::khcc_wind(winds.speed_mps[model]);
      out[model] = scan_growth(spectrum, kMaxGrowthRoots);
    }

    // One thread per film state: the damped growth's sign changes at the patch model's wind.
    __global__ void film_wind_kernel(const double* moduli,
                                     int count,
                                     const SurfaceParameters* clean,
                                     ModelWind* out) {
      const int state = blockIdx.x * blockDim.x + threadIdx.x;
      if (state >= count) return;
      const sea_surface::KhccSpectrum spectrum{
          {clean->friction_velocity_mps, clean->roughness_length_m},
          {},
          moduli[state]};
      out[state] = scan_growth(spectrum, kMaxDampedRoots);
    }

    // One thread per (node, model) of the breaking-source grid, nodes [node_begin, node_end): the
    // integrand of J (sea_surface::khcc_source_integrand). Above 10 k_lo a node's source takes J
    // at the node kKhccSourceStepsPerDecade lower, already integrated, so the grid is marched up
    // in two passes.
    __global__ void source_integrand_kernel(const ModelWind* winds,
                                            sea_surface::KhccTransitionTable transition,
                                            int node_begin,
                                            int node_end,
                                            const double* integrals,
                                            double* integrands) {
      const int node = node_begin + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
      const int model = blockIdx.y;
      if (node >= node_end) return;
      const sea_surface::KhccSpectrum spectrum{winds[model].wind, transition, 0.0, {}};
      const int row = model * sea_surface::kKhccSourceNodeCount;
      integrands[row + node] = sea_surface::khcc_source_integrand(spectrum, node, integrals + row);
    }

    // One thread per model: the cumulative trapezoid J over nodes [node_begin, node_end), in
    // order, continuing from node_begin - 1.
    __global__ void source_cumulative_kernel(int node_begin,
                                             int node_end,
                                             const double* integrands,
                                             double* integrals) {
      const int model = threadIdx.x;
      if (model >= kModelCount) return;
      const double half_step = 0.5 * sea_surface::khcc_source_grid_log_step();
      const double* integrand = integrands + model * sea_surface::kKhccSourceNodeCount;
      double* integral = integrals + model * sea_surface::kKhccSourceNodeCount;
      for (int node = node_begin; node < node_end; ++node) {
        integral[node] =
            node == 0 ? 0.0
                      : integral[node - 1] + half_step * (integrand[node - 1] + integrand[node]);
      }
    }

    // One block per (task, model). Slope variances are int int B (cos^2, sin^2) dphi d ln k
    // (KHCC eqs. 36-37); the breaking-crest length is Lambda dk = (1/2) (B / alpha)^(n + 1) d ln k
    // (eq. 57), with its first moment in cos(phi).
    // moduli: the film modulus of each model (blockIdx.y), or null for clean models;
    // source_integrals: each clean model's row of J, or for film states the one row they share.
    __global__ void statistics_kernel(StatisticsRanges ranges,
                                      const ModelWind* winds,
                                      const double* moduli,
                                      sea_surface::KhccTransitionTable transition,
                                      const double* source_integrals,
                                      double* sums) {
      __shared__ double first_partial[kThreadsPerBlock];
      __shared__ double second_partial[kThreadsPerBlock];
      __shared__ double edges[kMaxBreakpoints + 2];
      __shared__ int first_panel[kMaxBreakpoints + 2];
      __shared__ int segment_count;

      const int task = blockIdx.x;
      const int model = blockIdx.y;
      const ModelWind& wind = winds[model];
      const double low = log(ranges.low_rad_m[task]);
      const double high = log(ranges.high_rad_m[task]);
      if (threadIdx.x == 0) {
        int count = 0;
        edges[count++] = low;
        for (int point = 0; point < wind.breakpoint_count; ++point) {
          const double split = log(wind.breakpoints_rad_m[point]);
          if (split > low && split < high) edges[count++] = split;
        }
        edges[count] = high;
        int panels = 0;
        for (int segment = 0; segment < count; ++segment) {
          first_panel[segment] = panels;
          const double length = edges[segment + 1] - edges[segment];
          panels += length > 0.0 ? max(1, static_cast<int>(ceil(length / kLogPanelWidth))) : 0;
        }
        first_panel[count] = panels;
        segment_count = count;
      }
      __syncthreads();

      const sea_surface::KhccSpectrum spectrum{
          wind.wind,
          transition,
          moduli != nullptr ? moduli[model] : 0.0,
          {source_integrals + (moduli != nullptr ? 0 : model * sea_surface::kKhccSourceNodeCount)}};
      const double angle_step = kTwoPi / kAngleNodes;
      const int items = first_panel[segment_count] * 8;
      double first = 0.0;
      double second = 0.0;
      for (int item = threadIdx.x; item < items; item += blockDim.x) {
        const int panel = item / 8;
        const int node = item % 8;
        int segment = 0;
        while (first_panel[segment + 1] <= panel) ++segment;
        const int panels = first_panel[segment + 1] - first_panel[segment];
        const double width = (edges[segment + 1] - edges[segment]) / panels;
        const double u = edges[segment] + (panel - first_panel[segment] + 0.5) * width +
                         0.5 * width * kGaussNodes[node];
        const double weight = 0.5 * width * kGaussWeights[node] * angle_step;
        const sea_surface::KhccWaveState wave = spectrum.wave(exp(u));
        for (int angle = 0; angle < kAngleNodes; ++angle) {
          const double phi = -curf::kPi + (angle + 0.5) * angle_step;
          const double saturation = sea_surface::KhccSpectrum::saturation(wave, phi);
          if (task == kTaskBreaking) {
            const double length =
                0.5 * pow(saturation / wave.alpha, 1.0 / wave.inverse_exponent + 1.0);
            first += weight * length;
            second += weight * length * cos(phi);
          } else {
            const double c = cos(phi);
            const double s = sin(phi);
            first += weight * saturation * c * c;
            second += weight * saturation * s * s;
          }
        }
      }

      first_partial[threadIdx.x] = first;
      second_partial[threadIdx.x] = second;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
          first_partial[threadIdx.x] += first_partial[threadIdx.x + stride];
          second_partial[threadIdx.x] += second_partial[threadIdx.x + stride];
        }
        __syncthreads();
      }
      if (threadIdx.x == 0) {
        double* out = sums + (model * kStatisticsTaskCount + task) * 2;
        out[0] = first_partial[0];
        out[1] = second_partial[0];
      }
    }

    // The sign changes of beta_nu inside the Bragg band, k_r / 4 < k_B = 2 k_r s < 2 k_r, as s.
    __device__ void bragg_band_crossings(const ModelWind& wind,
                                         double radar_wavenumber_rad_m,
                                         SurfaceParameters& result) {
      result.growth_crossing_count = 0;
      for (int root = 0; root < wind.root_count; ++root) {
        const double sine = wind.roots_rad_m[root] / (2.0 * radar_wavenumber_rad_m);
        if (sine > kBraggCutoffSine && sine < 1.0) {
          result.growth_crossing_sine[result.growth_crossing_count++] = sine;
        }
      }
      for (int c = result.growth_crossing_count; c < kMaxGrowthCrossings; ++c) {
        result.growth_crossing_sine[c] = 0.0;
      }
    }

    // q_T = c_q int int Lambda (eq. 56) of one model, from the statistics sums.
    __device__ double unscaled_breaking_fraction(const double* sums, int model) {
      return kBreakingCq * sums[(model * kStatisticsTaskCount + kTaskBreaking) * 2];
    }

    // One thread per model. The tilt band is the sea's moments plus B_K's over
    // [join_k, k_r / 4): the patch tables take the sea over [cut_k, join_k), the calibration's
    // mean over [0, join_k). The breaking fraction q = K q_T is set by breaking_level_kernel.
    __global__ void finish_kernel(const double* sums,
                                  const ModelWind* winds,
                                  const double* intermediate_moments,
                                  const double* resolved_moments,
                                  double radar_wavenumber_rad_m,
                                  SurfaceParameters* parameters) {
      const int model = threadIdx.x;
      if (model >= kModelCount) return;
      const double* tilt = sums + (model * kStatisticsTaskCount + kTaskTiltSlopes) * 2;
      const double* breaking = sums + (model * kStatisticsTaskCount + kTaskBreaking) * 2;
      double sea_up = intermediate_moments[0];
      double sea_cross = intermediate_moments[1];
      if (model != kPatchModel) {
        sea_up += resolved_moments[0];
        sea_cross += resolved_moments[1];
      }

      SurfaceParameters result{};
      bragg_band_crossings(winds[model], radar_wavenumber_rad_m, result);
      result.tilt_up_slope_variance = sea_up + tilt[0];
      result.tilt_cross_slope_variance = sea_cross + tilt[1];
      result.breaker_mean_cos = breaking[0] > 0.0 ? breaking[1] / breaking[0] : 0.0;
      result.friction_velocity_mps = winds[model].wind.friction_mps;
      result.roughness_length_m = winds[model].wind.roughness_m;
      parameters[model] = result;
    }

    // One thread per film state: the patch model's parameters with the tilt variances,
    // q = K q_T and <cos> of the damped spectrum (the patch model's forms, with the clean sea's
    // breaking level K); the rest are clean.
    __global__ void film_finish_kernel(const double* sums,
                                       int count,
                                       const double* intermediate_moments,
                                       const double* breaking_scale,
                                       const SurfaceParameters* clean,
                                       SurfaceParameters* parameters) {
      const int state = blockIdx.x * blockDim.x + threadIdx.x;
      if (state >= count) return;
      const double* tilt = sums + (state * kStatisticsTaskCount + kTaskTiltSlopes) * 2;
      const double* breaking = sums + (state * kStatisticsTaskCount + kTaskBreaking) * 2;
      SurfaceParameters result = *clean;
      result.tilt_up_slope_variance = intermediate_moments[0] + tilt[0];
      result.tilt_cross_slope_variance = intermediate_moments[1] + tilt[1];
      result.breaking_fraction = *breaking_scale * (kBreakingCq * breaking[0]);
      result.breaker_mean_cos = breaking[0] > 0.0 ? breaking[1] / breaking[0] : 0.0;
      parameters[state] = result;
    }

    // The film states of the final axis, in node order.
    struct NodeStates {
      int count;
      int state[kElasticityNodeCap];
    };

    __global__ void gather_nodes_kernel(NodeStates nodes,
                                        const SurfaceParameters* states,
                                        SurfaceParameters* parameters) {
      const int node = threadIdx.x;
      if (node < nodes.count) parameters[node] = states[nodes.state[node]];
    }

    // The adaptive axis's probes: HH and VV at 4 incidences and 3 looks.
    constexpr int kProbeIncidenceCount = 4;
    constexpr int kProbeLookCount = 3;
    constexpr int kProbeLooks = kProbeIncidenceCount * kProbeLookCount;

    // One probe modulus inside an axis interval [low, high] of film states.
    struct AxisProbe {
      double low_modulus;
      double high_modulus;
      int low_state;
      int high_state;
      int exact_state;  // the film state at the probe's modulus
      float modulus;
    };

    // One thread per (probe, look): the per-patch physics composite (summed as
    // toward + away + specular + breaking) of HH and VV with the parameters interpolated on the
    // interval, then with the probe's own, as the lookups give them: totals[4 index + {0, 1}]
    // interpolated HH, VV and [4 index + {2, 3}] exact.
    __global__ void axis_probe_kernel(TableView view,
                                      const SurfaceParameters* states,
                                      const AxisProbe* probes,
                                      int count,
                                      double* totals) {
      const int index = blockIdx.x * blockDim.x + threadIdx.x;
      if (index >= count * kProbeLooks) return;
      const AxisProbe probe = probes[index / kProbeLooks];
      const int look = index % kProbeLooks;
      const double incidence_deg[kProbeIncidenceCount] = {20.0, 30.0, 45.0, 60.0};
      const double look_azimuth[kProbeLookCount] = {0.0, 0.5 * curf::kPi, curf::kPi};
      const float incidence =
          static_cast<float>(incidence_deg[look / kProbeLookCount] * curf::kPi / 180.0);
      const float azimuth = static_cast<float>(look_azimuth[look % kProbeLookCount]);
      const PatchSurface patch{probe.modulus, 0.0f, 0.0f};
      const SurfaceParameters& clean = view.parameters[0];
      const SurfaceParameters interpolated = table_detail::interpolate_parameters(
          clean,
          states[probe.low_state],
          states[probe.high_state],
          table_detail::elasticity_weight(probe.low_modulus, probe.high_modulus, probe.modulus));
      const SurfaceParameters* surfaces[2] = {&interpolated, &states[probe.exact_state]};
      const float table_incidence = table_detail::table_incidence_rad(incidence);
      for (int which = 0; which < 2; ++which) {
        for (int pol = 0; pol < kPolCount; ++pol) {
          double total = 0.0;
          for (int component = 0; component < kComponentCount; ++component) {
            const float value = table_detail::patch_component(view,
                                                              *surfaces[which],
                                                              patch,
                                                              table_incidence,
                                                              azimuth,
                                                              static_cast<Pol>(pol),
                                                              static_cast<Component>(component));
            total = component == 0 ? static_cast<double>(value) : total + value;
          }
          totals[4 * index + 2 * which + pol] = total;
        }
      }
    }

    // rate = 1/T = omega ((n + 1)(B / alpha)^n - beta_nu), eq. (13) linearized in B with its
    // sources held fixed, = omega (n beta_nu + (n + 1)(I_sw + I_pc) / B) > 0; forcing =
    // m_N = d ln N / d ln k with N = omega k^-5 B (eq. 39 along the long wave). Both 0 where
    // B = 0: there is no wave to modulate.
    __device__ ModulationCoefficients relaxation(const CleanSpectrum& spectrum,
                                                 double radar_wavenumber_rad_m,
                                                 double incidence_rad,
                                                 double phi) {
      const double sine = sin(incidence_rad);
      if (sine < kBraggCutoffSine || incidence_rad >= 0.5 * curf::kPi) return {0.0f, 0.0f};
      const double k = 2.0 * radar_wavenumber_rad_m * sine;
      const sea_surface::KhccWaveState center = spectrum.wave(k);
      const double saturation = sea_surface::KhccSpectrum::saturation(center, phi);
      const double growth = center.growth * sea_surface::khcc_directional_spreading(phi);
      const double upper =
          sea_surface::KhccSpectrum::saturation(spectrum.wave(k * exp(kRelaxationLogStep)), phi);
      const double lower =
          sea_surface::KhccSpectrum::saturation(spectrum.wave(k * exp(-kRelaxationLogStep)), phi);
      if (!(saturation > 0.0) || !(upper > 0.0) || !(lower > 0.0)) return {0.0f, 0.0f};

      const double gravity_term = curf::kStandardGravity * k;
      const double tension_term = sea_surface::kSurfaceTensionPerDensity_m3_s2 * k * k * k;
      const double log_omega_slope =
          0.5 * (gravity_term + 3.0 * tension_term) / (gravity_term + tension_term);
      const double exponent = 1.0 / center.inverse_exponent;
      const double rate = sea_surface::capillary_gravity_frequency_rad_s(k) *
                          ((exponent + 1.0) * pow(saturation / center.alpha, exponent) - growth);
      const double forcing =
          log_omega_slope - 5.0 + (log(upper) - log(lower)) / (2.0 * kRelaxationLogStep);
      return {static_cast<float>(rate), static_cast<float>(forcing)};
    }

    // The FP64 forms of table_detail::specular and table_detail::breaker.
    __device__ double specular_term(const SurfaceParameters& surface,
                                    double incidence_rad,
                                    double azimuth_rad) {
      const LookCovariance covariance = look_covariance(surface.tilt_up_slope_variance,
                                                        surface.tilt_cross_slope_variance,
                                                        azimuth_rad);
      const double determinant = covariance.xx * covariance.yy - covariance.xy * covariance.xy;
      if (!(determinant > 0.0)) return 0.0;
      const double cosine = cos(incidence_rad);
      const double tangent = tan(incidence_rad);
      return kSpecularReflectivity / (cosine * cosine * cosine * cosine) /
             (2.0 * sqrt(determinant)) *
             exp(-tangent * tangent * covariance.yy / (2.0 * determinant));
    }

    __device__ double breaker_term(const SurfaceParameters& surface,
                                   double incidence_rad,
                                   double azimuth_rad) {
      const double c = cos(incidence_rad);
      const double t = tan(incidence_rad);
      const double sec2 = 1.0 / (c * c);
      const double facets = sec2 * sec2 * exp(-t * t / kBreakerSlopeVariance);
      const double zone = (facets + kBreakerSideReflection) / kBreakerSlopeVariance;
      const double slope = facets * (4.0 * t - 2.0 * t * sec2 / kBreakerSlopeVariance) /
                           kBreakerSlopeVariance / zone;
      return zone * (1.0 + slope * kBreakerTilt_rad * surface.breaker_mean_cos * cos(azimuth_rad));
    }

    // One thread per (azimuth 0 .. pi, incidence) node of the patch tables: the Bragg sections
    // [direction][pol] before (1 - q) and the relaxation coefficients per direction. Direction 0
    // is toward the radar, B(k_B, phi_h + pi), and 1 away, B(k_B, phi_h).
    __global__ void patch_kernel(NodeGrid grid,
                                 sea_surface::KhccTransitionTable transition,
                                 const double* source_integrals,
                                 const SurfaceParameters* parameters,
                                 float* bragg,
                                 float* relaxation_rate,
                                 float* forcing) {
      const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= static_cast<long long>(grid.half_azimuth_count()) * grid.incidence_count) return;
      const int j = static_cast<int>(index / grid.incidence_count);
      const int i = static_cast<int>(index % grid.incidence_count);
      const long long plane = grid.plane();
      const long long nodes[2] = {
          static_cast<long long>(j) * grid.incidence_count + i,
          static_cast<long long>(grid.mirror(j)) * grid.incidence_count + i};

      const SurfaceParameters surface = parameters[kPatchModel];
      const CleanSpectrum spectrum =
          model_spectrum(surface, transition, source_integrals, kPatchModel);
      const double theta = grid.incidence_rad(i);
      const double phi_h = grid.azimuth_rad(j);
      const LookCovariance covariance =
          look_covariance(surface.tilt_up_slope_variance, surface.tilt_cross_slope_variance, phi_h);
      const BraggSections sections = tilt_averaged_bragg(spectrum,
                                                         grid.radar_wavenumber_rad_m,
                                                         theta,
                                                         phi_h,
                                                         covariance,
                                                         surface);

      for (int direction = 0; direction < kBraggDirectionCount; ++direction) {
        const ModulationCoefficients coefficients =
            relaxation(spectrum,
                       grid.radar_wavenumber_rad_m,
                       theta,
                       direction == 0 ? phi_h + curf::kPi : phi_h);
        for (const long long node : nodes) {
          for (int pol = 0; pol < kPolCount; ++pol) {
            bragg[(direction * kPolCount + pol) * plane + node] =
                static_cast<float>(sections.values[pol][direction]);
          }
          relaxation_rate[direction * plane + node] = coefficients.rate_per_s;
          forcing[direction * plane + node] = coefficients.forcing;
        }
      }
    }

    // One thread per (azimuth 0 .. pi, incidence) node with incidence nodes
    // [incidence_begin, incidence_end): the physics mean of the given model over the full tilt
    // band before q, Bragg + specular (the polarized part X = (Bragg + specular) (1 - q)) and
    // sigma_wb (the breaking term W = sigma_wb q), for polarizations [pol_begin, pol_end). With
    // polarized_ratio set, also the model's polarized ratio p = X_HH / X_VV, in which (1 - q)
    // cancels.
    __global__ void mean_kernel(NodeGrid grid,
                                int incidence_begin,
                                int incidence_end,
                                sea_surface::KhccTransitionTable transition,
                                const double* source_integrals,
                                const SurfaceParameters* parameters,
                                int model,
                                int pol_begin,
                                int pol_end,
                                double* polarized,
                                double* breaker,
                                double* polarized_ratio) {
      const int span = incidence_end - incidence_begin;
      const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= static_cast<long long>(grid.half_azimuth_count()) * span) return;
      const int j = static_cast<int>(index / span);
      const int i = incidence_begin + static_cast<int>(index % span);
      const long long plane = grid.plane();
      const long long nodes[2] = {
          static_cast<long long>(j) * grid.incidence_count + i,
          static_cast<long long>(grid.mirror(j)) * grid.incidence_count + i};

      const SurfaceParameters surface = parameters[model];
      const CleanSpectrum spectrum = model_spectrum(surface, transition, source_integrals, model);
      const double theta = grid.incidence_rad(i);
      const double phi_h = grid.azimuth_rad(j);
      const LookCovariance covariance =
          look_covariance(surface.tilt_up_slope_variance, surface.tilt_cross_slope_variance, phi_h);
      const BraggSections sections = tilt_averaged_bragg(spectrum,
                                                         grid.radar_wavenumber_rad_m,
                                                         theta,
                                                         phi_h,
                                                         covariance,
                                                         surface);
      const double specular = specular_term(surface, theta, phi_h);
      const double breaking = breaker_term(surface, theta, phi_h);

      double parts[kPolCount];
      for (int pol = 0; pol < kPolCount; ++pol)
        parts[pol] = sections.values[pol][0] + sections.values[pol][1] + specular;
      for (const long long node : nodes) {
        for (int pol = pol_begin; pol < pol_end; ++pol) {
          polarized[pol * plane + node] = parts[pol];
          breaker[pol * plane + node] = breaking;
        }
        if (polarized_ratio != nullptr) {
          polarized_ratio[node] =
              parts[static_cast<int>(Pol::hh)] / parts[static_cast<int>(Pol::vv)];
        }
      }
    }

    // One block: the breaking level K of the sea state at C band, then q = K q_T in every C model.
    // From the dual co-polarized decomposition of the empirical mean (Kudryavtsev et al. 2013;
    // Hansen et al. 2016 eq. 8), NP = E_VV - (E_VV - E_HH) / (1 - p) with p = X_HH / X_VV of
    // the unscaled HH mean model, K matches the mean modeled breaking share of VV to the derived
    // one:
    //   K = max(<NP / E_VV> / <sigma_wb q_T / E_VV>, 0),
    // <.> the uniform mean over the HH validity box in incidence and all azimuths, everything at
    // U_K = U10 clamped to the HH wind box (the HH mean model's wind). Nodes with NP < 0 stay in
    // the mean. Trapezoid over the table nodes in incidence and over azimuth 0 .. pi (both means
    // are even in phi_h).
    __global__ void breaking_level_kernel(NodeGrid grid,
                                          CalibrationSetup setup,
                                          const double* polarized_ratio,
                                          const double* breaker,
                                          const double* sums,
                                          SurfaceParameters* parameters,
                                          double* breaking_scale) {
      __shared__ double derived_partial[kThreadsPerBlock];
      __shared__ double modeled_partial[kThreadsPerBlock];
      const int hh = static_cast<int>(Pol::hh);
      const int low = setup.low_node[hh];
      const int high = setup.high_node[hh];
      const int last_azimuth = grid.azimuth_count / 2;
      const int incidences = high - low + 1;
      const int items = incidences * (last_azimuth + 1);
      const double level_wind = setup.edge_wind_mps[hh];
      const double step_deg = kMaxIncidence_deg / (grid.incidence_count - 1);
      const double* hh_breaker = breaker + hh * grid.plane();

      double derived = 0.0;
      double modeled = 0.0;
      for (int item = threadIdx.x; item < items; item += blockDim.x) {
        const int j = item / incidences;
        const int i = low + item % incidences;
        const double weight =
            (i == low || i == high ? 0.5 : 1.0) * (j == 0 || j == last_azimuth ? 0.5 : 1.0);
        const long long node = static_cast<long long>(j) * grid.incidence_count + i;
        const double incidence_deg = i * step_deg;
        const double phi_h = grid.azimuth_rad(j);
        const double vv = empirical_sigma0(setup.band, false, level_wind, incidence_deg, phi_h);
        const double hh_mean = empirical_sigma0(setup.band, true, level_wind, incidence_deg, phi_h);
        const double non_polarized = vv - (vv - hh_mean) / (1.0 - polarized_ratio[node]);
        derived += weight * non_polarized / vv;
        modeled += weight * hh_breaker[node] / vv;
      }

      derived_partial[threadIdx.x] = derived;
      modeled_partial[threadIdx.x] = modeled;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
          derived_partial[threadIdx.x] += derived_partial[threadIdx.x + stride];
          modeled_partial[threadIdx.x] += modeled_partial[threadIdx.x + stride];
        }
        __syncthreads();
      }
      if (threadIdx.x != 0) return;
      const double unscaled_share =
          modeled_partial[0] * unscaled_breaking_fraction(sums, setup.mean_model[hh]);
      const double ratio = derived_partial[0] / unscaled_share;
      const double scale = unscaled_share > 0.0 && ratio > 0.0 ? ratio : 0.0;
      *breaking_scale = scale;
      for (int model = 0; model < kModelCount; ++model)
        parameters[model].breaking_fraction = scale * unscaled_breaking_fraction(sums, model);
    }

    // One thread: the X-band breaking level, C band's K (carried_scale), and q = K q_T in every
    // X model with X's own q_T (k_wb = min(0.1 k_r, 2 pi / 0.15)).
    __global__ void carried_level_kernel(const double* carried_scale,
                                         const double* sums,
                                         SurfaceParameters* parameters,
                                         double* breaking_scale) {
      const double scale = *carried_scale;
      *breaking_scale = scale;
      for (int model = 0; model < kModelCount; ++model)
        parameters[model].breaking_fraction = scale * unscaled_breaking_fraction(sums, model);
    }

    // A node's calibration terms, per polarization: the uniform ratio G and the polarized part X
    // and breaking term W of the physics mean M = X + W. With E the empirical sigma0, both at the
    // polarization's clamped wind (q = K q_T there):
    //   G = exp(w ln[E/M](theta_c)), w = table_detail::blend_weight(theta, theta_lo), theta_c
    //   = theta clamped to the box; X and W at the node's own incidence.
    // With vv_calibrates_both (X band, which has no empirical HH) HH takes G_VV.
    struct NodeTerms {
      double ratio[kPolCount];
      double polarized[kPolCount];
      double breaking[kPolCount];
    };

    template <bool vv_calibrates_both>
    __device__ NodeTerms node_terms(const NodeGrid& grid,
                                    const CalibrationSetup& setup,
                                    const SurfaceParameters* parameters,
                                    const double* polarized,
                                    const double* breaker,
                                    int j,
                                    int i) {
      const int vv = static_cast<int>(Pol::vv);
      const long long plane = grid.plane();
      const double step_deg = kMaxIncidence_deg / (grid.incidence_count - 1);
      const double theta = grid.incidence_rad(i);

      NodeTerms terms;
      for (int pol = 0; pol < kPolCount; ++pol) {
        const double q = parameters[setup.mean_model[pol]].breaking_fraction;
        const long long row = pol * plane + static_cast<long long>(j) * grid.incidence_count;
        terms.polarized[pol] = polarized[row + i] * (1.0 - q);
        terms.breaking[pol] = breaker[row + i] * q;
        if (vv_calibrates_both && pol != vv) continue;

        const int clamped_node = min(max(i, setup.low_node[pol]), setup.high_node[pol]);
        const double clamped_deg =
            fmin(fmax(i * step_deg, setup.incidence_low_deg[pol]), setup.incidence_high_deg[pol]);
        const double empirical = empirical_sigma0(setup.band,
                                                  pol == static_cast<int>(Pol::hh),
                                                  setup.edge_wind_mps[pol],
                                                  clamped_deg,
                                                  grid.azimuth_rad(j));
        const double clamped_mean =
            polarized[row + clamped_node] * (1.0 - q) + breaker[row + clamped_node] * q;
        const double weight = table_detail::blend_weight(theta, setup.incidence_low_deg[pol]);
        terms.ratio[pol] = weight == 0.0 ? 1.0 : exp(weight * log(empirical / clamped_mean));
      }
      if (vv_calibrates_both) terms.ratio[static_cast<int>(Pol::hh)] = terms.ratio[vv];
      return terms;
    }

    // The calibration's output planes.
    struct CalibrationPlanes {
      float* uniform_ratio;
      float* polarized_share;
      float* mean_ratio;
      float* polarized_factor;
      float* breaking_factor;
      std::uint8_t* fallback;
    };

    // The lookup's split inputs at a node: G_p, x_p = X_p / M_p and r = M_HH / M_VV.
    __device__ void store_terms(float* uniform_ratio,
                                float* polarized_share,
                                float* mean_ratio,
                                long long plane,
                                long long node,
                                const NodeTerms& terms) {
      double mean[kPolCount];
      for (int pol = 0; pol < kPolCount; ++pol) {
        mean[pol] = terms.polarized[pol] + terms.breaking[pol];
        const long long index = pol * plane + node;
        uniform_ratio[index] = static_cast<float>(terms.ratio[pol]);
        polarized_share[index] = static_cast<float>(terms.polarized[pol] / mean[pol]);
      }
      mean_ratio[node] =
          static_cast<float>(mean[static_cast<int>(Pol::hh)] / mean[static_cast<int>(Pol::vv)]);
    }

    __device__ void store_calibration(const CalibrationPlanes& out,
                                      long long plane,
                                      long long node,
                                      const NodeTerms& terms,
                                      const table_detail::CalibrationSplit& split) {
      store_terms(out.uniform_ratio, out.polarized_share, out.mean_ratio, plane, node, terms);
      for (int pol = 0; pol < kPolCount; ++pol) {
        const long long index = pol * plane + node;
        out.polarized_factor[index] = static_cast<float>(split.polarized[pol]);
        out.breaking_factor[index] = static_cast<float>(split.breaking[pol]);
        out.fallback[index] = split.fallback ? 1 : 0;
      }
    }

    // One thread per (azimuth, incidence) node of a C-band build, both polarizations: the
    // node_terms and table_detail::split_calibration of both polarizations' G, X and W at the
    // node's own incidence, with one fallback flag for both. T = G M is continuous across the
    // validity edges, the blend and the fallback contour.
    __global__ void calibration_kernel(NodeGrid grid,
                                       CalibrationSetup setup,
                                       const SurfaceParameters* parameters,
                                       const double* polarized,
                                       const double* breaker,
                                       CalibrationPlanes out) {
      const long long plane = grid.plane();
      const long long node = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (node >= plane) return;
      const int j = static_cast<int>(node / grid.incidence_count);
      const int i = static_cast<int>(node % grid.incidence_count);

      const NodeTerms terms = node_terms<false>(grid, setup, parameters, polarized, breaker, j, i);
      const table_detail::CalibrationSplit split =
          table_detail::split_calibration(terms.ratio, terms.polarized, terms.breaking);
      store_calibration(out, plane, node, terms, split);
    }

    // C band's calibration inputs in an X-band build: its setup at U10 held to C's HH wind box,
    // its models' parameters (q = K_C q_T) and its mean planes; and the planes of its split inputs
    // for the lookup (TableView::carried_uniform_ratio and the next two).
    struct CarriedCalibration {
      CalibrationSetup setup;
      const SurfaceParameters* parameters;
      const double* polarized;
      const double* breaker;
      float* uniform_ratio;
      float* polarized_share;
      float* mean_ratio;
    };

    // One thread per (azimuth, incidence) node of an X-band build, both polarizations. X's own
    // node_terms with q = K_C q_T and G_VV for both polarizations, and the carried factor
    //   b_X = b_C(theta_C, phi_h)^(w_C),  theta_C = theta clamped to C's HH box [18, 43] deg,
    // w_C = C's blend weight at theta (1 from 18 deg, 0 at and below 10 deg), b_C C's VV breaking
    // factor at U_C (NP / W where C decomposes, G_VV,C where C falls back).
    // table_detail::split_carried_calibration gives the factors. C's split inputs at theta_C are
    // stored for the lookup at every node, so the lookup holds them outside C's box too.
    __global__ void carried_calibration_kernel(NodeGrid grid,
                                               CalibrationSetup setup,
                                               const SurfaceParameters* parameters,
                                               const double* polarized,
                                               const double* breaker,
                                               CarriedCalibration carried,
                                               CalibrationPlanes out) {
      const long long plane = grid.plane();
      const long long node = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (node >= plane) return;
      const int j = static_cast<int>(node / grid.incidence_count);
      const int i = static_cast<int>(node % grid.incidence_count);
      const int hh = static_cast<int>(Pol::hh);
      const int vv = static_cast<int>(Pol::vv);

      const int carried_node = min(max(i, carried.setup.low_node[hh]), carried.setup.high_node[hh]);
      const NodeTerms carried_terms = node_terms<false>(grid,
                                                        carried.setup,
                                                        carried.parameters,
                                                        carried.polarized,
                                                        carried.breaker,
                                                        j,
                                                        carried_node);
      store_terms(carried.uniform_ratio,
                  carried.polarized_share,
                  carried.mean_ratio,
                  plane,
                  node,
                  carried_terms);
      const double factor = table_detail::blended_factor(
          table_detail::split_calibration(carried_terms.ratio,
                                          carried_terms.polarized,
                                          carried_terms.breaking)
              .breaking[vv],
          table_detail::blend_weight(grid.incidence_rad(i), carried.setup.incidence_low_deg[hh]));

      const NodeTerms terms = node_terms<true>(grid, setup, parameters, polarized, breaker, j, i);
      const table_detail::CalibrationSplit split =
          table_detail::split_carried_calibration(terms.ratio,
                                                  terms.polarized,
                                                  terms.breaking,
                                                  factor);
      store_calibration(out, plane, node, terms, split);
    }

    // One block: the number of fallback nodes, summed in a fixed order.
    __global__ void fallback_count_kernel(const std::uint8_t* fallback,
                                          long long count,
                                          std::int64_t* total) {
      __shared__ long long partial[kThreadsPerBlock];
      long long sum = 0;
      for (long long index = threadIdx.x; index < count; index += blockDim.x)
        sum += fallback[index];
      partial[threadIdx.x] = sum;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
      }
      if (threadIdx.x == 0) *total = partial[0];
    }

    // The physics components at the nodes through the device lookup, in HostTables order.
    __global__ void node_kernel(TableView view, float* sigma0_nodes) {
      const long long plane = static_cast<long long>(view.incidence_count) * view.azimuth_count;
      const long long node = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (node >= plane) return;
      const int azimuth = static_cast<int>(node / view.incidence_count);
      const int incidence = static_cast<int>(node % view.incidence_count);
      const float theta =
          static_cast<float>(incidence * (kMaxIncidence_rad / (view.incidence_count - 1)));
      const float phi = static_cast<float>(azimuth * (kTwoPi / view.azimuth_count));
      for (int pol = 0; pol < kPolCount; ++pol) {
        for (int component = 0; component < kComponentCount; ++component) {
          sigma0_nodes[(pol * kComponentCount + component) * plane + node] =
              sigma0(view, theta, phi, static_cast<Pol>(pol), static_cast<Component>(component));
        }
      }
    }

    bool positive_finite(double value) { return value > 0.0 && std::isfinite(value); }

    // Film states of an axis build: index 0 is the clean sea, then the nodes and probes in the
    // order they are computed. The adaptive axis starts with kElasticityStartNodes nodes, each
    // interval it ever evaluates (the first ones and two per split, at most
    // kElasticityNodeCap - 1 - kElasticityStartNodes splits) adds three probes.
    constexpr int kAxisSplitCap = kElasticityNodeCap - 1 - kElasticityStartNodes;
    constexpr int kFilmStateCap =
        1 + kElasticityStartNodes + 3 * (kElasticityStartNodes + 2 * kAxisSplitCap);
    // The probes of one round: three per interval evaluated, at most one per node interval and
    // two per split of the previous round.
    constexpr int kProbeCap = 3 * kElasticityNodeCap;
    constexpr int kProbeThreadsPerBlock = 64;

    // The elasticity buffers an axis mode needs: one node and no film states without an axis,
    // the given nodes with their film states, or the adaptive build's caps.
    struct AxisCapacity {
      std::size_t nodes;
      std::size_t film_states;
      std::size_t probes;
    };

    AxisCapacity axis_capacity(const Sigma0Inputs& inputs) {
      switch (inputs.elasticity_axis) {
        case ElasticityAxis::adaptive:
          return {kElasticityNodeCap, kFilmStateCap, kProbeCap};
        case ElasticityAxis::explicit_nodes: {
          const std::size_t count = static_cast<std::size_t>(inputs.elasticity_node_count);
          return {count, count, 0};
        }
        default:
          return {1, 0, 0};
      }
    }

    // Byte offsets into the one device allocation of a build, each 256-byte aligned.
    struct Layout {
      std::size_t transition_cumulative = 0;
      std::size_t transition_density = 0;
      std::size_t source_integrands = 0;
      std::size_t source_integrals = 0;
      std::size_t winds = 0;
      std::size_t sums = 0;
      std::size_t parameters = 0;
      std::size_t bragg = 0;
      std::size_t relaxation_rate = 0;
      std::size_t forcing = 0;
      std::size_t mean_polarized = 0;
      std::size_t mean_breaker = 0;
      std::size_t level_ratio = 0;
      std::size_t breaking_scale = 0;
      std::size_t uniform_ratio = 0;
      std::size_t polarized_share = 0;
      std::size_t mean_ratio = 0;
      std::size_t polarized_factor = 0;
      std::size_t breaking_factor = 0;
      std::size_t fallback = 0;
      std::size_t fallback_count = 0;
      std::size_t sigma0_nodes = 0;
      std::size_t elasticity_nodes = 0;
      std::size_t elasticity_parameters = 0;
      std::size_t film_moduli = 0;
      std::size_t film_winds = 0;
      std::size_t film_sums = 0;
      std::size_t film_states = 0;
      std::size_t probes = 0;
      std::size_t probe_totals = 0;
      // C band's models and breaking level in an X-band build (empty at C band).
      std::size_t carried_source_integrands = 0;
      std::size_t carried_source_integrals = 0;
      std::size_t carried_winds = 0;
      std::size_t carried_sums = 0;
      std::size_t carried_parameters = 0;
      std::size_t carried_mean_polarized = 0;
      std::size_t carried_mean_breaker = 0;
      std::size_t carried_level_ratio = 0;
      std::size_t carried_breaking_scale = 0;
      std::size_t carried_uniform_ratio = 0;
      std::size_t carried_polarized_share = 0;
      std::size_t carried_mean_ratio = 0;
      std::size_t bytes = 0;

      // The elasticity buffers hold axis.nodes nodes, axis.film_states film states and
      // axis.probes probes (AxisCapacity); the carried buffers are reserved when carried is set.
      Layout(std::size_t plane, const AxisCapacity& axis, bool carried) {
        const auto reserve = [this](std::size_t size) {
          const std::size_t offset = bytes;
          bytes += (size + 255) / 256 * 256;
          return offset;
        };
        constexpr std::size_t kTableEntries = sea_surface::kKhccTransitionPanels + 1;
        transition_cumulative = reserve(sizeof(double) * kTableEntries);
        transition_density = reserve(sizeof(double) * kTableEntries);
        source_integrands =
            reserve(sizeof(double) * kModelCount * sea_surface::kKhccSourceNodeCount);
        source_integrals =
            reserve(sizeof(double) * kModelCount * sea_surface::kKhccSourceNodeCount);
        winds = reserve(sizeof(ModelWind) * kModelCount);
        sums = reserve(sizeof(double) * kStatisticsSumCount);
        parameters = reserve(sizeof(SurfaceParameters) * kModelCount);
        bragg = reserve(sizeof(float) * kBraggDirectionCount * kPolCount * plane);
        relaxation_rate = reserve(sizeof(float) * kBraggDirectionCount * plane);
        forcing = reserve(sizeof(float) * kBraggDirectionCount * plane);
        mean_polarized = reserve(sizeof(double) * kPolCount * plane);
        mean_breaker = reserve(sizeof(double) * kPolCount * plane);
        level_ratio = reserve(sizeof(double) * plane);
        breaking_scale = reserve(sizeof(double));
        uniform_ratio = reserve(sizeof(float) * kPolCount * plane);
        polarized_share = reserve(sizeof(float) * kPolCount * plane);
        mean_ratio = reserve(sizeof(float) * plane);
        polarized_factor = reserve(sizeof(float) * kPolCount * plane);
        breaking_factor = reserve(sizeof(float) * kPolCount * plane);
        fallback = reserve(sizeof(std::uint8_t) * kPolCount * plane);
        fallback_count = reserve(sizeof(std::int64_t));
        sigma0_nodes = reserve(sizeof(float) * kPolCount * kComponentCount * plane);
        elasticity_nodes = reserve(sizeof(double) * axis.nodes);
        elasticity_parameters = reserve(sizeof(SurfaceParameters) * axis.nodes);
        film_moduli = reserve(sizeof(double) * axis.film_states);
        film_winds = reserve(sizeof(ModelWind) * axis.film_states);
        film_sums = reserve(sizeof(double) * kStatisticsTaskCount * 2 * axis.film_states);
        film_states = reserve(sizeof(SurfaceParameters) * axis.film_states);
        probes = reserve(sizeof(AxisProbe) * axis.probes);
        probe_totals = reserve(sizeof(double) * 4 * kProbeLooks * axis.probes);
        const std::size_t models = carried ? kModelCount : 0;
        const std::size_t planes = carried ? plane : 0;
        carried_source_integrands =
            reserve(sizeof(double) * models * sea_surface::kKhccSourceNodeCount);
        carried_source_integrals =
            reserve(sizeof(double) * models * sea_surface::kKhccSourceNodeCount);
        carried_winds = reserve(sizeof(ModelWind) * models);
        carried_sums = reserve(sizeof(double) * kStatisticsTaskCount * 2 * models);
        carried_parameters = reserve(sizeof(SurfaceParameters) * models);
        carried_mean_polarized = reserve(sizeof(double) * kPolCount * planes);
        carried_mean_breaker = reserve(sizeof(double) * kPolCount * planes);
        carried_level_ratio = reserve(sizeof(double) * planes);
        carried_breaking_scale = reserve(carried ? sizeof(double) : 0);
        carried_uniform_ratio = reserve(sizeof(float) * kPolCount * planes);
        carried_polarized_share = reserve(sizeof(float) * kPolCount * planes);
        carried_mean_ratio = reserve(sizeof(float) * planes);
      }
    };

    // The device buffers of one band's physics models: the breaking source, winds, statistics,
    // parameters and the calibration's mean planes.
    struct ModelBuffers {
      double* source_integrands;
      double* source_integrals;
      ModelWind* winds;
      double* sums;
      SurfaceParameters* parameters;
      double* mean_polarized;
      double* mean_breaker;
      double* level_ratio;  // p of the HH mean model; null where no breaking level is taken from it
    };

    // The statistics' wavenumber ranges: the tilt band [join_k, k_r / 4) and the breaking range
    // [k_wb / 100, k_wb], k_wb = min(0.1 k_r, 2 pi / 0.15).
    StatisticsRanges statistics_ranges(double join_k_rad_m, double radar_wavenumber_rad_m) {
      const double breaking_limit = std::fmin(kBreakingRadarRatio * radar_wavenumber_rad_m,
                                              sea_surface::kSpectralBreakingWavenumber_rad_m);
      StatisticsRanges ranges{};
      ranges.low_rad_m[kTaskTiltSlopes] = join_k_rad_m;
      ranges.high_rad_m[kTaskTiltSlopes] = kTiltBandRatio * radar_wavenumber_rad_m;
      ranges.low_rad_m[kTaskBreaking] = kBreakingLowerRatio * breaking_limit;
      ranges.high_rad_m[kTaskBreaking] = breaking_limit;
      return ranges;
    }

    template <typename Pointer>
    Pointer* at(void* storage, std::size_t offset) {
      return reinterpret_cast<Pointer*>(static_cast<char*>(storage) + offset);
    }

    int block_count(long long threads, int per_block) {
      return static_cast<int>((threads + per_block - 1) / per_block);
    }

    // The incidence node at an angle; every validity edge is a node of the table grid.
    int incidence_node(double incidence_deg) {
      return static_cast<int>(
          std::lround(incidence_deg * (kIncidenceCount - 1) / kMaxIncidence_deg));
    }

    // The calibration setup at U10 = wind_speed_mps: E, M and W at U10 clamped to each
    // polarization's wind box (the winds of the two mean models), and E at the incidence clamped
    // to its incidence box; the breaking level takes the HH box. The two mean models are one
    // where their winds agree.
    CalibrationSetup calibration_setup(Band band, double wind_speed_mps, ModelWinds& winds) {
      CalibrationSetup setup{};
      setup.band = band;
      for (int pol = 0; pol < kPolCount; ++pol) {
        const ValidityBox box = validity_box(band, pol == static_cast<int>(Pol::hh));
        setup.edge_wind_mps[pol] = std::clamp(wind_speed_mps, box.wind_low_mps, box.wind_high_mps);
        setup.incidence_low_deg[pol] = box.incidence_low_deg;
        setup.incidence_high_deg[pol] = box.incidence_high_deg;
        setup.low_node[pol] = incidence_node(box.incidence_low_deg);
        setup.high_node[pol] = incidence_node(box.incidence_high_deg);
      }
      winds.speed_mps[kHhMeanModel] = setup.edge_wind_mps[static_cast<int>(Pol::hh)];
      winds.speed_mps[kVvMeanModel] = setup.edge_wind_mps[static_cast<int>(Pol::vv)];
      const bool shared_mean = winds.speed_mps[kHhMeanModel] == winds.speed_mps[kVvMeanModel];
      setup.mean_model[static_cast<int>(Pol::hh)] = kHhMeanModel;
      setup.mean_model[static_cast<int>(Pol::vv)] = shared_mean ? kHhMeanModel : kVvMeanModel;
      return setup;
    }

    Status check_axis_inputs(const Sigma0Inputs& inputs) {
      const bool nodes_given =
          inputs.elasticity_nodes_n_m != nullptr || inputs.elasticity_node_count != 0;
      switch (inputs.elasticity_axis) {
        case ElasticityAxis::none:
        case ElasticityAxis::adaptive:
          if (nodes_given)
            return invalid("sigma0 tables: elasticity nodes need ElasticityAxis::explicit_nodes");
          return success();
        case ElasticityAxis::explicit_nodes:
          break;
        default:
          return invalid("sigma0 tables: unknown elasticity axis");
      }
      const int count = inputs.elasticity_node_count;
      const double* nodes = inputs.elasticity_nodes_n_m;
      if (nodes == nullptr || count < 1 || count > kElasticityNodeCap)
        return invalid("sigma0 tables: explicit elasticity nodes need a pointer and 1 to 64 nodes");
      if (nodes[0] != 0.0) return invalid("sigma0 tables: the first elasticity node must be 0");
      for (int node = 1; node < count; ++node)
        if (!std::isfinite(nodes[node]) || !(nodes[node] > nodes[node - 1]))
          return invalid("sigma0 tables: elasticity nodes must be finite and strictly ascending");
      return success();
    }

    // The device buffers and fixed inputs of the elasticity axis build.
    struct AxisBuild {
      TableView view;  // the clean tables; parameters[0] is the clean sea
      StatisticsRanges ranges;
      const double* intermediate_moments;
      const double* breaking_scale;        // K of the clean sea
      double* nodes;                       // [kElasticityNodeCap]
      SurfaceParameters* node_parameters;  // [kElasticityNodeCap]
      double* film_moduli;                 // film state arrays, [kFilmStateCap]
      ModelWind* film_winds;
      double* film_sums;
      SurfaceParameters* film_states;
      AxisProbe* probes;  // [kProbeCap]
      double* probe_totals;
      cudaStream_t stream;
    };

    // The parameters of film states [first, first + count) at moduli[first ..] (host).
    Status compute_film_states(const AxisBuild& build,
                               const std::vector<double>& moduli,
                               int first,
                               int count) {
      if (count <= 0) return success();
      cudaError_t error = cudaMemcpyAsync(build.film_moduli + first,
                                          moduli.data() + first,
                                          sizeof(double) * count,
                                          cudaMemcpyHostToDevice,
                                          build.stream);
      if (error != cudaSuccess) return cuda_status(error);
      constexpr int kStateThreads = 64;
      film_wind_kernel<<<block_count(count, kStateThreads), kStateThreads, 0, build.stream>>>(
          build.film_moduli + first,
          count,
          build.view.parameters,
          build.film_winds + first);
      statistics_kernel<<<dim3(kStatisticsTaskCount, count), kThreadsPerBlock, 0, build.stream>>>(
          build.ranges,
          build.film_winds + first,
          build.film_moduli + first,
          build.view.transition,
          build.view.breaking_source.integral,
          build.film_sums + kStatisticsTaskCount * 2 * first);
      film_finish_kernel<<<block_count(count, kStateThreads), kStateThreads, 0, build.stream>>>(
          build.film_sums + kStatisticsTaskCount * 2 * first,
          count,
          build.intermediate_moments,
          build.breaking_scale,
          build.view.parameters,
          build.film_states + first);
      return launch_status();
    }

    // Writes the final nodes and gathers their film states into node order.
    Status publish_nodes(const AxisBuild& build,
                         const std::vector<double>& nodes,
                         const NodeStates& states) {
      const cudaError_t error = cudaMemcpyAsync(build.nodes,
                                                nodes.data(),
                                                sizeof(double) * nodes.size(),
                                                cudaMemcpyHostToDevice,
                                                build.stream);
      if (error != cudaSuccess) return cuda_status(error);
      gather_nodes_kernel<<<1, kElasticityNodeCap, 0, build.stream>>>(states,
                                                                      build.film_states,
                                                                      build.node_parameters);
      const Status launched = launch_status();
      if (!is_ok(launched)) return launched;
      return cuda_status(cudaStreamSynchronize(build.stream));
    }

    // One interval of the adaptive axis between two film states.
    struct AxisInterval {
      double low;
      double high;
      int low_state;
      int high_state;
      bool evaluated;
      double worst_db;     // the largest probe error at its midpoint and quarter points
      int midpoint_state;  // the film state at its midpoint probe
    };

    // A probe position: linear in E on the first interval (from 0), in ln E elsewhere, rounded
    // to float as a patch's elasticity is.
    double probe_modulus(double low, double high, double fraction) {
      const double value =
          low == 0.0 ? fraction * high
                     : std::exp(std::log(low) + fraction * (std::log(high) - std::log(low)));
      return static_cast<double>(static_cast<float>(value));
    }

    // The adaptive axis: kElasticityStartNodes log nodes E_lo..E_hi after 0, then
    // every interval whose midpoint or a quarter point has a total-sigma0 error above
    // kElasticityAxisBound_db (where the exact total is at least kElasticityAxisFloor_db) is
    // split at its midpoint, worst first, until all pass or the axis holds kElasticityNodeCap
    // nodes. Host loop; synchronizes the stream each round.
    Status build_adaptive_axis(const AxisBuild& build,
                               int& node_count,
                               ElasticityAxisReport& report) {
      std::vector<double> moduli = {0.0};
      std::vector<AxisInterval> intervals;
      std::vector<AxisProbe> probes;
      std::vector<double> totals;
      try {
        moduli.reserve(kFilmStateCap);
        intervals.reserve(kElasticityNodeCap);
        probes.reserve(kProbeCap);
        totals.resize(4 * kProbeLooks * kProbeCap);
      } catch (...) {
        return failure(StatusCode::out_of_memory, "sigma0 tables: elasticity axis");
      }
      const double low_log = std::log(kElasticityAxisLow_n_m);
      const double high_log = std::log(sea_surface::film_modulus_cap_n_m());
      for (int node = 0; node < kElasticityStartNodes; ++node) {
        double modulus =
            std::exp(low_log + (high_log - low_log) * node / (kElasticityStartNodes - 1));
        if (node == 0) modulus = kElasticityAxisLow_n_m;
        if (node == kElasticityStartNodes - 1) modulus = sea_surface::film_modulus_cap_n_m();
        moduli.push_back(modulus);
        intervals.push_back({moduli[node], modulus, node, node + 1, false, 0.0, -1});
      }
      Status status = compute_film_states(build, moduli, 1, kElasticityStartNodes);
      node_count = 1 + kElasticityStartNodes;

      const double fractions[3] = {0.5, 0.25, 0.75};
      while (is_ok(status)) {
        probes.clear();
        std::vector<int> pending;
        for (int index = 0; index < static_cast<int>(intervals.size()); ++index) {
          if (intervals[index].evaluated) continue;
          pending.push_back(index);
          AxisInterval& interval = intervals[index];
          for (int probe = 0; probe < 3; ++probe) {
            const double modulus = probe_modulus(interval.low, interval.high, fractions[probe]);
            const int state = static_cast<int>(moduli.size());
            if (probe == 0) interval.midpoint_state = state;
            moduli.push_back(modulus);
            probes.push_back({interval.low,
                              interval.high,
                              interval.low_state,
                              interval.high_state,
                              state,
                              static_cast<float>(modulus)});
          }
        }
        if (pending.empty()) break;
        const int count = static_cast<int>(probes.size());
        const int first_state = static_cast<int>(moduli.size()) - count;
        status = compute_film_states(build, moduli, first_state, count);
        if (!is_ok(status)) break;
        cudaError_t error = cudaMemcpyAsync(build.probes,
                                            probes.data(),
                                            sizeof(AxisProbe) * count,
                                            cudaMemcpyHostToDevice,
                                            build.stream);
        if (error == cudaSuccess) {
          axis_probe_kernel<<<block_count(static_cast<long long>(count) * kProbeLooks,
                                          kProbeThreadsPerBlock),
                              kProbeThreadsPerBlock,
                              0,
                              build.stream>>>(build.view,
                                              build.film_states,
                                              build.probes,
                                              count,
                                              build.probe_totals);
          error = cudaGetLastError();
        }
        if (error == cudaSuccess)
          error = cudaMemcpyAsync(totals.data(),
                                  build.probe_totals,
                                  sizeof(double) * 4 * kProbeLooks * count,
                                  cudaMemcpyDeviceToHost,
                                  build.stream);
        if (error == cudaSuccess) error = cudaStreamSynchronize(build.stream);
        if (error != cudaSuccess) {
          status = cuda_status(error);
          break;
        }

        // The error of a probe is |10 log10(interpolated / exact)| over the looks whose exact
        // total is at least the floor.
        for (std::size_t slot = 0; slot < pending.size(); ++slot) {
          AxisInterval& interval = intervals[pending[slot]];
          double worst = 0.0;
          for (int probe = 0; probe < 3; ++probe) {
            const double* row = totals.data() + 4 * kProbeLooks * (3 * slot + probe);
            for (int look = 0; look < kProbeLooks; ++look) {
              for (int pol = 0; pol < kPolCount; ++pol) {
                const double interpolated = row[4 * look + pol];
                const double exact = row[4 * look + 2 + pol];
                if (!(exact > 0.0) || 10.0 * std::log10(exact) < kElasticityAxisFloor_db) continue;
                const double error_db = std::fabs(10.0 * std::log10(interpolated / exact));
                worst = std::isnan(error_db) ? std::numeric_limits<double>::infinity()
                                             : std::max(worst, error_db);
                if (std::isinf(worst)) break;
              }
            }
          }
          interval.worst_db = worst;
          interval.evaluated = true;
        }

        // Split the failing intervals, worst first, while the axis has room.
        std::vector<int> failing;
        for (const int index : pending)
          if (!(intervals[index].worst_db <= kElasticityAxisBound_db)) failing.push_back(index);
        std::sort(failing.begin(), failing.end(), [&](int first, int second) {
          return intervals[first].worst_db > intervals[second].worst_db;
        });
        std::vector<char> split(intervals.size(), 0);
        for (const int index : failing) {
          if (node_count >= kElasticityNodeCap) break;
          const double midpoint = moduli[intervals[index].midpoint_state];
          if (!(midpoint > intervals[index].low && midpoint < intervals[index].high)) continue;
          split[index] = 1;
          ++node_count;
        }
        std::vector<AxisInterval> next;
        for (std::size_t index = 0; index < intervals.size(); ++index) {
          const AxisInterval& interval = intervals[index];
          if (!split[index]) {
            next.push_back(interval);
            continue;
          }
          const int middle = interval.midpoint_state;
          next.push_back(
              {interval.low, moduli[middle], interval.low_state, middle, false, 0.0, -1});
          next.push_back(
              {moduli[middle], interval.high, middle, interval.high_state, false, 0.0, -1});
        }
        intervals.swap(next);
      }
      if (!is_ok(status)) return status;

      std::vector<double> nodes = {0.0};
      NodeStates states{};
      states.state[states.count++] = 0;
      report.converged = true;
      report.worst_probe_db = 0.0;
      for (const AxisInterval& interval : intervals) {
        nodes.push_back(interval.high);
        states.state[states.count++] = interval.high_state;
        report.worst_probe_db = std::max(report.worst_probe_db, interval.worst_db);
        report.converged = report.converged && interval.worst_db <= kElasticityAxisBound_db;
      }
      report.node_count = node_count;
      return publish_nodes(build, nodes, states);
    }

    // The given nodes (0 first, validated) with their film states.
    Status build_explicit_axis(const AxisBuild& build, const Sigma0Inputs& inputs) {
      const int count = inputs.elasticity_node_count;
      std::vector<double> nodes(inputs.elasticity_nodes_n_m, inputs.elasticity_nodes_n_m + count);
      NodeStates states{};
      states.count = count;
      for (int node = 0; node < count; ++node) states.state[node] = node;
      const Status status = compute_film_states(build, nodes, 1, count - 1);
      if (!is_ok(status)) return status;
      return publish_nodes(build, nodes, states);
    }

  }  // namespace

  Sigma0Tables::~Sigma0Tables() { release(); }

  Sigma0Tables::Sigma0Tables(Sigma0Tables&& other) noexcept
      : storage_(std::exchange(other.storage_, nullptr)),
        built_(std::exchange(other.built_, nullptr)),
        sigma0_nodes_(std::exchange(other.sigma0_nodes_, nullptr)),
        polarized_factor_nodes_(std::exchange(other.polarized_factor_nodes_, nullptr)),
        breaking_factor_nodes_(std::exchange(other.breaking_factor_nodes_, nullptr)),
        fallback_nodes_(std::exchange(other.fallback_nodes_, nullptr)),
        fallback_count_(std::exchange(other.fallback_count_, nullptr)),
        breaking_scale_(std::exchange(other.breaking_scale_, nullptr)),
        axis_report_(std::exchange(other.axis_report_, ElasticityAxisReport{1, true, 0.0})),
        view_(std::exchange(other.view_, TableView{})) {}

  Sigma0Tables& Sigma0Tables::operator=(Sigma0Tables&& other) noexcept {
    if (this != &other) {
      release();
      storage_ = std::exchange(other.storage_, nullptr);
      built_ = std::exchange(other.built_, nullptr);
      sigma0_nodes_ = std::exchange(other.sigma0_nodes_, nullptr);
      polarized_factor_nodes_ = std::exchange(other.polarized_factor_nodes_, nullptr);
      breaking_factor_nodes_ = std::exchange(other.breaking_factor_nodes_, nullptr);
      fallback_nodes_ = std::exchange(other.fallback_nodes_, nullptr);
      fallback_count_ = std::exchange(other.fallback_count_, nullptr);
      breaking_scale_ = std::exchange(other.breaking_scale_, nullptr);
      axis_report_ = std::exchange(other.axis_report_, ElasticityAxisReport{1, true, 0.0});
      view_ = std::exchange(other.view_, TableView{});
    }
    return *this;
  }

  void Sigma0Tables::release() noexcept {
    if (built_ != nullptr) cudaEventDestroy(built_);
    if (storage_ != nullptr) cudaFree(storage_);
    built_ = nullptr;
    storage_ = nullptr;
    sigma0_nodes_ = nullptr;
    polarized_factor_nodes_ = nullptr;
    breaking_factor_nodes_ = nullptr;
    fallback_nodes_ = nullptr;
    fallback_count_ = nullptr;
    breaking_scale_ = nullptr;
    axis_report_ = ElasticityAxisReport{1, true, 0.0};
    view_ = TableView{};
  }

  Status Sigma0Tables::create(const Sigma0Inputs& inputs, cudaStream_t stream) noexcept {
    Band band = Band::x;
    if (!positive_finite(inputs.frequency_hz) || !band_of(inputs.frequency_hz, band))
      return failure(StatusCode::invalid_argument,
                     "sigma0 tables: frequency_hz must be in C band [4, 8) GHz or X band "
                     "[8, 12) GHz");
    if (!positive_finite(inputs.wind_speed_mps))
      return failure(StatusCode::invalid_argument,
                     "sigma0 tables: wind_speed_mps must be positive and finite");
    if (!positive_finite(inputs.cut_k_rad_m))
      return failure(StatusCode::invalid_argument,
                     "sigma0 tables: cut_k_rad_m must be positive and finite");
    const double k_radar = kTwoPi * inputs.frequency_hz / curf::kSpeedOfLight;
    const double k_tilt = kTiltBandRatio * k_radar;
    if (!std::isfinite(inputs.join_k_rad_m) || inputs.join_k_rad_m > k_tilt)
      return failure(StatusCode::invalid_argument,
                     "sigma0 tables: join_k_rad_m must be finite and at most k_r / 4");
    if (inputs.cut_k_rad_m > inputs.join_k_rad_m)
      return failure(StatusCode::invalid_argument,
                     "sigma0 tables: cut_k_rad_m must not exceed join_k_rad_m");
    if (inputs.intermediate_moments_device == nullptr)
      return failure(StatusCode::invalid_argument,
                     "sigma0 tables: intermediate_moments_device is null");
    if (inputs.resolved_moments_device == nullptr)
      return failure(StatusCode::invalid_argument,
                     "sigma0 tables: resolved_moments_device is null");
    const Status axis_inputs = check_axis_inputs(inputs);
    if (!is_ok(axis_inputs)) return axis_inputs;

    ModelWinds winds{};
    winds.speed_mps[kPatchModel] = inputs.wind_speed_mps;
    const CalibrationSetup setup = calibration_setup(band, inputs.wind_speed_mps, winds);
    const StatisticsRanges ranges = statistics_ranges(inputs.join_k_rad_m, k_radar);

    // X band takes its breaking calibration from C band (at the C calibration frequency) at U10
    // held to C's HH wind box, where C's two mean models agree. Each of C's three models runs
    // at that wind; the calibration reads the HH mean model.
    const bool carried = band == Band::x;
    const double carried_k_radar = kTwoPi * kBreakingCalibrationFrequency_hz / curf::kSpeedOfLight;
    const ValidityBox carried_box = validity_box(Band::c, true);
    const double carried_wind_mps =
        std::clamp(inputs.wind_speed_mps, carried_box.wind_low_mps, carried_box.wind_high_mps);
    ModelWinds carried_winds{};
    for (int model = 0; model < kModelCount; ++model)
      carried_winds.speed_mps[model] = carried_wind_mps;
    const CalibrationSetup carried_setup =
        calibration_setup(Band::c, carried_wind_mps, carried_winds);
    const StatisticsRanges carried_ranges = statistics_ranges(inputs.join_k_rad_m, carried_k_radar);

    release();
    const std::size_t plane = static_cast<std::size_t>(kIncidenceCount) * kAzimuthCount;
    const AxisCapacity axis = axis_capacity(inputs);
    const Layout layout(plane, axis, carried);
    cudaError_t error = cudaMalloc(&storage_, layout.bytes);
    if (error == cudaSuccess) error = cudaEventCreateWithFlags(&built_, cudaEventDisableTiming);
    if (error != cudaSuccess) {
      release();
      return cuda_status(error);
    }
    double* cumulative_table = at<double>(storage_, layout.transition_cumulative);
    double* density_table = at<double>(storage_, layout.transition_density);
    const sea_surface::KhccTransitionTable transition{cumulative_table, density_table};
    const ModelBuffers models{at<double>(storage_, layout.source_integrands),
                              at<double>(storage_, layout.source_integrals),
                              at<ModelWind>(storage_, layout.winds),
                              at<double>(storage_, layout.sums),
                              at<SurfaceParameters>(storage_, layout.parameters),
                              at<double>(storage_, layout.mean_polarized),
                              at<double>(storage_, layout.mean_breaker),
                              carried ? nullptr : at<double>(storage_, layout.level_ratio)};
    const ModelBuffers carried_models{at<double>(storage_, layout.carried_source_integrands),
                                      at<double>(storage_, layout.carried_source_integrals),
                                      at<ModelWind>(storage_, layout.carried_winds),
                                      at<double>(storage_, layout.carried_sums),
                                      at<SurfaceParameters>(storage_, layout.carried_parameters),
                                      at<double>(storage_, layout.carried_mean_polarized),
                                      at<double>(storage_, layout.carried_mean_breaker),
                                      at<double>(storage_, layout.carried_level_ratio)};
    double* carried_scale = at<double>(storage_, layout.carried_breaking_scale);
    SurfaceParameters* parameters = models.parameters;
    float* bragg = at<float>(storage_, layout.bragg);
    float* relaxation_rate = at<float>(storage_, layout.relaxation_rate);
    float* forcing = at<float>(storage_, layout.forcing);
    float* uniform_ratio = at<float>(storage_, layout.uniform_ratio);
    float* polarized_share = at<float>(storage_, layout.polarized_share);
    float* mean_ratio = at<float>(storage_, layout.mean_ratio);
    polarized_factor_nodes_ = at<float>(storage_, layout.polarized_factor);
    breaking_factor_nodes_ = at<float>(storage_, layout.breaking_factor);
    fallback_nodes_ = at<std::uint8_t>(storage_, layout.fallback);
    fallback_count_ = at<std::int64_t>(storage_, layout.fallback_count);
    breaking_scale_ = at<double>(storage_, layout.breaking_scale);
    sigma0_nodes_ = at<float>(storage_, layout.sigma0_nodes);
    double* elasticity_nodes = at<double>(storage_, layout.elasticity_nodes);
    SurfaceParameters* elasticity_parameters =
        at<SurfaceParameters>(storage_, layout.elasticity_parameters);
    SurfaceParameters* film_states = at<SurfaceParameters>(storage_, layout.film_states);
    view_ = TableView{};
    view_.bragg = bragg;
    view_.relaxation_rate_per_s = relaxation_rate;
    view_.forcing = forcing;
    view_.uniform_ratio = uniform_ratio;
    view_.polarized_share = polarized_share;
    view_.mean_ratio = mean_ratio;
    if (carried) {
      view_.carried_uniform_ratio = at<float>(storage_, layout.carried_uniform_ratio);
      view_.carried_polarized_share = at<float>(storage_, layout.carried_polarized_share);
      view_.carried_mean_ratio = at<float>(storage_, layout.carried_mean_ratio);
      view_.carried_incidence_low_deg = carried_setup.incidence_low_deg[static_cast<int>(Pol::hh)];
    }
    view_.parameters = elasticity_parameters;
    view_.incidence_count = kIncidenceCount;
    view_.azimuth_count = kAzimuthCount;
    view_.elasticity_count = 1;
    view_.elasticity_nodes_n_m = elasticity_nodes;
    view_.transition = transition;
    view_.breaking_source = {models.source_integrals +
                             kPatchModel * sea_surface::kKhccSourceNodeCount};
    view_.radar_wavenumber_rad_m = k_radar;
    const std::complex<double> water =
        sea_surface::sea_water_permittivity(inputs.frequency_hz,
                                            sea_surface::kSeaTemperature_c,
                                            sea_surface::kSeaSalinity_psu);
    view_.water_permittivity[0] = water.real();
    view_.water_permittivity[1] = water.imag();

    const NodeGrid grid{k_radar, kIncidenceCount, kAzimuthCount};
    const long long half_nodes =
        static_cast<long long>(kAzimuthCount / 2 + 1) * static_cast<long long>(kIncidenceCount);
    const int bragg_blocks = block_count(half_nodes, kBraggThreadsPerBlock);
    const int calibration_blocks = block_count(static_cast<long long>(plane), kThreadsPerBlock);
    const long long calibration_nodes = static_cast<long long>(kPolCount) * plane;

    const int first_sourced_node = sea_surface::kKhccSourceStepsPerDecade + 1;
    const auto march_source = [&](const ModelBuffers& set, int node_begin, int node_end) {
      const dim3 blocks(block_count(node_end - node_begin, kThreadsPerBlock), kModelCount);
      source_integrand_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(set.winds,
                                                                       transition,
                                                                       node_begin,
                                                                       node_end,
                                                                       set.source_integrals,
                                                                       set.source_integrands);
      source_cumulative_kernel<<<1, kModelCount, 0, stream>>>(node_begin,
                                                              node_end,
                                                              set.source_integrands,
                                                              set.source_integrals);
    };
    // Each model's wind, breaking source, statistics and surface parameters.
    const auto launch_models = [&](const ModelWinds& set_winds,
                                   const StatisticsRanges& set_ranges,
                                   double set_k_radar,
                                   const ModelBuffers& set) {
      wind_kernel<<<1, kModelCount, 0, stream>>>(set_winds, set.winds);
      march_source(set, 0, first_sourced_node);
      march_source(set, first_sourced_node, sea_surface::kKhccSourceNodeCount);
      statistics_kernel<<<dim3(kStatisticsTaskCount, kModelCount), kThreadsPerBlock, 0, stream>>>(
          set_ranges,
          set.winds,
          nullptr,
          transition,
          set.source_integrals,
          set.sums);
      finish_kernel<<<1, kModelCount, 0, stream>>>(set.sums,
                                                   set.winds,
                                                   inputs.intermediate_moments_device,
                                                   inputs.resolved_moments_device,
                                                   set_k_radar,
                                                   set.parameters);
    };
    // The calibration's mean planes at incidence nodes [incidence_begin, incidence_end).
    const auto launch_means = [&](const NodeGrid& set_grid,
                                  const CalibrationSetup& set_setup,
                                  const ModelBuffers& set,
                                  int incidence_begin,
                                  int incidence_end) {
      const long long nodes = static_cast<long long>(kAzimuthCount / 2 + 1) *
                              static_cast<long long>(incidence_end - incidence_begin);
      const auto launch_mean = [&](int model, int pol_begin, int pol_end) {
        mean_kernel<<<block_count(nodes, kBraggThreadsPerBlock),
                      kBraggThreadsPerBlock,
                      0,
                      stream>>>(set_grid,
                                incidence_begin,
                                incidence_end,
                                transition,
                                set.source_integrals,
                                set.parameters,
                                model,
                                pol_begin,
                                pol_end,
                                set.mean_polarized,
                                set.mean_breaker,
                                model == kHhMeanModel ? set.level_ratio : nullptr);
      };
      if (set_setup.mean_model[static_cast<int>(Pol::vv)] == kHhMeanModel) {
        launch_mean(kHhMeanModel, 0, kPolCount);
      } else {
        launch_mean(kHhMeanModel, 0, 1);
        launch_mean(kVvMeanModel, 1, 2);
      }
    };
    const CalibrationPlanes planes{uniform_ratio,
                                   polarized_share,
                                   mean_ratio,
                                   polarized_factor_nodes_,
                                   breaking_factor_nodes_,
                                   fallback_nodes_};

    transition_kernel<<<1, kThreadsPerBlock, 0, stream>>>(cumulative_table, density_table);
    if (carried) {
      // C band's models, its means over its HH incidence box (all the level and the carried
      // factors read) and its breaking level K_C.
      const NodeGrid carried_grid{carried_k_radar, kIncidenceCount, kAzimuthCount};
      const int hh = static_cast<int>(Pol::hh);
      launch_models(carried_winds, carried_ranges, carried_k_radar, carried_models);
      launch_means(carried_grid,
                   carried_setup,
                   carried_models,
                   carried_setup.low_node[hh],
                   carried_setup.high_node[hh] + 1);
      breaking_level_kernel<<<1, kThreadsPerBlock, 0, stream>>>(carried_grid,
                                                                carried_setup,
                                                                carried_models.level_ratio,
                                                                carried_models.mean_breaker,
                                                                carried_models.sums,
                                                                carried_models.parameters,
                                                                carried_scale);
    }
    launch_models(winds, ranges, k_radar, models);
    patch_kernel<<<bragg_blocks, kBraggThreadsPerBlock, 0, stream>>>(grid,
                                                                     transition,
                                                                     models.source_integrals,
                                                                     parameters,
                                                                     bragg,
                                                                     relaxation_rate,
                                                                     forcing);
    launch_means(grid, setup, models, 0, kIncidenceCount);
    if (carried) {
      carried_level_kernel<<<1, 1, 0, stream>>>(carried_scale,
                                                models.sums,
                                                parameters,
                                                breaking_scale_);
      const CarriedCalibration carried_calibration{
          carried_setup,
          carried_models.parameters,
          carried_models.mean_polarized,
          carried_models.mean_breaker,
          at<float>(storage_, layout.carried_uniform_ratio),
          at<float>(storage_, layout.carried_polarized_share),
          at<float>(storage_, layout.carried_mean_ratio)};
      carried_calibration_kernel<<<calibration_blocks, kThreadsPerBlock, 0, stream>>>(
          grid,
          setup,
          parameters,
          models.mean_polarized,
          models.mean_breaker,
          carried_calibration,
          planes);
    } else {
      breaking_level_kernel<<<1, kThreadsPerBlock, 0, stream>>>(grid,
                                                                setup,
                                                                models.level_ratio,
                                                                models.mean_breaker,
                                                                models.sums,
                                                                parameters,
                                                                breaking_scale_);
      calibration_kernel<<<calibration_blocks, kThreadsPerBlock, 0, stream>>>(grid,
                                                                              setup,
                                                                              parameters,
                                                                              models.mean_polarized,
                                                                              models.mean_breaker,
                                                                              planes);
    }
    fallback_count_kernel<<<1, kThreadsPerBlock, 0, stream>>>(fallback_nodes_,
                                                              calibration_nodes,
                                                              fallback_count_);
    // Node 0 of the elasticity axis is the patch model with its breaking level, the clean sea.
    error = cudaGetLastError();
    if (error == cudaSuccess)
      error = cudaMemcpyAsync(elasticity_parameters,
                              parameters + kPatchModel,
                              sizeof(SurfaceParameters),
                              cudaMemcpyDeviceToDevice,
                              stream);
    if (error == cudaSuccess && axis.film_states > 0)
      error = cudaMemcpyAsync(film_states,
                              parameters + kPatchModel,
                              sizeof(SurfaceParameters),
                              cudaMemcpyDeviceToDevice,
                              stream);
    if (error == cudaSuccess)
      error = cudaMemsetAsync(elasticity_nodes, 0, sizeof(double) * axis.nodes, stream);
    if (error != cudaSuccess) {
      release();
      return cuda_status(error);
    }
    node_kernel<<<block_count(static_cast<long long>(plane), kThreadsPerBlock),
                  kThreadsPerBlock,
                  0,
                  stream>>>(view_, sigma0_nodes_);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
      release();
      return cuda_status(error);
    }

    // The elasticity axis after the clean tables, which it leaves unchanged.
    if (inputs.elasticity_axis != ElasticityAxis::none) {
      const AxisBuild build{view_,
                            ranges,
                            inputs.intermediate_moments_device,
                            breaking_scale_,
                            elasticity_nodes,
                            elasticity_parameters,
                            at<double>(storage_, layout.film_moduli),
                            at<ModelWind>(storage_, layout.film_winds),
                            at<double>(storage_, layout.film_sums),
                            film_states,
                            at<AxisProbe>(storage_, layout.probes),
                            at<double>(storage_, layout.probe_totals),
                            stream};
      int node_count = inputs.elasticity_node_count;
      ElasticityAxisReport report{inputs.elasticity_node_count, true, 0.0};
      const Status status = inputs.elasticity_axis == ElasticityAxis::adaptive
                                ? build_adaptive_axis(build, node_count, report)
                                : build_explicit_axis(build, inputs);
      if (!is_ok(status)) {
        release();
        return status;
      }
      view_.elasticity_count = node_count;
      axis_report_ = report;
    }

    error = cudaEventRecord(built_, stream);
    if (error != cudaSuccess) {
      release();
      return cuda_status(error);
    }
    return success();
  }

  Status Sigma0Tables::elasticity_axis(ElasticityAxisReport& out) const noexcept {
    if (storage_ == nullptr)
      return failure(StatusCode::invalid_argument, "sigma0 tables: elasticity axis before create");
    const cudaError_t error = cudaEventSynchronize(built_);
    if (error != cudaSuccess) return cuda_status(error);
    out = axis_report_;
    return success();
  }

  Status Sigma0Tables::download_elasticity(
      std::vector<double>& nodes,
      std::vector<SurfaceParameters>& parameters) const noexcept {
    if (storage_ == nullptr)
      return failure(StatusCode::invalid_argument, "sigma0 tables: download before create");
    cudaError_t error = cudaEventSynchronize(built_);
    if (error != cudaSuccess) return cuda_status(error);
    const std::size_t count = static_cast<std::size_t>(view_.elasticity_count);
    try {
      nodes.resize(count);
      parameters.resize(count);
    } catch (...) {
      return failure(StatusCode::out_of_memory, "sigma0 tables: host elasticity axis");
    }
    error = cudaMemcpy(nodes.data(),
                       view_.elasticity_nodes_n_m,
                       sizeof(double) * count,
                       cudaMemcpyDeviceToHost);
    if (error == cudaSuccess)
      error = cudaMemcpy(parameters.data(),
                         view_.parameters,
                         sizeof(SurfaceParameters) * count,
                         cudaMemcpyDeviceToHost);
    return cuda_status(error);
  }

  Status Sigma0Tables::download(HostTables& tables) const noexcept {
    if (storage_ == nullptr)
      return failure(StatusCode::invalid_argument, "sigma0 tables: download before create");
    cudaError_t error = cudaEventSynchronize(built_);
    if (error != cudaSuccess) return cuda_status(error);

    const std::size_t plane = static_cast<std::size_t>(view_.incidence_count) * view_.azimuth_count;
    tables.incidence_count = view_.incidence_count;
    tables.azimuth_count = view_.azimuth_count;
    try {
      tables.sigma0.resize(kPolCount * kComponentCount * plane);
      tables.calibration.resize(kPolCount * plane);
      tables.calibration_breaking.resize(kPolCount * plane);
      tables.calibration_fallback.resize(kPolCount * plane);
      tables.relaxation_rate_per_s.resize(kBraggDirectionCount * plane);
      tables.forcing.resize(kBraggDirectionCount * plane);
    } catch (...) {
      return failure(StatusCode::out_of_memory, "sigma0 tables: host tables");
    }

    const auto copy = [](void* host, const void* device, std::size_t bytes) {
      return cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost);
    };
    SurfaceParameters surface{};
    std::int64_t fallback_count = 0;
    double breaking_scale = 0.0;
    error = copy(tables.sigma0.data(), sigma0_nodes_, sizeof(float) * tables.sigma0.size());
    if (error == cudaSuccess)
      error = copy(tables.calibration.data(),
                   polarized_factor_nodes_,
                   sizeof(float) * tables.calibration.size());
    if (error == cudaSuccess)
      error = copy(tables.calibration_breaking.data(),
                   breaking_factor_nodes_,
                   sizeof(float) * tables.calibration_breaking.size());
    if (error == cudaSuccess)
      error = copy(tables.calibration_fallback.data(),
                   fallback_nodes_,
                   sizeof(std::uint8_t) * tables.calibration_fallback.size());
    if (error == cudaSuccess) error = copy(&fallback_count, fallback_count_, sizeof(std::int64_t));
    if (error == cudaSuccess) error = copy(&breaking_scale, breaking_scale_, sizeof(double));
    if (error == cudaSuccess)
      error = copy(tables.relaxation_rate_per_s.data(),
                   view_.relaxation_rate_per_s,
                   sizeof(float) * tables.relaxation_rate_per_s.size());
    if (error == cudaSuccess)
      error = copy(tables.forcing.data(), view_.forcing, sizeof(float) * tables.forcing.size());
    if (error == cudaSuccess) error = copy(&surface, view_.parameters, sizeof(SurfaceParameters));
    if (error != cudaSuccess) return cuda_status(error);
    tables.calibration_fallback_count = fallback_count;
    tables.breaking_fraction = surface.breaking_fraction;
    tables.breaking_scale = breaking_scale;
    return success();
  }
}  // namespace curf::sea_clutter
