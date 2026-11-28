// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The block kernels of curf.sea_clutter.ocean (patch_kernels.hpp) and the prepare-time
 * B_K statistics. One thread per patch walks the block's rows in pulse order, so the speckle,
 * modulation and Bragg-phase recursions see the same pulses in the same order whatever the
 * block split; every reduction has a fixed order.
 */
#include <algorithm>
#include <cmath>
#include <curf/core/constants.hpp>
#include <curf/core/rng.hpp>

#include "mechanism/patch_kernels.hpp"
#include "physics/short_wave_spectrum.cuh"

namespace curf::sea_clutter {
  namespace {
    constexpr int kThreadsPerBlock = 256;
    constexpr int kScanThreads = 1024;
    constexpr int kWarpSize = 32;
    constexpr float kHalfRoot = 0.70710678118654752f;  // CN(0, 1): each part has variance 1/2

    // B_K statistics: Gauss-Legendre panels of this width in ln k, midpoint rule in direction.
    constexpr double kStatisticsPanelWidth = 0.01;
    constexpr int kStatisticsAngles = 256;

    unsigned blocks_for(std::int64_t items) noexcept {
      const std::int64_t blocks = (items + kThreadsPerBlock - 1) / kThreadsPerBlock;
      return static_cast<unsigned>(
          std::min<std::int64_t>(std::max<std::int64_t>(blocks, 1), 65535));
    }

    std::size_t aligned(std::size_t bytes) noexcept { return (bytes + 255) / 256 * 256; }

    __device__ std::int64_t larger(std::int64_t first, std::int64_t second) {
      return first > second ? first : second;
    }

    // One thread block. Row times in GPS ns, then the distinct slots ordered by slot number.
    __global__ void block_times_kernel(BlockInputs block, BlockScratch scratch) {
      const int rows = scratch.rows;
      for (int row = threadIdx.x; row < rows; row += blockDim.x) {
        const std::int64_t time_ns = gps_time_ns(block.epoch_ns, block.tx_time[row]);
        scratch.time_ns[row] = time_ns;
        scratch.times[row] = block.tx_time[row];
        if (scratch.slots > 0) scratch.row_slot[row] = breaker_slot(time_ns);
      }
      if (scratch.slots == 0) return;
      __syncthreads();

      for (int row = threadIdx.x; row < rows; row += blockDim.x) {
        int first = 1;
        for (int earlier = 0; earlier < row && first; ++earlier)
          first = scratch.row_slot[earlier] != scratch.row_slot[row];
        scratch.first_in_slot[row] = first;
      }
      __syncthreads();

      for (int row = threadIdx.x; row < rows; row += blockDim.x) {
        const std::int64_t slot = scratch.row_slot[row];
        int ordinal = 0;
        for (int other = 0; other < rows; ++other)
          ordinal += scratch.first_in_slot[other] && scratch.row_slot[other] < slot;
        if (scratch.first_in_slot[row] && ordinal < scratch.slots) {
          scratch.slot_number[ordinal] = slot;
          const std::int64_t start_ns = breaker_slot_start_ns(slot) - block.epoch_ns;
          scratch.times[rows + ordinal] = static_cast<double>(start_ns) * 1e-9;
        }
        scratch.slot_of_row[row] = ordinal < scratch.slots ? ordinal : scratch.slots - 1;
      }
    }

    __global__ void sample_points_kernel(PatchGrid grid, BlockScratch scratch) {
      const std::int64_t count =
          static_cast<std::int64_t>(scratch.rows + scratch.slots) * grid.patches;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           index < count;
           index += stride) {
        const std::int64_t row = index / grid.patches;
        const std::int64_t patch = index % grid.patches;
        scratch.points[3 * index] = static_cast<float>(
            grid.first_x_m + static_cast<double>(patch % grid.nx) * grid.spacing_m);
        scratch.points[3 * index + 1] = static_cast<float>(
            grid.first_y_m + static_cast<double>(patch / grid.nx) * grid.spacing_m);
        scratch.points[3 * index + 2] = 0.0f;
        scratch.time_index[index] = static_cast<std::uint32_t>(row);
      }
    }

    // One knot's sample points: the patch grid relative to the anchor, every time index 0.
    __global__ void knot_points_kernel(PatchGrid grid, float* points, std::uint32_t* time_index) {
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t patch = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           patch < grid.patches;
           patch += stride) {
        points[3 * patch] = static_cast<float>(
            grid.first_x_m + static_cast<double>(patch % grid.nx) * grid.spacing_m);
        points[3 * patch + 1] = static_cast<float>(
            grid.first_y_m + static_cast<double>(patch / grid.nx) * grid.spacing_m);
        points[3 * patch + 2] = 0.0f;
        time_index[patch] = 0u;
      }
    }

    __global__ void knot_times_kernel(KnotTimes times, double* table) {
      const int index = threadIdx.x;
      if (index < times.count) table[times.slot[index]] = times.time[index];
    }

    // The 4-knot Lagrange cubic of each column, FP64 accumulation; a time on a knot copies
    // the knot (bitwise).
    __global__ void interpolate_knots_kernel(const float* knots,
                                             std::int64_t patches,
                                             KnotEntries entries,
                                             float* fields) {
      const std::int64_t count = static_cast<std::int64_t>(entries.count) * patches;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           index < count;
           index += stride) {
        const std::int64_t entry = index / patches;
        const std::int64_t patch = index % patches;
        const int columns = entries.columns;
        float* out = fields + (entries.destination[entry] * patches + patch) * columns;
        const double s = entries.fraction[entry];
        const float* at[kStencilKnots];
        for (int knot = 0; knot < kStencilKnots; ++knot)
          at[knot] = knots + (entries.slot[entry][knot] * patches + patch) * columns;
        if (s == 0.0) {
          for (int column = 0; column < columns; ++column) out[column] = at[1][column];
          continue;
        }
        const double weight[kStencilKnots] = {-s * (s - 1.0) * (s - 2.0) / 6.0,
                                              (s + 1.0) * (s - 1.0) * (s - 2.0) / 2.0,
                                              -(s + 1.0) * s * (s - 2.0) / 2.0,
                                              (s + 1.0) * s * (s - 1.0) / 6.0};
        for (int column = 0; column < columns; ++column) {
          double value = 0.0;
          for (int knot = 0; knot < kStencilKnots; ++knot)
            value += weight[knot] * static_cast<double>(at[knot][column]);
          out[column] = static_cast<float>(value);
        }
      }
    }

    // Inclusive sum of value over the block (blockDim.x = kScanThreads); totals is shared.
    __device__ int block_inclusive_sum(int value, int* totals) {
      const int lane = threadIdx.x % kWarpSize;
      const int warp = threadIdx.x / kWarpSize;
      for (int offset = 1; offset < kWarpSize; offset *= 2) {
        const int neighbor = __shfl_up_sync(0xffffffffu, value, offset);
        if (lane >= offset) value += neighbor;
      }
      if (lane == kWarpSize - 1) totals[warp] = value;
      __syncthreads();
      if (warp == 0) {
        int total = lane < kScanThreads / kWarpSize ? totals[lane] : 0;
        for (int offset = 1; offset < kWarpSize; offset *= 2) {
          const int neighbor = __shfl_up_sync(0xffffffffu, total, offset);
          if (lane >= offset) total += neighbor;
        }
        totals[lane] = total;
      }
      __syncthreads();
      return value + (warp > 0 ? totals[warp - 1] : 0);
    }

    // The patch's wake fields in a sample row (0 where the sea does not provide them).
    __device__ __forceinline__ PatchSurface surface_at(const SampleColumns& columns,
                                                       const float* fields) {
      PatchSurface surface;
      if (columns.film >= 0) surface.elasticity_n_m = fields[columns.film];
      if (columns.bubbles >= 0) surface.bubble_fraction = fields[columns.bubbles];
      if (columns.foam >= 0) surface.foam_coverage = fields[columns.foam];
      return table_detail::clamped(surface);
    }

    // One block per slot. A breaker sits at (patch, slot) when a Philox uniform keyed by the slot
    // is below p = min(1, q f / <f>), f = max(0, -grad(eta) . wind) at the slot start;
    // present breakers take pool entries in ascending patch order and the rest are dropped.
    // grad(eta) is the ambient sea's slope when the sea provides it (a wake's sea without its
    // Kelvin waves), since <f> is that sea's mean; otherwise the sea's slope. With the wake
    // fields q is q(E) and foam, which does not follow the wind's slopes, adds its coverage
    // independently: p = 1 - (1 - p)(1 - f), whose mean is q_p.
    __global__ void __launch_bounds__(kScanThreads)
        breaker_slots_kernel(PatchConstants constants, BlockScratch scratch) {
      __shared__ int totals[kWarpSize];
      __shared__ int running;
      const int slot = blockIdx.x;
      const std::int64_t patches = constants.grid.patches;
      const std::int64_t slot_number = scratch.slot_number[slot];
      const double mean_weight = sqrt(constants.resolved_slope_variance / (2.0 * curf::kPi));
      const bool weighted = constants.resolved_slope_variance > kResolvedSlopeVarianceFloor;
      if (threadIdx.x == 0) running = 0;
      __syncthreads();

      for (std::int64_t base = 0; base < patches; base += kScanThreads) {
        const std::int64_t patch = base + threadIdx.x;
        int present = 0;
        if (patch < patches) {
          const float* fields =
              scratch.fields + ((scratch.rows + slot) * patches + patch) * scratch.columns;
          const int slope_column =
              constants.columns.ambient_slope >= 0 ? constants.columns.ambient_slope : kColumnSlope;
          const double along_wind = fields[slope_column] * constants.wind_unit[0] +
                                    fields[slope_column + 1] * constants.wind_unit[1];
          const double weight = along_wind < 0.0 ? -along_wind : 0.0;
          const PatchSurface surface = surface_at(constants.columns, fields);
          const double ambient =
              surface.elasticity_n_m > 0.0f
                  ? surface_parameters(constants.tables, surface.elasticity_n_m).breaking_fraction
                  : constants.breaking_fraction;
          double probability = weighted ? fmin(1.0, ambient * weight / mean_weight) : ambient;
          if (surface.foam_coverage > 0.0f)
            probability = table_detail::combined_coverage(probability, surface.foam_coverage);
          const RngKey key = rng::make_key(constants.seed,
                                           constants.breaker_namespace,
                                           static_cast<std::uint64_t>(patch));
          rng::DrawIndex index{};
          float uniform = 1.0f;
          if (rng::make_index(slot_number, 0, 0, index) && rng::uniform(key, index, uniform))
            present = static_cast<double>(uniform) < probability ? 1 : 0;
        }
        const int inclusive = block_inclusive_sum(present, totals);
        const int entry = running + inclusive - present;
        if (patch < patches)
          scratch.pool_index[slot * patches + patch] =
              present && entry < constants.pool ? entry : -1;
        __syncthreads();
        if (threadIdx.x == kScanThreads - 1) running += inclusive;
        __syncthreads();
      }
      if (threadIdx.x == 0) scratch.slot_count[slot] = running;
    }

    // A complex Gaussian CN(0, 1) draw keyed by (seed, patch, component, transmission).
    __device__ float2 speckle_draw(RngKey key, std::int64_t transmission_id, int component) {
      rng::DrawIndex index{};
      float even = 0.0f;
      float odd = 0.0f;
      if (!rng::make_index(transmission_id, static_cast<std::uint64_t>(component), 0, index) ||
          !rng::normal_pair(key, index, even, odd))
        return {0.0f, 0.0f};
      return {even * kHalfRoot, odd * kHalfRoot};
    }

    // The facet of a patch in the look frame (x along the horizontal look, radar to cell):
    // local incidence, the Bragg azimuth shift delta and the polarization rotation sin^2(psi).
    struct Facet {
      bool visible;
      double incidence_rad;
      double azimuth_shift_rad;
      double rotation;
    };

    __device__ Facet
    facet_of(double sine, double cosine, double nominal_rad, double zx, double zy) {
      const double norm2 = 1.0 + zx * zx + zy * zy;
      const double projection = cosine + zx * sine;  // |N| cos(theta_l)
      if (!(projection > 0.0)) return {false, nominal_rad, 0.0, 0.0};
      const double plane = sine - cosine * zx;
      return {true,
              acos(fmin(1.0, projection / sqrt(norm2))),
              atan2(-projection * zy / norm2, sine - projection * zx / norm2),
              zy == 0.0 ? 0.0 : zy * zy / (plane * plane + zy * zy)};
    }

    struct CarrierOutputs {
      double* position;
      float* velocity;
      c64* amplitude;
      float* path_correction;
      std::int64_t carriers;
    };

    __device__ void write_carrier(const CarrierOutputs& out,
                                  std::int64_t row,
                                  std::int64_t carrier,
                                  const double (&position)[3],
                                  const double (&velocity)[3],
                                  float2 common,
                                  float hh,
                                  float vv,
                                  bool hidden,
                                  float path_correction_m) {
      const std::int64_t cell = row * out.carriers + carrier;
      for (int axis = 0; axis < 3; ++axis) {
        out.position[3 * cell + axis] = position[axis];
        out.velocity[3 * cell + axis] = static_cast<float>(velocity[axis]);
      }
      out.amplitude[2 * cell] = hidden ? c64(0.0f, 0.0f) : c64(hh * common.x, hh * common.y);
      out.amplitude[2 * cell + 1] = hidden ? c64(0.0f, 0.0f) : c64(vv * common.x, vv * common.y);
      if (out.path_correction) out.path_correction[cell] = path_correction_m;
    }

    __device__ float root(float value) { return sqrtf(fmaxf(value, 0.0f)); }

    // One row's sea sample at a patch (BlockScratch::fields), widened to FP64.
    struct PatchSample {
      double elevation;
      double slope[2];
      double orbital[3];
      double displacement[2];
      double jacobian;
      double divergence;
    };

    __device__ __forceinline__ PatchSample sample_at(const float* fields) {
      return {fields[kColumnElevation],
              {fields[kColumnSlope], fields[kColumnSlope + 1]},
              {fields[kColumnVelocity], fields[kColumnVelocity + 1], fields[kColumnVelocity + 2]},
              {fields[kColumnDisplacement], fields[kColumnDisplacement + 1]},
              fields[kColumnJacobian],
              fields[kColumnDivergence]};
    }

    // The look of one row at a patch's particle, monostatic from the TX: the nominal
    // incidence, the horizontal look direction, the azimuth from the wind, and the facet that the
    // resolved slope tilts into the look frame.
    struct PatchLook {
      double range_m;
      double sine;  // of the nominal incidence
      double cosine;
      double nominal_rad;
      double horizontal_unit[2];
      double azimuth_rad;  // phi_h, from the wind
      Facet facet;
      float local_rad;  // the facet's local incidence and azimuth, for the table lookups
      float local_azimuth;
    };

    __device__ __forceinline__ PatchLook look_at(const PatchConstants& constants,
                                                 const double (&position)[3],
                                                 const double* tx_position,
                                                 const double (&slope)[2]) {
      double look[3];
      for (int axis = 0; axis < 3; ++axis) look[axis] = position[axis] - tx_position[axis];
      const double horizontal = hypot(look[0], look[1]);
      const double range = sqrt(horizontal * horizontal + look[2] * look[2]);
      PatchLook out;
      out.range_m = range;
      out.sine = horizontal / range;
      out.cosine = -look[2] / range;
      out.nominal_rad = atan2(horizontal, -look[2]);
      out.horizontal_unit[0] = look[0] / horizontal;
      out.horizontal_unit[1] = look[1] / horizontal;
      out.azimuth_rad =
          atan2(out.horizontal_unit[1], out.horizontal_unit[0]) - constants.wind_direction_rad;
      const double zx = slope[0] * out.horizontal_unit[0] + slope[1] * out.horizontal_unit[1];
      const double zy = -slope[0] * out.horizontal_unit[1] + slope[1] * out.horizontal_unit[0];
      out.facet = facet_of(out.sine, out.cosine, out.nominal_rad, zx, zy);
      out.local_rad = static_cast<float>(out.facet.incidence_rad);
      out.local_azimuth = static_cast<float>(out.azimuth_rad + out.facet.azimuth_shift_rad);
      return out;
    }

    __device__ __forceinline__ float2 rotate_phase(float2 value, double phase_rad) {
      double sine, cosine;
      sincos(phase_rad, &sine, &cosine);
      return {static_cast<float>(value.x * cosine - value.y * sine),
              static_cast<float>(value.x * sine + value.y * cosine)};
    }

    // The range change of the patch's virtual drift U (t - reference_ns). The td phase references
    // the sea epoch so a rebuilt dwell keeps its phase; the fd path correction references the
    // collection start so the drift never becomes a footprint offset. The range difference affects
    // propagation while the sampled patch footprint stays in place.
    __device__ __forceinline__ double current_range_delta(const PatchConstants& constants,
                                                          std::int64_t reference_ns,
                                                          const BlockInputs& block,
                                                          int row,
                                                          const PatchLook& look,
                                                          const double (&position)[3]) {
      if (constants.current_mps[0] == 0 && constants.current_mps[1] == 0) return 0;
      const double elapsed_s =
          static_cast<double>(block.epoch_ns - reference_ns) * 1e-9 + block.tx_time[row];
      const double dx = constants.current_mps[0] * elapsed_s;
      const double dy = constants.current_mps[1] * elapsed_s;
      const double* tx = block.tx_position + 3 * row;
      const double x = position[0] - tx[0];
      const double y = position[1] - tx[1];
      const double z = position[2] - tx[2];
      const double displaced_range = hypot(hypot(x + dx, y + dy), z);
      return (dx * (2 * x + dx) + dy * (2 * y + dy)) / (look.range_m + displaced_range);
    }

    // The Bragg line, LOS c_B(k_B) sin(theta_n), k_B = 2 k_r sin(theta_l), held at the Bragg
    // band's edge k_r / 4 so a near-normal facet keeps a finite speed. Advances the toward and
    // away phases over step_s and returns c_B.
    __device__ __forceinline__ double advance_bragg_phase(double k_radar,
                                                          const PatchLook& look,
                                                          double step_s,
                                                          double (&bragg_phase)[2]) {
      const double bragg_k =
          fmax(2.0 * k_radar * sin(look.facet.incidence_rad), kTiltBandRatio * k_radar);
      const double bragg_speed = sea_surface::capillary_gravity_frequency_rad_s(bragg_k) / bragg_k;
      const double bragg_phase_rate = 2.0 * k_radar * bragg_speed * look.sine;
      bragg_phase[0] = remainder(bragg_phase[0] + bragg_phase_rate * step_s, kTwoPi);
      bragg_phase[1] = remainder(bragg_phase[1] - bragg_phase_rate * step_s, kTwoPi);
      return bragg_speed;
    }

    // The modulation: db/dt = -r b + S D, exact for D linear between pulses, (r, S) at this pulse.
    // The start is b_0 = S r D / (r^2 + Omega^2), Omega^2 of the resolved band. It is the
    // quasi-static S D / r for r >> Omega and the in-phase part of the periodic steady state of a
    // wave at Omega, bounded by |S D| / (2 Omega) for any r. Where r < Omega / 10 (the
    // against-wind ripples, relaxing over hours) b is 0 at every pulse. Advances b of both Bragg
    // directions and gives their power factors sqrt(max(0, 1 + b)).
    __device__ __forceinline__ void advance_modulation(const PatchConstants& constants,
                                                       const PatchLook& look,
                                                       bool first,
                                                       double step_s,
                                                       double divergence,
                                                       double previous_divergence,
                                                       double (&modulation)[2],
                                                       double (&modulation_factor)[2]) {
      for (int direction = 0; direction < 2; ++direction) {
        const ModulationCoefficients coefficients =
            look.facet.visible ? sea_clutter::modulation(constants.tables,
                                                         look.local_rad,
                                                         look.local_azimuth,
                                                         static_cast<Component>(direction))
                               : ModulationCoefficients{0.0f, 0.0f};
        const double rate = coefficients.rate_per_s;
        const double forcing = coefficients.forcing;
        double& b = modulation[direction];
        const double frequency_sq = constants.long_wave_frequency_sq;
        if (!(rate > 0.0) || 100.0 * rate * rate < frequency_sq) {
          b = 0.0;
        } else if (first) {
          b = forcing * divergence * rate / (rate * rate + frequency_sq);
        } else {
          const double decay = rate * step_s;
          double weight_previous = 0.0;
          double weight_current = 0.0;
          if (step_s > 0.0) {
            weight_current = (decay + expm1(-decay)) / (rate * rate * step_s);
            weight_previous = -expm1(-decay) / rate - weight_current;
          }
          b = exp(-decay) * b +
              forcing * (weight_previous * previous_divergence + weight_current * divergence);
        }
        modulation_factor[direction] = sqrt(fmax(0.0, 1.0 + b));
      }
    }

    // AR(1) speckle, rho = exp(-dt / tau_c), tau_c = lambda / (2 sqrt(2) pi sigma_v) with
    // sigma_v the unresolved LOS velocity spread at the nominal look. Draws each component's
    // innovation for the row's transmission.
    __device__ __forceinline__ void advance_speckle(const PatchConstants& constants,
                                                    const PatchLook& look,
                                                    RngKey key,
                                                    std::int64_t transmission,
                                                    bool first,
                                                    double step_s,
                                                    float2 (&speckle)[kSpeckleComponents]) {
      const double c = cos(look.azimuth_rad);
      const double s = sin(look.azimuth_rad);
      const double* variance = constants.unresolved_velocity_variance;
      const double los_variance =
          look.sine * look.sine * (variance[0] * c * c + variance[1] * s * s) +
          look.cosine * look.cosine * variance[2];
      const double decorrelation = 2.0 * sqrt(2.0) * curf::kPi * sqrt(fmax(los_variance, 0.0)) /
                                   constants.wavelength_m * step_s;
      const double rho = first ? 0.0 : exp(-decorrelation);
      const double innovation = first ? 1.0 : sqrt(-expm1(-2.0 * decorrelation));
      for (int component = 0; component < kSpeckleComponents; ++component) {
        const float2 draw = speckle_draw(key, transmission, component);
        speckle[component] = {static_cast<float>(rho * speckle[component].x + innovation * draw.x),
                              static_cast<float>(rho * speckle[component].y + innovation * draw.y)};
      }
    }

    // The calibrated powers of a look (sigma0_tables.hpp): the calibration factors at the nominal
    // look, and each Bragg direction's and the specular section at the facet's local look with
    // the patch's wake fields, each clamped at 0.
    struct PatchSections {
      CalibrationFactors factors[kPolCount];
      float bragg[kPolCount][2];
      float specular;
    };

    __device__ __forceinline__ PatchSections sections_at(const TableView& tables,
                                                         const PatchLook& look,
                                                         const PatchSurface& surface) {
      PatchSections out;
      for (int pol = 0; pol < kPolCount; ++pol)
        out.factors[pol] = calibration(tables,
                                       static_cast<float>(look.nominal_rad),
                                       static_cast<float>(look.azimuth_rad),
                                       static_cast<Pol>(pol));
      if (table_detail::clean(surface)) {
        for (int pol = 0; pol < kPolCount; ++pol)
          for (int direction = 0; direction < 2; ++direction)
            out.bragg[pol][direction] = fmaxf(sigma0(tables,
                                                     look.local_rad,
                                                     look.local_azimuth,
                                                     static_cast<Pol>(pol),
                                                     static_cast<Component>(direction)),
                                              0.0f);
        out.specular =
            fmaxf(sigma0(tables, look.local_rad, look.local_azimuth, Pol::hh, Component::specular),
                  0.0f);
        return out;
      }

      // The film's parameters once per patch; both polarizations of a direction share rho's
      // spectra (sigma0 with a PatchSurface, component by component, gives the same values).
      const float marker = table_detail::non_finite_marker(look.local_rad, look.local_azimuth);
      const float incidence = table_detail::table_incidence_rad(look.local_rad);
      const SurfaceParameters parameters = surface_parameters(tables, surface.elasticity_n_m);
      for (int direction = 0; direction < 2; ++direction) {
        float bragg[kPolCount];
        table_detail::patch_bragg(tables,
                                  parameters,
                                  surface,
                                  incidence,
                                  look.local_azimuth,
                                  direction,
                                  bragg);
        for (int pol = 0; pol < kPolCount; ++pol)
          out.bragg[pol][direction] = fmaxf(marker != 0.0f ? marker : bragg[pol], 0.0f);
      }
      const float specular = table_detail::patch_component(tables,
                                                           parameters,
                                                           surface,
                                                           incidence,
                                                           look.local_azimuth,
                                                           Pol::hh,
                                                           Component::specular);
      out.specular = fmaxf(marker != 0.0f ? marker : specular, 0.0f);
      return out;
    }

    // The patch's three carriers of one row: Bragg toward and away (the rotation in amplitude,
    // the modulation and the Bragg phase) and specular, each with its own speckle. They sit at the
    // particle and move with its orbital velocity, the Bragg ones -/+ c_B along the look.
    __device__ __forceinline__ void write_patch_carriers(
        const PatchConstants& constants,
        const CarrierOutputs& out,
        int row,
        std::int64_t patch,
        const double (&position)[3],
        const double (&orbital)[3],
        const PatchLook& look,
        const PatchSections& sections,
        float area_root,
        const double (&modulation_factor)[2],
        double bragg_speed,
        const double (&bragg_phase)[2],
        double current_phase_rad,
        float path_correction_m,
        const float2 (&speckle)[kSpeckleComponents],
        bool hidden) {
      const float rotation = static_cast<float>(look.facet.rotation);
      const double specular_velocity[3] = {orbital[0], orbital[1], orbital[2]};
      const double toward_velocity[3] = {orbital[0] - bragg_speed * look.horizontal_unit[0],
                                         orbital[1] - bragg_speed * look.horizontal_unit[1],
                                         orbital[2]};
      const double away_velocity[3] = {orbital[0] + bragg_speed * look.horizontal_unit[0],
                                       orbital[1] + bragg_speed * look.horizontal_unit[1],
                                       orbital[2]};
      const double* velocities[kCarriersPerPatch] = {toward_velocity,
                                                     away_velocity,
                                                     specular_velocity};
      for (int carrier = 0; carrier < kCarriersPerPatch; ++carrier) {
        float amplitude[kPolCount] = {0.0f, 0.0f};
        const bool enabled = carrier < 2 ? constants.bragg : constants.specular;
        if (look.facet.visible && enabled) {
          for (int pol = 0; pol < kPolCount; ++pol) {
            const float polarized = root(sections.factors[pol].polarized);
            amplitude[pol] = carrier < 2
                                 ? polarized *
                                       ((1.0f - rotation) * root(sections.bragg[pol][carrier]) +
                                        rotation * root(sections.bragg[1 - pol][carrier])) *
                                       area_root * static_cast<float>(modulation_factor[carrier])
                                 : polarized * root(sections.specular) * area_root;
          }
        }
        float2 common = constants.speckle ? speckle[carrier] : make_float2(1.0f, 0.0f);
        if (carrier < 2)
          common = rotate_phase(common, bragg_phase[carrier] + current_phase_rad);
        else if (current_phase_rad != 0)
          common = rotate_phase(common, current_phase_rad);
        double carrier_velocity[3];
        for (int axis = 0; axis < 3; ++axis) carrier_velocity[axis] = velocities[carrier][axis];
        write_carrier(out,
                      row,
                      kCarriersPerPatch * patch + carrier,
                      position,
                      carrier_velocity,
                      common,
                      amplitude[0],
                      amplitude[1],
                      hidden,
                      path_correction_m);
      }
    }

    // A breaker present at the patch in the row's slot moves at u_b along the wind
    // from the patch's surface position since the slot start, into its pool entry; sigma_wb at
    // the nominal look.
    __device__ __forceinline__ void write_breaker(const PatchConstants& constants,
                                                  const BlockScratch& scratch,
                                                  const CarrierOutputs& out,
                                                  int row,
                                                  std::int64_t patch,
                                                  const double (&position)[3],
                                                  const double (&orbital)[3],
                                                  const PatchLook& look,
                                                  const CalibrationFactors (&factors)[kPolCount],
                                                  const PatchSurface& surface,
                                                  float area_root,
                                                  float2 speckle,
                                                  double current_phase_rad,
                                                  float path_correction_m,
                                                  bool hidden) {
      const int slot = scratch.slot_of_row[row];
      const int entry = scratch.pool_index[slot * constants.grid.patches + patch];
      if (entry < 0) return;
      const double elapsed_s =
          static_cast<double>(scratch.time_ns[row] -
                              breaker_slot_start_ns(scratch.slot_number[slot])) *
          1e-9;
      const double drift_m = constants.breaker_speed_mps * elapsed_s;
      const double breaker_position[3] = {position[0] + drift_m * constants.wind_unit[0],
                                          position[1] + drift_m * constants.wind_unit[1],
                                          position[2]};
      const double breaker_velocity[3] = {
          orbital[0] + constants.breaker_speed_mps * constants.wind_unit[0],
          orbital[1] + constants.breaker_speed_mps * constants.wind_unit[1],
          orbital[2]};
      const float nominal = static_cast<float>(look.nominal_rad);
      const float azimuth = static_cast<float>(look.azimuth_rad);
      float breaker_section = 0.0f;
      if (!table_detail::clean(surface)) {
        // sigma_wb of the patch's film, bubbles and foam (the breaking component over q_p).
        const float marker = table_detail::non_finite_marker(nominal, azimuth);
        breaker_section = marker != 0.0f
                              ? marker
                              : table_detail::breaker_section(
                                    constants.tables,
                                    surface_parameters(constants.tables, surface.elasticity_n_m),
                                    surface,
                                    table_detail::table_incidence_rad(nominal),
                                    azimuth);
      } else if (constants.breaking_fraction > 0.0) {
        breaker_section = sigma0(constants.tables, nominal, azimuth, Pol::hh, Component::breaking) /
                          static_cast<float>(constants.breaking_fraction);
      }
      float amplitude[kPolCount];
      for (int pol = 0; pol < kPolCount; ++pol)
        amplitude[pol] = root(factors[pol].breaking * breaker_section) * area_root;
      float2 common = constants.speckle ? speckle : make_float2(1.0f, 0.0f);
      if (current_phase_rad != 0) common = rotate_phase(common, current_phase_rad);
      write_carrier(out,
                    row,
                    kCarriersPerPatch * constants.grid.patches + entry,
                    breaker_position,
                    breaker_velocity,
                    common,
                    amplitude[0],
                    amplitude[1],
                    hidden,
                    path_correction_m);
    }

    // One thread per patch, rows in pulse order: the patch's sample and look, its recursions
    // (Bragg phase, modulation, speckle), then its carriers and any breaker.
    __global__ void patch_kernel(PatchConstants constants,
                                 BlockInputs block,
                                 BlockScratch scratch,
                                 PatchState state,
                                 CarrierOutputs out) {
      const std::int64_t patch = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      const PatchGrid& grid = constants.grid;
      if (patch >= grid.patches) return;
      const double label_x = grid.first_x_m + static_cast<double>(patch % grid.nx) * grid.spacing_m;
      const double label_y = grid.first_y_m + static_cast<double>(patch / grid.nx) * grid.spacing_m;
      const double area_scale = grid.spacing_m * grid.spacing_m;
      const RngKey key = rng::make_key(constants.seed,
                                       constants.speckle_namespace,
                                       static_cast<std::uint64_t>(patch));
      // The carriers are relative to the block anchor, which the gather keeps for every
      // sub-batch; the grid and the sea's samples stay relative to the mechanism's anchor. The
      // offset is formed in FP64.
      double block_offset[3];
      for (int axis = 0; axis < 3; ++axis)
        block_offset[axis] = block.block_anchor[axis] - constants.anchor_m[axis];

      float2 speckle[kSpeckleComponents];
      for (int component = 0; component < kSpeckleComponents; ++component)
        speckle[component] = {state.speckle[2 * (kSpeckleComponents * patch + component)],
                              state.speckle[2 * (kSpeckleComponents * patch + component) + 1]};
      double bragg_phase[2] = {state.bragg_phase_rad[2 * patch],
                               state.bragg_phase_rad[2 * patch + 1]};
      double modulation[2] = {state.modulation[2 * patch], state.modulation[2 * patch + 1]};
      double previous_divergence = state.divergence[patch];
      bool has_previous = *state.has_previous != 0;
      std::int64_t previous_ns = *state.previous_ns;
      unsigned long long folded = 0;
      unsigned long long clamped = 0;

      for (int row = 0; row < scratch.rows; ++row) {
        const float* fields = scratch.fields + (row * grid.patches + patch) * scratch.columns;
        const PatchSample sample = sample_at(fields);
        const PatchSurface surface = surface_at(constants.columns, fields);
        const bool first = !has_previous;
        const double step_s =
            has_previous
                ? static_cast<double>(larger(scratch.time_ns[row] - previous_ns, std::int64_t{0})) *
                      1e-9
                : 0.0;

        // The patch's particle at grid + displacement + elevation, relative to the block
        // anchor, seen from the TX.
        const double position[3] = {label_x + sample.displacement[0] - block_offset[0],
                                    label_y + sample.displacement[1] - block_offset[1],
                                    sample.elevation - block_offset[2]};
        const PatchLook look =
            look_at(constants, position, block.tx_position + 3 * row, sample.slope);
        const double range_delta = current_range_delta(
            constants,
            out.path_correction ? constants.delay_epoch_ns : constants.current_epoch_ns,
            block,
            row,
            look,
            position);
        const float path_correction_m = static_cast<float>(2 * range_delta);
        const double current_phase_rad =
            out.path_correction || range_delta == 0
                ? 0
                : -2 * kTwoPi * block.carrier_hz[row] * range_delta / curf::kSpeedOfLight;

        // sigma0 Delta^2 max(J, J_floor); folding is counted, never used otherwise.
        folded += sample.jacobian <= 0.0;
        clamped += sample.jacobian < kJacobianFloor;
        const float area_root =
            static_cast<float>(sqrt(area_scale * fmax(sample.jacobian, kJacobianFloor)));

        const double bragg_speed =
            advance_bragg_phase(constants.radar_wavenumber_rad_m, look, step_s, bragg_phase);
        double modulation_factor[2] = {1.0, 1.0};
        if (constants.modulation) {
          advance_modulation(constants,
                             look,
                             first,
                             step_s,
                             sample.divergence,
                             previous_divergence,
                             modulation,
                             modulation_factor);
          previous_divergence = sample.divergence;
        }
        if (constants.speckle)
          advance_speckle(constants, look, key, block.transmission_id[row], first, step_s, speckle);

        const PatchSections sections = sections_at(constants.tables, look, surface);
        // A hull hides the patch-row; only the written amplitudes change.
        const bool hidden =
            scratch.hull_hidden != nullptr && scratch.hull_hidden[row * grid.patches + patch] != 0;
        write_patch_carriers(constants,
                             out,
                             row,
                             patch,
                             position,
                             sample.orbital,
                             look,
                             sections,
                             area_root,
                             modulation_factor,
                             bragg_speed,
                             bragg_phase,
                             current_phase_rad,
                             path_correction_m,
                             speckle,
                             hidden);
        if (constants.breaking && scratch.slots > 0)
          write_breaker(constants,
                        scratch,
                        out,
                        row,
                        patch,
                        position,
                        sample.orbital,
                        look,
                        sections.factors,
                        surface,
                        area_root,
                        speckle[kSpeckleComponents - 1],
                        current_phase_rad,
                        path_correction_m,
                        hidden);

        previous_ns = scratch.time_ns[row];
        has_previous = true;
      }

      for (int component = 0; component < kSpeckleComponents; ++component) {
        state.speckle[2 * (kSpeckleComponents * patch + component)] = speckle[component].x;
        state.speckle[2 * (kSpeckleComponents * patch + component) + 1] = speckle[component].y;
      }
      for (int direction = 0; direction < 2; ++direction) {
        state.bragg_phase_rad[2 * patch + direction] = bragg_phase[direction];
        state.modulation[2 * patch + direction] = modulation[direction];
      }
      state.divergence[patch] = static_cast<float>(previous_divergence);
      if (folded) atomicAdd(&state.diagnostics[kFoldedEvaluations], folded);
      if (clamped) atomicAdd(&state.diagnostics[kClampedEvaluations], clamped);
      if (scratch.rows > 0)
        atomicAdd(&state.diagnostics[kEvaluations], static_cast<unsigned long long>(scratch.rows));
    }

    __global__ void pool_padding_kernel(PatchConstants constants,
                                        const double* block_anchor,
                                        BlockScratch scratch,
                                        PatchState state,
                                        CarrierArrays carriers) {
      const std::int64_t rows = scratch.rows;
      const std::int64_t pool = constants.pool;
      const std::int64_t first_entry = kCarriersPerPatch * constants.grid.patches;
      const std::int64_t count = larger(larger(rows * pool, constants.carriers), rows);
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      const bool placed = constants.breaking && scratch.slots > 0;
      // An unused entry sits at the region center (relative to the block anchor) with zero
      // amplitude and velocity: a surface point like the patches. At the block anchor it could be
      // under the radar, where the polarized projection's H/V basis is singular (NaN times 0).
      double idle[3];
      for (int axis = 0; axis < 3; ++axis)
        idle[axis] = constants.anchor_m[axis] - block_anchor[axis];
      auto* position = static_cast<double*>(carriers.entry_pos.data);
      auto* velocity = static_cast<float*>(carriers.velocity.data);
      auto* amplitude = static_cast<c64*>(carriers.amplitude.data);
      auto* path_correction = static_cast<float*>(carriers.internal_path.data);
      for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           index < count;
           index += stride) {
        if (index < rows * pool) {
          const std::int64_t row = index / pool;
          const std::int64_t entry = index % pool;
          const std::int64_t present = placed ? scratch.slot_count[scratch.slot_of_row[row]] : 0;
          if (entry >= (present < pool ? present : pool)) {
            const std::int64_t cell = row * constants.carriers + first_entry + entry;
            for (int axis = 0; axis < 3; ++axis) {
              position[3 * cell + axis] = idle[axis];
              velocity[3 * cell + axis] = 0.0f;
            }
            amplitude[2 * cell] = c64(0.0f, 0.0f);
            amplitude[2 * cell + 1] = c64(0.0f, 0.0f);
            if (path_correction) path_correction[cell] = 0.0f;
          }
        }
        if (index < constants.carriers) {
          static_cast<std::int64_t*>(carriers.instance_id.data)[index] = 0;
          static_cast<std::uint16_t*>(carriers.class_id.data)[index] = 0;
          static_cast<std::uint8_t*>(carriers.bounce_order.data)[index] = 1;
        }
        if (index < rows && placed) {
          const std::int64_t present = scratch.slot_count[scratch.slot_of_row[index]];
          if (present > pool)
            atomicAdd(&state.diagnostics[kDroppedBreakers],
                      static_cast<unsigned long long>(present - pool));
        }
        if (index == 0) {
          for (int axis = 0; axis < 3; ++axis)
            static_cast<double*>(carriers.anchor.data)[axis] = block_anchor[axis];
          if (rows > 0) {
            *state.previous_ns = scratch.time_ns[rows - 1];
            *state.has_previous = 1;
          }
        }
      }
    }

    // One block per task: 0 the breaker speed, 1 B_K's orbital-velocity variances over
    // [join_k, k_r / 4), both int int ... dphi d ln k at the patch tables' wind.
    __global__ void short_wave_statistics_kernel(const SurfaceParameters* parameters,
                                                 sea_surface::KhccTransitionTable transition,
                                                 sea_surface::KhccBreakingSourceTable source,
                                                 double k_radar,
                                                 double join_k,
                                                 ShortWaveStatistics* out) {
      __shared__ double partial[3][kThreadsPerBlock];
      const int task = blockIdx.x;
      const sea_surface::KhccSpectrum spectrum{
          {parameters->friction_velocity_mps, parameters->roughness_length_m},
          transition,
          0.0,
          source};
      const double breaking_limit =
          fmin(kBreakingRadarRatio * k_radar, sea_surface::kSpectralBreakingWavenumber_rad_m);
      const double low = task == 0 ? log(kBreakingLowerRatio * breaking_limit) : log(join_k);
      const double high = task == 0 ? log(breaking_limit) : log(kTiltBandRatio * k_radar);
      const int panels =
          high > low ? max(1, static_cast<int>(ceil((high - low) / kStatisticsPanelWidth))) : 0;
      const double panel_width = panels > 0 ? (high - low) / panels : 0.0;
      const double angle_step = kTwoPi / kStatisticsAngles;

      double sums[3] = {0.0, 0.0, 0.0};
      for (int item = threadIdx.x; item < panels * 8; item += blockDim.x) {
        const int panel = item / 8;
        const int node = item % 8;
        const double u = low + (panel + 0.5) * panel_width + 0.5 * panel_width * kGaussNodes[node];
        const double weight = 0.5 * panel_width * kGaussWeights[node] * angle_step;
        const double k = exp(u);
        const sea_surface::KhccWaveState wave = spectrum.wave(k);
        const double omega = sea_surface::capillary_gravity_frequency_rad_s(k);
        const double speed = sqrt(curf::kStandardGravity / k);
        const double velocity_scale = omega * omega / (k * k);
        for (int angle = 0; angle < kStatisticsAngles; ++angle) {
          const double phi = -curf::kPi + (angle + 0.5) * angle_step;
          const double saturation = sea_surface::KhccSpectrum::saturation(wave, phi);
          const double c = cos(phi);
          if (task == 0) {
            const double growth = wave.growth * sea_surface::khcc_directional_spreading(phi);
            if (growth > 0.0) {
              sums[0] += weight * growth * saturation * speed * c;
              sums[1] += weight * growth * saturation;
            }
          } else {
            const double s = sin(phi);
            sums[0] += weight * velocity_scale * saturation * c * c;
            sums[1] += weight * velocity_scale * saturation * s * s;
            sums[2] += weight * velocity_scale * saturation;
          }
        }
      }

      for (int sum = 0; sum < 3; ++sum) partial[sum][threadIdx.x] = sums[sum];
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride)
          for (int sum = 0; sum < 3; ++sum)
            partial[sum][threadIdx.x] += partial[sum][threadIdx.x + stride];
        __syncthreads();
      }
      if (threadIdx.x != 0) return;
      if (task == 0) {
        out->breaker_speed_mps = partial[1][0] > 0.0 ? 0.25 * partial[0][0] / partial[1][0] : 0.0;
      } else {
        for (int sum = 0; sum < 3; ++sum) out->velocity_variance[sum] = partial[sum][0];
      }
    }
  }  // namespace

  ScratchLayout scratch_layout(std::int64_t rows,
                               std::int64_t slots,
                               std::int64_t patches,
                               std::int32_t columns,
                               bool sample_rows) noexcept {
    ScratchLayout layout{};
    const std::size_t row_count = static_cast<std::size_t>(rows);
    const std::size_t slot_count = static_cast<std::size_t>(slots);
    const std::size_t points = (row_count + slot_count) * static_cast<std::size_t>(patches);
    const std::size_t sampled = sample_rows ? points : 0;
    const auto reserve = [&layout](std::size_t bytes) {
      const std::size_t offset = layout.bytes;
      layout.bytes += aligned(bytes);
      return offset;
    };
    layout.times = reserve(sizeof(double) * (row_count + slot_count));
    layout.time_ns = reserve(sizeof(std::int64_t) * row_count);
    layout.row_slot = reserve(sizeof(std::int64_t) * row_count);
    layout.first_in_slot = reserve(sizeof(std::int32_t) * row_count);
    layout.slot_of_row = reserve(sizeof(std::int32_t) * row_count);
    layout.slot_number = reserve(sizeof(std::int64_t) * slot_count);
    layout.points = reserve(sizeof(float) * 3 * sampled);
    layout.time_index = reserve(sizeof(std::uint32_t) * sampled);
    layout.fields = reserve(sizeof(float) * static_cast<std::size_t>(columns) * points);
    layout.pool_index =
        reserve(sizeof(std::int32_t) * slot_count * static_cast<std::size_t>(patches));
    layout.slot_count = reserve(sizeof(std::int32_t) * slot_count);
    return layout;
  }

  BlockScratch carve_scratch(void* workspace,
                             const ScratchLayout& layout,
                             std::int32_t rows,
                             std::int32_t slots,
                             std::int32_t columns) noexcept {
    char* base = static_cast<char*>(workspace);
    return {rows,
            slots,
            reinterpret_cast<double*>(base + layout.times),
            reinterpret_cast<std::int64_t*>(base + layout.time_ns),
            reinterpret_cast<std::int64_t*>(base + layout.row_slot),
            reinterpret_cast<std::int32_t*>(base + layout.first_in_slot),
            reinterpret_cast<std::int32_t*>(base + layout.slot_of_row),
            reinterpret_cast<std::int64_t*>(base + layout.slot_number),
            reinterpret_cast<float*>(base + layout.points),
            reinterpret_cast<std::uint32_t*>(base + layout.time_index),
            reinterpret_cast<float*>(base + layout.fields),
            reinterpret_cast<std::int32_t*>(base + layout.pool_index),
            reinterpret_cast<std::int32_t*>(base + layout.slot_count),
            nullptr,
            columns};
  }

  Status launch_block_times(const BlockInputs& block,
                            const BlockScratch& scratch,
                            cudaStream_t stream) noexcept {
    if (scratch.rows == 0) return success();
    block_times_kernel<<<1, kThreadsPerBlock, 0, stream>>>(block, scratch);
    return launch_status();
  }

  Status launch_sample_points(const PatchGrid& grid,
                              const BlockScratch& scratch,
                              cudaStream_t stream) noexcept {
    const std::int64_t count =
        static_cast<std::int64_t>(scratch.rows + scratch.slots) * grid.patches;
    if (count == 0) return success();
    sample_points_kernel<<<blocks_for(count), kThreadsPerBlock, 0, stream>>>(grid, scratch);
    return launch_status();
  }

  Status launch_knot_points(const PatchGrid& grid,
                            float* points,
                            std::uint32_t* time_index,
                            cudaStream_t stream) noexcept {
    if (grid.patches == 0) return success();
    knot_points_kernel<<<blocks_for(grid.patches), kThreadsPerBlock, 0, stream>>>(grid,
                                                                                  points,
                                                                                  time_index);
    return launch_status();
  }

  Status launch_knot_times(const KnotTimes& times, double* table, cudaStream_t stream) noexcept {
    if (times.count <= 0) return success();
    if (times.count > kMaxKnotSlots)
      return failure(StatusCode::invalid_argument, "sea clutter knot times exceed one launch");
    knot_times_kernel<<<1, kMaxKnotSlots, 0, stream>>>(times, table);
    return launch_status();
  }

  Status launch_interpolate_knots(const float* knots,
                                  std::int64_t patches,
                                  const KnotEntries& entries,
                                  float* fields,
                                  cudaStream_t stream) noexcept {
    if (entries.count <= 0 || patches == 0) return success();
    if (entries.count > kKnotLaunchEntries || knots == nullptr || fields == nullptr)
      return failure(StatusCode::invalid_argument,
                     "sea clutter interpolation needs knots, fields and at most 64 entries");
    const std::int64_t count = static_cast<std::int64_t>(entries.count) * patches;
    interpolate_knots_kernel<<<blocks_for(count), kThreadsPerBlock, 0, stream>>>(knots,
                                                                                 patches,
                                                                                 entries,
                                                                                 fields);
    return launch_status();
  }

  Status launch_breaker_slots(const PatchConstants& constants,
                              const BlockScratch& scratch,
                              cudaStream_t stream) noexcept {
    if (scratch.slots == 0) return success();
    breaker_slots_kernel<<<static_cast<unsigned>(scratch.slots), kScanThreads, 0, stream>>>(
        constants,
        scratch);
    return launch_status();
  }

  Status launch_patch_carriers(const PatchConstants& constants,
                               const BlockInputs& block,
                               const BlockScratch& scratch,
                               const PatchState& state,
                               const CarrierArrays& carriers,
                               cudaStream_t stream) noexcept {
    if (scratch.rows == 0) return success();
    const CarrierOutputs out{static_cast<double*>(carriers.entry_pos.data),
                             static_cast<float*>(carriers.velocity.data),
                             static_cast<c64*>(carriers.amplitude.data),
                             static_cast<float*>(carriers.internal_path.data),
                             constants.carriers};
    const unsigned blocks =
        static_cast<unsigned>((constants.grid.patches + kThreadsPerBlock - 1) / kThreadsPerBlock);
    patch_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(constants, block, scratch, state, out);
    return launch_status();
  }

  Status launch_pool_padding(const PatchConstants& constants,
                             const double* block_anchor,
                             const BlockScratch& scratch,
                             const PatchState& state,
                             const CarrierArrays& carriers,
                             cudaStream_t stream) noexcept {
    const std::int64_t count = std::max({static_cast<std::int64_t>(scratch.rows) * constants.pool,
                                         constants.carriers,
                                         static_cast<std::int64_t>(scratch.rows),
                                         std::int64_t{1}});
    pool_padding_kernel<<<blocks_for(count), kThreadsPerBlock, 0, stream>>>(constants,
                                                                            block_anchor,
                                                                            scratch,
                                                                            state,
                                                                            carriers);
    return launch_status();
  }

  Status launch_short_wave_statistics(const Sigma0Tables& tables,
                                      double radar_wavenumber_rad_m,
                                      double join_k_rad_m,
                                      ShortWaveStatistics* out,
                                      cudaStream_t stream) noexcept {
    const TableView view = tables.device_view();
    if (view.transition.cumulative == nullptr || view.parameters == nullptr || out == nullptr)
      return failure(StatusCode::invalid_argument,
                     "sea clutter statistics need built sigma0 tables");
    short_wave_statistics_kernel<<<2, kThreadsPerBlock, 0, stream>>>(view.parameters,
                                                                     view.transition,
                                                                     view.breaking_source,
                                                                     radar_wavenumber_rad_m,
                                                                     join_k_rad_m,
                                                                     out);
    return launch_status();
  }
}  // namespace curf::sea_clutter
