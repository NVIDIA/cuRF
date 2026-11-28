// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Shared tolerances, GPU helpers and realized seas of the low-rank second-order
 * checks (curf_ocean_surface_low_rank_test), and the declarations of every check that
 * low_rank_test.cpp dispatches.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "bound_waves_support.hpp"
#include "cascade/cascade_plan.hpp"
#include "cascade/initial_spectrum.hpp"
#include "evolution_support.hpp"
#include "low_rank_support.hpp"
#include "sampling/sea_surface.hpp"
#include "second_order/low_rank.hpp"
#include "spectrum/sea_inputs.hpp"
#include "spectrum/spectrum.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace low_rank_checks {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  namespace bound = ocean_surface_test::bound;
  namespace lr = ocean_surface_test::low_rank;
  using bound::Complex;
  using bound::FreeMode;
  using bound::LinearSea;
  using bound::Moments;
  using bound::SampleSummary;
  using bound::SingleTileCase;
  using bound::SingleTileSea;
  using support::CheckLog;
  using support::CudaStream;
  using support::DeviceArray;
  using support::format;
  using support::kPi;
  using support::kTwoPi;
  using support::Spectrum;

  // ---- Tolerances ----

  inline constexpr int kMaxRank = 64;               // rank 1..64
  inline constexpr int kDefaultRank = 8;            // default rank
  inline constexpr double kOffsetAgreement = 1e-9;  // o vs its formula, of its L1 scale (+ spread)
  inline constexpr double kStandardErrors = 4.0;
  inline constexpr double kHigherTerms = 10.0;  // x sigma_s^2: at c > 0
  inline constexpr int kQuadratureLogK = 128;   // 128 log-spaced k
  inline constexpr int kQuadratureTheta = 64;   // by 64 theta

  constexpr std::uint32_t surface_bit(os::SurfaceField field) {
    return 1u << static_cast<int>(field);
  }

  inline constexpr std::uint32_t kElevationAndSlopes = surface_bit(os::SurfaceField::elevation) |
                                                       surface_bit(os::SurfaceField::slope_x) |
                                                       surface_bit(os::SurfaceField::slope_y);

  constexpr int index_of(os::SurfaceField field) { return static_cast<int>(field); }

  using SurfaceHost = std::array<std::vector<float>, os::kSurfaceFieldCount>;

  // ---- GPU helpers ----

  inline bool create_surface(CheckLog& log,
                             os::SeaSurface& surface,
                             const os::SeaParameters& parameters,
                             cudaStream_t stream) {
    return support::quiet_status_ok(log, "SeaSurface::create", surface.create(parameters, stream));
  }

  inline bool evaluate_surface_grid(CheckLog& log,
                                    os::SeaSurface& surface,
                                    const curf::GridSpec& grid,
                                    double t_s,
                                    std::uint32_t mask,
                                    cudaStream_t stream,
                                    SurfaceHost& host,
                                    os::SurfaceStatistics* statistics) {
    const std::size_t count = static_cast<std::size_t>(grid.nx) * static_cast<std::size_t>(grid.ny);
    std::array<DeviceArray<float>, os::kSurfaceFieldCount> buffers;
    std::array<float*, os::kSurfaceFieldCount> pointers{};
    for (int index = 0; index < os::kSurfaceFieldCount; ++index) {
      if ((mask >> index) & 1u) {
        if (!buffers[index].allocate(log, count)) {
          return false;
        }
        pointers[index] = buffers[index].data();
      }
    }
    if (!support::quiet_status_ok(
            log,
            "SeaSurface::evaluate_grid",
            surface.evaluate_grid(grid, t_s, mask, pointers.data(), statistics, stream)) ||
        !support::cuda_ok(log, "synchronize", cudaStreamSynchronize(stream))) {
      return false;
    }
    for (int index = 0; index < os::kSurfaceFieldCount; ++index) {
      host[index].clear();
      if (((mask >> index) & 1u) && !bound::download(log, buffers[index], host[index])) {
        return false;
      }
    }
    return true;
  }

  inline bool evaluate_surface_points(CheckLog& log,
                                      os::SeaSurface& surface,
                                      const std::vector<double>& points_xy,
                                      const std::vector<double>& times_s,
                                      std::uint32_t mask,
                                      cudaStream_t stream,
                                      SurfaceHost& host,
                                      os::SurfaceStatistics* statistics) {
    const std::size_t count = times_s.size();
    // The times go to the device as a table of distinct times plus an index per point.
    const support::TimeTable table = support::time_table(times_s);
    const std::int32_t time_count = static_cast<std::int32_t>(table.times_s.size());
    DeviceArray<double> device_points;
    DeviceArray<double> device_times;
    DeviceArray<std::uint32_t> device_index;
    if (!device_points.allocate(log, points_xy.size()) ||
        !device_times.allocate(log, table.times_s.size()) ||
        !device_index.allocate(log, table.index.size()) ||
        !support::cuda_ok(log,
                          "copy points",
                          cudaMemcpyAsync(device_points.data(),
                                          points_xy.data(),
                                          points_xy.size() * sizeof(double),
                                          cudaMemcpyHostToDevice,
                                          stream)) ||
        !support::cuda_ok(log,
                          "copy the time table",
                          cudaMemcpyAsync(device_times.data(),
                                          table.times_s.data(),
                                          table.times_s.size() * sizeof(double),
                                          cudaMemcpyHostToDevice,
                                          stream)) ||
        !support::cuda_ok(log,
                          "copy the time index",
                          cudaMemcpyAsync(device_index.data(),
                                          table.index.data(),
                                          table.index.size() * sizeof(std::uint32_t),
                                          cudaMemcpyHostToDevice,
                                          stream))) {
      return false;
    }
    std::array<DeviceArray<float>, os::kSurfaceFieldCount> buffers;
    std::array<float*, os::kSurfaceFieldCount> pointers{};
    for (int index = 0; index < os::kSurfaceFieldCount; ++index) {
      if ((mask >> index) & 1u) {
        if (!buffers[index].allocate(log, count)) {
          return false;
        }
        pointers[index] = buffers[index].data();
      }
    }
    if (!support::quiet_status_ok(
            log,
            "SeaSurface::reserve_points",
            surface.reserve_points(static_cast<std::int64_t>(count), time_count, mask, stream)) ||
        !support::quiet_status_ok(log,
                                  "SeaSurface::evaluate_points",
                                  surface.evaluate_points(device_points.data(),
                                                          static_cast<std::int64_t>(count),
                                                          device_times.data(),
                                                          time_count,
                                                          device_index.data(),
                                                          support::kNoBandLimit_rad_m,
                                                          mask,
                                                          pointers.data(),
                                                          statistics,
                                                          stream)) ||
        !support::cuda_ok(log, "synchronize", cudaStreamSynchronize(stream))) {
      return false;
    }
    for (int index = 0; index < os::kSurfaceFieldCount; ++index) {
      host[index].clear();
      if (((mask >> index) & 1u) && !bound::download(log, buffers[index], host[index])) {
        return false;
      }
    }
    return true;
  }

  // count x count query points over one period of the tile, from the origin.
  inline curf::GridSpec period_grid(const os::TileBand& tile, int count) {
    const double step_m = tile.size_m / count;
    return curf::GridSpec{{0.0, 0.0}, {step_m, step_m}, count, count};
  }

  inline double rms_of(const std::vector<double>& values) {
    return support::root_mean_square_of(values);
  }

  inline double max_abs(const std::vector<double>& values) {
    double largest = 0.0;
    for (const double value : values) {
      largest = support::worst_of(largest, std::abs(value));
    }
    return largest;
  }

  inline bool same_doubles(const std::vector<double>& first, const std::vector<double>& second) {
    return first.size() == second.size() &&
           std::memcmp(first.data(), second.data(), first.size() * sizeof(double)) == 0;
  }

  // ---- Realized one-tile seas ----

  struct RealizedSea {
    SingleTileSea sea;
    os::CascadePlan plan;
    Spectrum h0;
    std::vector<FreeMode> modes;  // every nonzero bin, FFT order
  };

  inline bool realize(CheckLog& log, const SingleTileCase& sea_case, RealizedSea& realized) {
    if (!bound::single_tile_sea(log, sea_case, realized.sea) ||
        !bound::realize_tile(log, realized.sea, realized.h0) ||
        !support::quiet_status_ok(log,
                                  "plan_cascade",
                                  os::plan_cascade(realized.sea.parameters, realized.plan))) {
      return false;
    }
    realized.modes = bound::free_modes(realized.h0, realized.sea.tile.n, realized.sea.tile.size_m);
    return true;
  }

  inline bool create_correction(CheckLog& log,
                                const os::SeaParameters& parameters,
                                const os::CascadePlan& plan,
                                const std::vector<Spectrum>& h0_per_tile,
                                cudaStream_t stream,
                                os::LowRankCorrection& correction) {
    return support::quiet_status_ok(log,
                                    "LowRankCorrection::create",
                                    correction.create(parameters, plan, h0_per_tile, stream));
  }

  inline double slope_variance_of(const std::vector<FreeMode>& modes) {
    double total = 0.0;
    for (const FreeMode& mode : modes) {
      total += bound::mode_variance(mode) *
               (mode.kx_rad_m * mode.kx_rad_m + mode.ky_rad_m * mode.ky_rad_m);
    }
    return total;
  }

  // The oracle and truncation sea: sea state 5, one 512-point tile, band [k_min, 1.5 k_p).
  inline SingleTileCase oracle_case(double choppiness, const double current_mps[2], int rank) {
    SingleTileCase sea_case;
    sea_case.sea_state = 5;
    sea_case.direction_deg = 30.0;
    sea_case.seed = 31;
    sea_case.choppiness = choppiness;
    sea_case.rank = rank;
    sea_case.n = 512;
    sea_case.k_max_over_peak = 1.5;
    sea_case.current_mps[0] = current_mps[0];
    sea_case.current_mps[1] = current_mps[1];
    sea_case.mean_level_m = 0.25;
    return sea_case;
  }

  // ---- The mean offset ----

  // o = sum_m |A_m|^2 rho_m (c |k_m| / 2 - Delta-_R(m, m)) and its L1 scale
  // sum |A_m|^2 rho_m (c |k_m| / 2 + |Delta-_R(m, m)|). The expansion's points 0..M-1 are the
  // modes.
  struct OffsetPrediction {
    double offset_m = 0.0;
    double scale_m = 0.0;
  };

  inline OffsetPrediction predicted_offset(const std::vector<FreeMode>& modes,
                                           const lr::Expansion& expansion,
                                           const lr::SplineTable& spline,
                                           double choppiness) {
    OffsetPrediction prediction;
    for (std::size_t m = 0; m < modes.size(); ++m) {
      const double power = std::norm(modes[m].amplitude_m);
      const double rho = spline.rho(modes[m].i, modes[m].j);
      const double k = std::hypot(modes[m].kx_rad_m, modes[m].ky_rad_m);
      const double diagonal = expansion.kernel(1, m, m);
      prediction.offset_m += power * rho * (0.5 * choppiness * k - diagonal);
      prediction.scale_m += power * rho * (0.5 * choppiness * k + std::abs(diagonal));
    }
    return prediction;
  }

  // ---- Checks ----

  int oracle();
  int truncation();
  int expansion();
  int skewness();
  int mean_level();
  int slope_variance();
  int slope_variance_c05();
  int slope_variance_c0();
  int slope_variance_broad_c0();
  int kernel_reproduction();
  int determinism();
  int error_paths();

}  // namespace low_rank_checks
