// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the choppy cascade surface tests: sea parameters with a region and a cascade, host
// copies of the tile fields, an FP64 periodic prefiltered cubic B-spline interpolation and
// Newton inversion written in the tests, the exact modal sum over every bin of every tile, the
// spline interpolation-error model, and device buffers for the surface outputs.
// Expected values never come from SeaSurface; it is only measured.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <curf/core/constants.hpp>
#include <curf/simulation/interfaces.hpp>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "cascade/initial_spectrum.hpp"
#include "evolution/tile_fields.hpp"
#include "evolution_support.hpp"
#include "sampling/sea_surface.hpp"
#include "spectrum/sea_inputs.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace ocean_surface_test {

  using curf::ocean_surface::CascadePlan;
  using curf::ocean_surface::CascadeTileSpec;
  using curf::ocean_surface::SeaParameters;
  using curf::ocean_surface::SeaSurface;
  using curf::ocean_surface::SurfaceField;
  using curf::ocean_surface::SurfaceStatistics;
  using curf::ocean_surface::TileBand;

  inline constexpr int kSurfaceFieldTotal = curf::ocean_surface::kSurfaceFieldCount;
  inline constexpr std::uint32_t kAllSurfaceFields = (1u << kSurfaceFieldTotal) - 1u;
  inline constexpr std::uint32_t kAllTileFields = (1u << kFieldCount) - 1u;
  inline constexpr double kNotAvailable = std::numeric_limits<double>::quiet_NaN();

  inline std::uint32_t surface_bit(SurfaceField field) { return 1u << static_cast<int>(field); }

  inline SurfaceField surface_field_at(int index) { return static_cast<SurfaceField>(index); }

  inline int index_of(SurfaceField field) { return static_cast<int>(field); }

  inline int index_of(TileField field) { return static_cast<int>(field); }

  inline std::string surface_field_name(SurfaceField field) {
    switch (field) {
      case SurfaceField::elevation:
        return "elevation";
      case SurfaceField::slope_x:
        return "slope_x";
      case SurfaceField::slope_y:
        return "slope_y";
      case SurfaceField::normal_x:
        return "normal_x";
      case SurfaceField::normal_y:
        return "normal_y";
      case SurfaceField::normal_z:
        return "normal_z";
      case SurfaceField::displacement_x:
        return "displacement_x";
      case SurfaceField::displacement_y:
        return "displacement_y";
      case SurfaceField::velocity_u:
        return "velocity_u";
      case SurfaceField::velocity_v:
        return "velocity_v";
      case SurfaceField::velocity_w:
        return "velocity_w";
      case SurfaceField::jacobian:
        return "jacobian";
      case SurfaceField::velocity_divergence:
        return "velocity_divergence";
    }
    return "surface field " + std::to_string(static_cast<int>(field));
  }

  // Values of the 12 surface fields at one point, [int(SurfaceField)].
  using SurfaceValues = std::array<double, kSurfaceFieldTotal>;
  // Sums over the tiles of the 11 tile fields at one label, [int(TileField)]; u and v carry the
  // current once.
  using LabelValues = std::array<double, kFieldCount>;
  // Host copies of the surface outputs, [int(SurfaceField)][point]; fields outside the mask empty.
  using HostOutputs = std::vector<std::vector<float>>;
  using Position = std::array<double, 2>;

  // ---- Sea parameters with a region and a cascade ----

  struct SurfaceCase {
    int sea_state = 4;
    double direction_deg = 30.0;
    double current_x_mps = 0.0;
    double current_y_mps = 0.0;
    std::uint64_t seed = 0;
    double choppiness = 1.0;
    double mean_level_m = 0.0;
    double extent_m = 2000.0;  // square region, centered on the scene origin
    double spacing_m = 0.25;
    std::optional<double> spreading_s_max;
    std::vector<CascadeTileSpec> cascade;  // empty: the automatic plan
  };

  inline bool resolve_surface_parameters(CheckLog& log,
                                         const SurfaceCase& sea,
                                         SeaParameters& parameters) {
    curf::ocean_surface::SeaInputs inputs;
    inputs.sea_state = sea.sea_state;
    inputs.direction_deg = sea.direction_deg;
    inputs.current_mps[0] = sea.current_x_mps;
    inputs.current_mps[1] = sea.current_y_mps;
    inputs.seed = sea.seed;
    inputs.choppiness = sea.choppiness;
    inputs.mean_level_m = sea.mean_level_m;
    inputs.region.center_m[0] = 0.0;
    inputs.region.center_m[1] = 0.0;
    inputs.region.extent_m[0] = sea.extent_m;
    inputs.region.extent_m[1] = sea.extent_m;
    inputs.region.spacing_m = sea.spacing_m;
    inputs.overrides.spreading_s_max = sea.spreading_s_max;
    inputs.cascade = sea.cascade;
    // These tests check the first-order choppy surface, without bound waves.
    inputs.second_order.enabled = false;
    return quiet_status_ok(log,
                           "resolve_sea_parameters",
                           curf::ocean_surface::resolve_sea_parameters(inputs, parameters));
  }

  // The explicit cascade with the tiles of plan. Interior edges follow the same rule in automatic
  // and explicit plans, so it plans the same bands without the automatic search.
  inline std::vector<CascadeTileSpec> explicit_tiles(const CascadePlan& plan) {
    std::vector<CascadeTileSpec> tiles;
    for (const TileBand& tile : plan.tiles) {
      tiles.push_back({tile.size_m, tile.n});
    }
    return tiles;
  }

  inline bool same_plan(const CascadePlan& first, const CascadePlan& second) {
    if (first.tiles.size() != second.tiles.size()) {
      return false;
    }
    for (std::size_t index = 0; index < first.tiles.size(); ++index) {
      const TileBand& a = first.tiles[index];
      const TileBand& b = second.tiles[index];
      if (a.size_m != b.size_m || a.n != b.n || a.k_lo_rad_m != b.k_lo_rad_m ||
          a.k_hi_rad_m != b.k_hi_rad_m) {
        return false;
      }
    }
    return true;
  }

  inline std::string describe_plan(const CascadePlan& plan) {
    std::string text;
    for (std::size_t index = 0; index < plan.tiles.size(); ++index) {
      const TileBand& tile = plan.tiles[index];
      text += (index == 0 ? "" : "; ") + std::string("L ") + format(tile.size_m, 8) + " m N " +
              std::to_string(tile.n) + " band [" + format(tile.k_lo_rad_m, 5) + ", " +
              format(tile.k_hi_rad_m, 5) + ") rad/m";
    }
    return text;
  }

  // h0 of every tile, tile_index = position in the plan (as SeaSurface::create takes them).
  inline bool realize_plan(CheckLog& log,
                           const SeaParameters& parameters,
                           const CascadePlan& plan,
                           std::vector<Spectrum>& h0_per_tile) {
    h0_per_tile.assign(plan.tiles.size(), {});
    for (std::size_t index = 0; index < plan.tiles.size(); ++index) {
      if (!quiet_status_ok(log,
                           "initial_spectrum (tile " + std::to_string(index) + ")",
                           curf::ocean_surface::initial_spectrum(parameters,
                                                                 plan.tiles[index],
                                                                 static_cast<int>(index),
                                                                 h0_per_tile[index]))) {
        return false;
      }
    }
    return true;
  }

  inline bool create_surface(CheckLog& log,
                             SeaSurface& surface,
                             const SeaParameters& parameters,
                             cudaStream_t stream) {
    return quiet_status_ok(log, "SeaSurface::create", surface.create(parameters, stream)) &&
           (!surface.plan().tiles.empty() || log.is_true("SeaSurface plan has tiles", false));
  }

  // ---- Periodic cubic B-splines with a spectral prefilter ----

  // The centered uniform cubic B-spline: 2/3 - s^2 + |s|^3 / 2 for |s| <= 1,
  // (2 - |s|)^3 / 6 for 1 < |s| < 2, 0 beyond.
  inline double spline_kernel(double offset) {
    const double s = std::abs(offset);
    if (s <= 1.0) {
      return 2.0 / 3.0 - s * s + 0.5 * s * s * s;
    }
    if (s < 2.0) {
      const double rest = 2.0 - s;
      return rest * rest * rest / 6.0;
    }
    return 0.0;
  }

  // beta(u) = 2/3 + cos(u) / 3, the spline's response at the nodes for u = k dx. Dividing a
  // mode by beta(kx dx) beta(ky dx) turns node samples into coefficients that the spline
  // reads back exactly at the nodes.
  inline double spline_prefilter(double phase_rad) { return 2.0 / 3.0 + std::cos(phase_rad) / 3.0; }

  struct TileTaps {
    std::array<std::int64_t, 4> index;  // tile grid indices, wrapped into [0, N)
    std::array<double, 4> weight;
  };

  // Tile point m sits at m L / N from the scene origin and repeats with period L. The cell
  // coordinate u = x / (L / N) has taps floor(u) - 1 .. floor(u) + 2 with B-spline weights
  // B(t + 1), B(t), B(1 - t), B(2 - t), t = u - floor(u).
  inline TileTaps tile_taps(double position_m, double size_m, int n) {
    const double cell = position_m / (size_m / n);
    const double base = std::floor(cell);
    const double fraction = cell - base;
    const auto base_index = static_cast<std::int64_t>(base);
    TileTaps taps{};
    for (int tap = 0; tap < 4; ++tap) {
      const std::int64_t index = base_index - 1 + tap;
      taps.index[tap] = ((index % n) + n) % n;
      taps.weight[tap] = spline_kernel(fraction - (tap - 1));
    }
    return taps;
  }

  // h0 / (beta(2 pi i / N) beta(2 pi j / N)) bin by bin, in FFT order (k dx = 2 pi i / N):
  // the spectrum whose inverse transform is the B-spline coefficient array.
  inline Spectrum prefiltered(const Spectrum& h0, int n) {
    Spectrum coefficients(h0.size());
    for (int position_j = 0; position_j < n; ++position_j) {
      for (int position_i = 0; position_i < n; ++position_i) {
        const double filter_x = spline_prefilter(kTwoPi * signed_index(position_i, n) / n);
        const double filter_y = spline_prefilter(kTwoPi * signed_index(position_j, n) / n);
        const std::size_t offset = static_cast<std::size_t>(position_j) * n + position_i;
        coefficients[offset] = h0[offset] / (filter_x * filter_y);
      }
    }
    return coefficients;
  }

  // One tile's fields copied from the GPU evaluator, [jy][ix]; fields outside the mask empty.
  // They are B-spline coefficients or node samples, as download_tiles was asked.
  struct HostTile {
    double size_m = 0.0;
    int n = 0;
    std::array<std::vector<float>, kFieldCount> fields;
    // The label-space velocity divergence du/da_x + dv/da_y, i omega |k| on (h+ - h-)
    // (per mode -omega |k| Im(h~- e^(i k.a))); not a TileField, so it has its own array.
    std::vector<float> divergence;
  };

  // The B-spline (or node-sample) read of one tile array at the taps.
  inline double interpolate_array(const std::vector<float>& values,
                                  int n,
                                  const TileTaps& x_taps,
                                  const TileTaps& y_taps) {
    double sum = 0.0;
    for (int row = 0; row < 4; ++row) {
      const std::size_t offset = static_cast<std::size_t>(y_taps.index[row]) * n;
      double row_sum = 0.0;
      for (int column = 0; column < 4; ++column) {
        row_sum +=
            x_taps.weight[column] *
            static_cast<double>(values[offset + static_cast<std::size_t>(x_taps.index[column])]);
      }
      sum += y_taps.weight[row] * row_sum;
    }
    return sum;
  }

  inline double interpolate(const HostTile& tile,
                            int field,
                            const TileTaps& x_taps,
                            const TileTaps& y_taps) {
    const std::vector<float>& values = tile.fields[field];
    double sum = 0.0;
    for (int row = 0; row < 4; ++row) {
      const std::size_t offset = static_cast<std::size_t>(y_taps.index[row]) * tile.n;
      double row_sum = 0.0;
      for (int column = 0; column < 4; ++column) {
        row_sum +=
            x_taps.weight[column] *
            static_cast<double>(values[offset + static_cast<std::size_t>(x_taps.index[column])]);
      }
      sum += y_taps.weight[row] * row_sum;
    }
    return sum;
  }

  // Every tile's fields in tile_mask at t_s, from the test's own TileEvaluator per tile, then
  // copied to the host. With spline_coefficients the h0 is prefiltered first, as SeaSurface
  // does, so the arrays are B-spline coefficients; otherwise they are
  // the node samples of the band-limited fields.
  inline bool download_tiles(CheckLog& log,
                             const SeaParameters& parameters,
                             const CascadePlan& plan,
                             const std::vector<Spectrum>& h0_per_tile,
                             double t_s,
                             std::uint32_t tile_mask,
                             bool spline_coefficients,
                             cudaStream_t stream,
                             std::vector<HostTile>& tiles) {
    tiles.assign(plan.tiles.size(), HostTile{});
    for (std::size_t index = 0; index < plan.tiles.size(); ++index) {
      const TileBand& band = plan.tiles[index];
      const std::string name = " (tile " + std::to_string(index) + ")";
      curf::ocean_surface::TileEvaluator evaluator;
      const Spectrum spectrum =
          spline_coefficients ? prefiltered(h0_per_tile[index], band.n) : h0_per_tile[index];
      if (!quiet_status_ok(log,
                           "TileEvaluator::create" + name,
                           evaluator.create(parameters, band, spectrum, stream))) {
        return false;
      }

      const std::size_t point_count = static_cast<std::size_t>(band.n) * band.n;
      std::array<DeviceArray<float>, kFieldCount> buffers;
      std::array<float*, kFieldCount> pointers{};
      for (int field = 0; field < kFieldCount; ++field) {
        if (((tile_mask >> field) & 1u) != 0) {
          if (!buffers[field].allocate(log, point_count)) {
            return false;
          }
          pointers[field] = buffers[field].data();
        }
      }
      if (!quiet_status_ok(log,
                           "TileEvaluator::evaluate" + name,
                           evaluator.evaluate(t_s, tile_mask, pointers.data(), stream))) {
        return false;
      }
      // The divergence array from the evaluator's own transform (no band limit), read
      // like the other fields; sampling_fields_test.cpp tests it against an FP64 modal sum.
      DeviceArray<float> divergence;
      if (!divergence.allocate(log, point_count) ||
          !quiet_status_ok(log,
                           "TileEvaluator::evaluate (divergence)" + name,
                           evaluator.evaluate(curf::ocean_surface::EvaluationTime{nullptr, t_s},
                                              curf::ocean_surface::kUnlimitedBand_rad_m,
                                              0u,
                                              pointers.data(),
                                              divergence.data(),
                                              stream))) {
        return false;
      }

      HostTile& tile = tiles[index];
      tile.size_m = band.size_m;
      tile.n = band.n;
      for (int field = 0; field < kFieldCount; ++field) {
        if (((tile_mask >> field) & 1u) == 0) {
          continue;
        }
        tile.fields[field].resize(point_count);
        if (!cuda_ok(log,
                     "copy tile field to host" + name,
                     cudaMemcpyAsync(tile.fields[field].data(),
                                     buffers[field].data(),
                                     point_count * sizeof(float),
                                     cudaMemcpyDeviceToHost,
                                     stream))) {
          return false;
        }
      }
      tile.divergence.resize(point_count);
      if (!cuda_ok(log,
                   "copy the divergence to host" + name,
                   cudaMemcpyAsync(tile.divergence.data(),
                                   divergence.data(),
                                   point_count * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream)) ||
          !cuda_ok(log, "synchronize tile copies" + name, cudaStreamSynchronize(stream))) {
        return false;
      }
    }
    return true;
  }

  // ---- The surface from the label fields ----

  // r(a) = (a + c D(a), mean_level + eta(a)). With A = 1 + c Dxx, B = c Dxy, C = 1 + c Dyy:
  // dr/da1 = (A, B, eta_x), dr/da2 = (B, C, eta_y), their cross product
  // (B eta_y - C eta_x, B eta_x - A eta_y, J) with J = AC - B^2, turned upward (sign of J) and
  // normalized; dz/dx = -n_x / n_z = (C eta_x - B eta_y) / J, dz/dy = (A eta_y - B eta_x) / J.
  inline SurfaceValues surface_from_label(const LabelValues& label,
                                          double choppiness,
                                          double mean_level_m) {
    const double eta_x = label[index_of(TileField::slope_x)];
    const double eta_y = label[index_of(TileField::slope_y)];
    const double a = 1.0 + choppiness * label[index_of(TileField::displacement_xx)];
    const double b = choppiness * label[index_of(TileField::displacement_xy)];
    const double c = 1.0 + choppiness * label[index_of(TileField::displacement_yy)];
    const double jacobian = a * c - b * b;
    const double cross_x = b * eta_y - c * eta_x;
    const double cross_y = b * eta_x - a * eta_y;
    const double length = std::sqrt(cross_x * cross_x + cross_y * cross_y + jacobian * jacobian);
    const double upward = jacobian >= 0.0 ? 1.0 : -1.0;

    SurfaceValues values{};
    values[index_of(SurfaceField::elevation)] =
        mean_level_m + label[index_of(TileField::elevation)];
    values[index_of(SurfaceField::slope_x)] = (c * eta_x - b * eta_y) / jacobian;
    values[index_of(SurfaceField::slope_y)] = (a * eta_y - b * eta_x) / jacobian;
    values[index_of(SurfaceField::normal_x)] = upward * cross_x / length;
    values[index_of(SurfaceField::normal_y)] = upward * cross_y / length;
    values[index_of(SurfaceField::normal_z)] = upward * jacobian / length;
    values[index_of(SurfaceField::displacement_x)] =
        choppiness * label[index_of(TileField::displacement_x)];
    values[index_of(SurfaceField::displacement_y)] =
        choppiness * label[index_of(TileField::displacement_y)];
    values[index_of(SurfaceField::velocity_u)] = label[index_of(TileField::velocity_u)];
    values[index_of(SurfaceField::velocity_v)] = label[index_of(TileField::velocity_v)];
    values[index_of(SurfaceField::velocity_w)] = label[index_of(TileField::velocity_w)];
    values[index_of(SurfaceField::jacobian)] = jacobian;
    // Not a function of the TileField sums: the caller fills it from the divergence array.
    values[index_of(SurfaceField::velocity_divergence)] = kNotAvailable;
    return values;
  }

  // ---- The reference surface: FP64 interpolation of the tile fields and inversion ----

  struct ReferenceSolution {
    Position label_m{};       // a_n after the Newton steps
    double residual_m = 0.0;  // |a_n + c D(a_n) - x|
    LabelValues label{};      // tile-field sums at a_n
    SurfaceValues surface{};
  };

  class ReferenceSurface {
   public:
    // tiles must outlive this object; tile_mask names the fields they hold.
    ReferenceSurface(const std::vector<HostTile>& tiles,
                     std::uint32_t tile_mask,
                     const SeaParameters& parameters)
        : tiles_(tiles),
          tile_mask_(tile_mask),
          choppiness_(parameters.choppiness),
          mean_level_m_(parameters.mean_level_m) {
      current_mps_[0] = parameters.current_mps[0];
      current_mps_[1] = parameters.current_mps[1];
    }

    // Sum over the tiles of each field in mask at label (ax, ay); NaN for fields not held.
    LabelValues label_values(double ax_m, double ay_m, std::uint32_t mask) const {
      LabelValues values;
      values.fill(0.0);
      for (const HostTile& tile : tiles_) {
        const TileTaps x_taps = tile_taps(ax_m, tile.size_m, tile.n);
        const TileTaps y_taps = tile_taps(ay_m, tile.size_m, tile.n);
        for (int field = 0; field < kFieldCount; ++field) {
          if (((mask >> field) & 1u) != 0) {
            values[field] += interpolate(tile, field, x_taps, y_taps);
          }
        }
      }
      // Each tile's u and v include the current; the cascade carries it once.
      const double extra_tiles = static_cast<double>(tiles_.size()) - 1.0;
      values[index_of(TileField::velocity_u)] -= extra_tiles * current_mps_[0];
      values[index_of(TileField::velocity_v)] -= extra_tiles * current_mps_[1];
      for (int field = 0; field < kFieldCount; ++field) {
        if (((mask >> field) & 1u) == 0) {
          values[field] = kNotAvailable;
        }
      }
      return values;
    }

    // The label-space velocity divergence at label (ax, ay), the sum over the tiles of
    // their divergence arrays read like the tile fields (no current: its divergence is 0); NaN
    // when a tile has no divergence array.
    double divergence_at(double ax_m, double ay_m) const {
      double sum = 0.0;
      for (const HostTile& tile : tiles_) {
        if (tile.divergence.size() != static_cast<std::size_t>(tile.n) * tile.n) {
          return kNotAvailable;
        }
        sum += interpolate_array(tile.divergence,
                                 tile.n,
                                 tile_taps(ax_m, tile.size_m, tile.n),
                                 tile_taps(ay_m, tile.size_m, tile.n));
      }
      return sum;
    }

    // Newton steps on F(a) = a + c D(a) - x from a_0 = x:
    // a_{n+1} = a_n - (I + c dD/da)^-1 F(a_n), with dD/da from the Dxx, Dyy, Dxy tile fields read
    // at a_n; `iterations` steps, then the fields at a_n. With c = 0, F = 0 and a stays x
    // exactly. When residual_curve is given, it receives |F(a_n)| for n = 0 .. curve_length.
    // tile_mask must hold Dx, Dy, Dxx, Dyy and Dxy.
    ReferenceSolution solve(double x_m,
                            double y_m,
                            int iterations,
                            std::vector<double>* residual_curve = nullptr,
                            int curve_length = 0) const {
      const std::uint32_t inversion =
          field_bit(TileField::displacement_x) | field_bit(TileField::displacement_y) |
          field_bit(TileField::displacement_xx) | field_bit(TileField::displacement_yy) |
          field_bit(TileField::displacement_xy);
      const int last = std::max(iterations, residual_curve != nullptr ? curve_length : 0);
      if (residual_curve != nullptr) {
        residual_curve->assign(static_cast<std::size_t>(curve_length) + 1, 0.0);
      }
      ReferenceSolution solution;
      double ax_m = x_m;
      double ay_m = y_m;
      for (int step = 0; step <= last; ++step) {
        const LabelValues values =
            label_values(ax_m, ay_m, step == iterations ? (tile_mask_ | inversion) : inversion);
        const double fx_m = ax_m + choppiness_ * values[index_of(TileField::displacement_x)] - x_m;
        const double fy_m = ay_m + choppiness_ * values[index_of(TileField::displacement_y)] - y_m;
        const double residual_m = std::hypot(fx_m, fy_m);
        if (residual_curve != nullptr && step <= curve_length) {
          (*residual_curve)[step] = residual_m;
        }
        if (step == iterations) {
          solution.label_m = {ax_m, ay_m};
          solution.residual_m = residual_m;
          solution.label = values;
          solution.surface = surface_from_label(values, choppiness_, mean_level_m_);
          solution.surface[index_of(SurfaceField::velocity_divergence)] = divergence_at(ax_m, ay_m);
        }
        const double a = 1.0 + choppiness_ * values[index_of(TileField::displacement_xx)];
        const double b = choppiness_ * values[index_of(TileField::displacement_xy)];
        const double c = 1.0 + choppiness_ * values[index_of(TileField::displacement_yy)];
        const double determinant = a * c - b * b;
        ax_m -= (c * fx_m - b * fy_m) / determinant;
        ay_m -= (a * fy_m - b * fx_m) / determinant;
      }
      return solution;
    }

   private:
    const std::vector<HostTile>& tiles_;
    std::uint32_t tile_mask_;
    double choppiness_;
    double mean_level_m_;
    double current_mps_[2];
  };

  // ---- The exact modal sum over every bin of every tile ----

  struct ExactBin {
    int i;
    int j;
    std::complex<double> sum;         // h~+ + h~-
    std::complex<double> difference;  // h~+ - h~-
  };

  struct ExactTile {
    double size_m = 0.0;
    int n = 0;
    double bin_rad_m = 0.0;
    std::vector<ExactBin> bins;  // every bin with h~+ or h~- nonzero
  };

  // eta(a) = sum over every tile and bin of h~(k, t) e^(+i k.a), FP64, no interpolation, with the
  // per-bin multipliers: slopes i k, D +i k/k, dD -k k/k,
  // the elevation Hessian -k k on h~+ + h~-; u, v omega k/k and w -i omega on h~+ - h~-; the
  // current added once.
  class ExactSea {
   public:
    ExactSea(const SeaParameters& parameters,
             const CascadePlan& plan,
             const std::vector<Spectrum>& h0_per_tile,
             double t_s) {
      current_mps_[0] = parameters.current_mps[0];
      current_mps_[1] = parameters.current_mps[1];
      for (std::size_t index = 0; index < plan.tiles.size(); ++index) {
        const TileBand& band = plan.tiles[index];
        const Spectrum& h0 = h0_per_tile[index];
        ExactTile tile;
        tile.size_m = band.size_m;
        tile.n = band.n;
        tile.bin_rad_m = bin_spacing_rad_m(band.size_m);
        const int half = band.n / 2;
        for (int j = -half; j < half; ++j) {
          for (int i = -half; i < half; ++i) {
            const std::complex<double> forward = spectrum_at(h0, band.n, i, j);
            const std::complex<double> mirror = spectrum_at(h0, band.n, -i, -j);
            if (forward == std::complex<double>{} && mirror == std::complex<double>{}) {
              continue;
            }
            const double kx_rad_m = i * tile.bin_rad_m;
            const double ky_rad_m = j * tile.bin_rad_m;
            const std::complex<double> plus =
                forward * rotation(doppler_frequency_rad_s(kx_rad_m, ky_rad_m, current_mps_), t_s);
            const std::complex<double> minus = std::conj(
                mirror *
                rotation(doppler_frequency_rad_s(-kx_rad_m, -ky_rad_m, current_mps_), t_s));
            tile.bins.push_back({i, j, plus + minus, plus - minus});
          }
        }
        tiles_.push_back(std::move(tile));
      }
    }

    LabelValues evaluate(double x_m, double y_m) const {
      std::array<double, kFieldCount> sums{};
      std::vector<std::complex<double>> x_phase;
      std::vector<std::complex<double>> y_phase;
      for (const ExactTile& tile : tiles_) {
        const int half = tile.n / 2;
        x_phase.resize(tile.n);
        y_phase.resize(tile.n);
        for (int index = 0; index < tile.n; ++index) {
          x_phase[index] = std::polar(1.0, tile.bin_rad_m * (index - half) * x_m);
          y_phase[index] = std::polar(1.0, tile.bin_rad_m * (index - half) * y_m);
        }
        for (const ExactBin& bin : tile.bins) {
          const std::complex<double> phase = x_phase[bin.i + half] * y_phase[bin.j + half];
          const std::complex<double> wave = bin.sum * phase;
          const std::complex<double> orbital = bin.difference * phase;
          const double kx_rad_m = bin.i * tile.bin_rad_m;
          const double ky_rad_m = bin.j * tile.bin_rad_m;
          const double k_rad_m = std::sqrt(kx_rad_m * kx_rad_m + ky_rad_m * ky_rad_m);
          const double omega_rad_s = std::sqrt(curf::kStandardGravity * k_rad_m);
          const double unit_x = kx_rad_m / k_rad_m;
          const double unit_y = ky_rad_m / k_rad_m;
          sums[index_of(TileField::elevation)] += wave.real();
          sums[index_of(TileField::slope_x)] -= kx_rad_m * wave.imag();
          sums[index_of(TileField::slope_y)] -= ky_rad_m * wave.imag();
          sums[index_of(TileField::displacement_x)] -= unit_x * wave.imag();
          sums[index_of(TileField::displacement_y)] -= unit_y * wave.imag();
          sums[index_of(TileField::displacement_xx)] -= kx_rad_m * unit_x * wave.real();
          sums[index_of(TileField::displacement_yy)] -= ky_rad_m * unit_y * wave.real();
          sums[index_of(TileField::displacement_xy)] -= kx_rad_m * unit_y * wave.real();
          sums[index_of(TileField::velocity_u)] += omega_rad_s * unit_x * orbital.real();
          sums[index_of(TileField::velocity_v)] += omega_rad_s * unit_y * orbital.real();
          sums[index_of(TileField::velocity_w)] += omega_rad_s * orbital.imag();
          sums[index_of(TileField::elevation_xx)] -= kx_rad_m * kx_rad_m * wave.real();
          sums[index_of(TileField::elevation_yy)] -= ky_rad_m * ky_rad_m * wave.real();
          sums[index_of(TileField::elevation_xy)] -= kx_rad_m * ky_rad_m * wave.real();
        }
      }
      sums[index_of(TileField::velocity_u)] += current_mps_[0];
      sums[index_of(TileField::velocity_v)] += current_mps_[1];
      return sums;
    }

    const std::vector<ExactTile>& tiles() const { return tiles_; }

   private:
    std::vector<ExactTile> tiles_;
    double current_mps_[2];
  };

  // |m(k) h~|^2 of one bin for a tile field (h~ = h~+ + h~- for the geometry, h~+ - h~- for the
  // orbital velocities): the bin's share of the field's spatial variance (Parseval).
  inline double modal_power(TileField field, const ExactBin& bin, double bin_rad_m) {
    const double kx = bin.i * bin_rad_m;
    const double ky = bin.j * bin_rad_m;
    const double k = std::sqrt(kx * kx + ky * ky);
    const double wave = std::norm(bin.sum);
    const double orbital = std::norm(bin.difference);
    const double omega_squared = curf::kStandardGravity * k;
    switch (field) {
      case TileField::elevation:
        return wave;
      case TileField::slope_x:
        return kx * kx * wave;
      case TileField::slope_y:
        return ky * ky * wave;
      case TileField::displacement_x:
        return (kx / k) * (kx / k) * wave;
      case TileField::displacement_y:
        return (ky / k) * (ky / k) * wave;
      case TileField::displacement_xx:
        return (kx * kx / k) * (kx * kx / k) * wave;
      case TileField::displacement_yy:
        return (ky * ky / k) * (ky * ky / k) * wave;
      case TileField::displacement_xy:
        return (kx * ky / k) * (kx * ky / k) * wave;
      case TileField::velocity_u:
        return omega_squared * (kx / k) * (kx / k) * orbital;
      case TileField::velocity_v:
        return omega_squared * (ky / k) * (ky / k) * orbital;
      case TileField::velocity_w:
        return omega_squared * orbital;
      case TileField::elevation_xx:
        return kx * kx * kx * kx * wave;
      case TileField::elevation_yy:
        return ky * ky * ky * ky * wave;
      case TileField::elevation_xy:
        return kx * kx * ky * ky * wave;
    }
    return 0.0;
  }

  // Spatial variance of a tile field over the cascade (Parseval, each tile over its period).
  inline double modal_variance(const ExactSea& sea, TileField field) {
    CompensatedSum sum;
    for (const ExactTile& tile : sea.tiles()) {
      for (const ExactBin& bin : tile.bins) {
        sum.add(modal_power(field, bin, tile.bin_rad_m));
      }
    }
    return sum.value();
  }

  // ---- The spline interpolation-error model ----

  struct UnitQuadrature {
    std::vector<double> nodes;    // on (0, 1)
    std::vector<double> weights;  // sum to 1
  };

  // Gauss-Legendre rule on [0, 1] (Newton iteration on the Legendre polynomial).
  inline UnitQuadrature gauss_legendre_unit(int count) {
    UnitQuadrature rule;
    rule.nodes.assign(count, 0.0);
    rule.weights.assign(count, 0.0);
    for (int root = 0; root < (count + 1) / 2; ++root) {
      double z = std::cos(kPi * (root + 0.75) / (count + 0.5));
      double derivative = 1.0;
      for (int step = 0; step < 100; ++step) {
        double p1 = 1.0;
        double p2 = 0.0;
        for (int order = 1; order <= count; ++order) {
          const double p3 = p2;
          p2 = p1;
          p1 = ((2.0 * order - 1.0) * z * p2 - (order - 1.0) * p3) / order;
        }
        derivative = count * (z * p1 - p2) / (z * z - 1.0);
        const double previous = z;
        z = previous - p1 / derivative;
        if (std::abs(z - previous) < 1e-15) {
          break;
        }
      }
      const double weight = 1.0 / ((1.0 - z * z) * derivative * derivative);
      rule.nodes[root] = 0.5 * (1.0 - z);
      rule.nodes[count - 1 - root] = 0.5 * (1.0 + z);
      rule.weights[root] = weight;
      rule.weights[count - 1 - root] = weight;
    }
    return rule;
  }

  // The spline coefficients of e^(i kx x) on a tile grid of spacing h are
  // e^(i kx h m) / beta(kx h), so reading them at x = (m0 + t) h gives e^(i kx m0 h) G(t) with
  // G(t) = sum_{m=-1}^{2} B(t - m) e^(i kx h m) / beta(kx h); the exact value is
  // e^(i kx m0 h) e^(i kx h t). G(0) = 1 (exact at the nodes); averaged over t the response is
  // sinc^4(kx h / 2 pi) / beta(kx h), and the rest of G is the replicas at kx + 2 pi q / h.
  // kx h = 2 pi i / N for bin index i.
  inline std::complex<double> spline_response(int index, int n, double fraction) {
    const double phase = kTwoPi * index / n;
    std::complex<double> sum{};
    for (int tap = -1; tap <= 2; ++tap) {
      sum += spline_kernel(fraction - tap) * std::polar(1.0, phase * tap);
    }
    return sum / spline_prefilter(phase);
  }

  // E over t of |G(t)|^2: the interpolated variance of one mode per unit exact variance (1D).
  inline double spline_power(int index, int n, const UnitQuadrature& rule) {
    double sum = 0.0;
    for (std::size_t node = 0; node < rule.nodes.size(); ++node) {
      sum += rule.weights[node] * std::norm(spline_response(index, n, rule.nodes[node]));
    }
    return sum;
  }

  // The interpolation error e = (spline-interpolated field) - (exact field) at a point at
  // fractional cell position (t, s) of a tile is, over random cells, a Gaussian sum of the
  // bins with conditional variance v(t, s) = sum_k |m h~|^2 |G_i(t) G_j(s) - e^(i(kx t + ky
  // s)h)|^2: distinct bins (k and -k included) are uncorrelated over cell positions because no two
  // band bins differ by a multiple of 2 pi / h. The whole pointwise difference is counted, so
  // the transfer loss |1 - H|^2 and the replicas are both in it.
  struct InterpolationError {
    double mean_square = 0.0;            // E[v]: the mean-square error at random points
    double mean_variance_squared = 0.0;  // E[v^2], for the spread of the squared error
    double largest_variance = 0.0;       // max over the quadrature nodes of v(t, s)
  };

  // One tile's error moments for each field, on a node_count x node_count Gauss-Legendre grid.
  inline std::vector<InterpolationError> tile_interpolation_error(
      const ExactTile& tile,
      const std::vector<TileField>& fields,
      int node_count) {
    const UnitQuadrature rule = gauss_legendre_unit(node_count);
    const int half = tile.n / 2;
    const std::size_t node_total = static_cast<std::size_t>(node_count);
    std::vector<std::complex<double>> response(static_cast<std::size_t>(tile.n) * node_total);
    std::vector<std::complex<double>> exact(response.size());
    for (int index = -half; index < half; ++index) {
      for (int node = 0; node < node_count; ++node) {
        const std::size_t slot = static_cast<std::size_t>(index + half) * node_total + node;
        response[slot] = spline_response(index, tile.n, rule.nodes[node]);
        exact[slot] = std::polar(1.0, kTwoPi * index / tile.n * rule.nodes[node]);
      }
    }

    const std::size_t field_count = fields.size();
    std::vector<double> variance(field_count * node_total * node_total, 0.0);
    std::vector<double> power(field_count, 0.0);
    for (const ExactBin& bin : tile.bins) {
      bool any = false;
      for (std::size_t field = 0; field < field_count; ++field) {
        power[field] = modal_power(fields[field], bin, tile.bin_rad_m);
        any = any || power[field] > 0.0;
      }
      if (!any) {
        continue;
      }
      const std::size_t x_slot = static_cast<std::size_t>(bin.i + half) * node_total;
      const std::size_t y_slot = static_cast<std::size_t>(bin.j + half) * node_total;
      for (std::size_t a = 0; a < node_total; ++a) {
        const std::complex<double> x_response = response[x_slot + a];
        const std::complex<double> x_exact = exact[x_slot + a];
        for (std::size_t b = 0; b < node_total; ++b) {
          const double error_squared =
              std::norm(x_response * response[y_slot + b] - x_exact * exact[y_slot + b]);
          for (std::size_t field = 0; field < field_count; ++field) {
            variance[(field * node_total + a) * node_total + b] += power[field] * error_squared;
          }
        }
      }
    }

    std::vector<InterpolationError> moments(field_count);
    for (std::size_t field = 0; field < field_count; ++field) {
      for (std::size_t a = 0; a < node_total; ++a) {
        for (std::size_t b = 0; b < node_total; ++b) {
          const double value = variance[(field * node_total + a) * node_total + b];
          const double weight = rule.weights[a] * rule.weights[b];
          moments[field].mean_square += weight * value;
          moments[field].mean_variance_squared += weight * value * value;
          moments[field].largest_variance = std::max(moments[field].largest_variance, value);
        }
      }
    }
    return moments;
  }

  // The cascade's error moments per field: tiles have independent cell positions
  // (incommensurate grids), so their conditional variances add and E[(v0 + v1)^2] has the cross
  // term 2 E[v0] E[v1].
  inline std::vector<InterpolationError> cascade_interpolation_error(
      const ExactSea& sea,
      const std::vector<TileField>& fields,
      int node_count) {
    std::vector<InterpolationError> total(fields.size());
    for (const ExactTile& tile : sea.tiles()) {
      const std::vector<InterpolationError> part =
          tile_interpolation_error(tile, fields, node_count);
      for (std::size_t field = 0; field < fields.size(); ++field) {
        total[field].mean_variance_squared +=
            part[field].mean_variance_squared +
            2.0 * total[field].mean_square * part[field].mean_square;
        total[field].mean_square += part[field].mean_square;
        total[field].largest_variance += part[field].largest_variance;
      }
    }
    return total;
  }

  // ---- Device buffers for the surface outputs ----

  class SurfaceOutputs {
   public:
    bool allocate(CheckLog& log, std::size_t point_count, std::uint32_t mask) {
      mask_ = mask;
      point_count_ = point_count;
      for (int field = 0; field < kSurfaceFieldTotal; ++field) {
        if (((mask >> field) & 1u) != 0 && !buffers_[field].allocate(log, point_count)) {
          return false;
        }
      }
      return true;
    }

    std::array<float*, kSurfaceFieldTotal> table() const {
      std::array<float*, kSurfaceFieldTotal> pointers{};
      for (int field = 0; field < kSurfaceFieldTotal; ++field) {
        pointers[field] = ((mask_ >> field) & 1u) != 0 ? buffers_[field].data() : nullptr;
      }
      return pointers;
    }

    // Copies the first point_count values of every allocated field; synchronizes the stream.
    bool download(CheckLog& log,
                  std::size_t point_count,
                  cudaStream_t stream,
                  HostOutputs& host) const {
      host.assign(kSurfaceFieldTotal, {});
      for (int field = 0; field < kSurfaceFieldTotal; ++field) {
        if (((mask_ >> field) & 1u) == 0) {
          continue;
        }
        host[field].resize(point_count);
        if (!cuda_ok(log,
                     "copy " + surface_field_name(surface_field_at(field)) + " to host",
                     cudaMemcpyAsync(host[field].data(),
                                     buffers_[field].data(),
                                     point_count * sizeof(float),
                                     cudaMemcpyDeviceToHost,
                                     stream))) {
          return false;
        }
      }
      return cuda_ok(log, "synchronize surface outputs", cudaStreamSynchronize(stream));
    }

    std::uint32_t mask() const { return mask_; }
    std::size_t capacity() const { return point_count_; }

   private:
    std::array<DeviceArray<float>, kSurfaceFieldTotal> buffers_;
    std::uint32_t mask_ = 0;
    std::size_t point_count_ = 0;
  };

  inline std::size_t grid_point_count(const curf::GridSpec& grid) {
    return static_cast<std::size_t>(grid.nx) * static_cast<std::size_t>(grid.ny);
  }

  // Query point (iy, ix) at (origin[0] + ix * spacing[0], origin[1] + iy * spacing[1]),
  // row-major [iy][ix].
  inline std::vector<Position> grid_positions(const curf::GridSpec& grid) {
    std::vector<Position> positions;
    positions.reserve(grid_point_count(grid));
    for (std::int32_t iy = 0; iy < grid.ny; ++iy) {
      for (std::int32_t ix = 0; ix < grid.nx; ++ix) {
        positions.push_back(
            {grid.origin[0] + ix * grid.spacing[0], grid.origin[1] + iy * grid.spacing[1]});
      }
    }
    return positions;
  }

  // evaluate_grid with every field of outputs, then the outputs copied to host.
  inline bool evaluate_surface_grid(CheckLog& log,
                                    SeaSurface& surface,
                                    const curf::GridSpec& grid,
                                    double t_s,
                                    SurfaceOutputs& outputs,
                                    SurfaceStatistics& statistics,
                                    cudaStream_t stream,
                                    HostOutputs& host) {
    const std::array<float*, kSurfaceFieldTotal> pointers = outputs.table();
    statistics = SurfaceStatistics{};
    return quiet_status_ok(log,
                           "SeaSurface::evaluate_grid at t " + format(t_s, 12) + " s",
                           surface.evaluate_grid(grid,
                                                 t_s,
                                                 outputs.mask(),
                                                 pointers.data(),
                                                 &statistics,
                                                 stream)) &&
           outputs.download(log, grid_point_count(grid), stream, host);
  }

  // evaluate_points with every field of outputs, positions from the host and times as a device
  // table plus a device index per point. reserve_points sizes the surface for this call
  // first; it may grow buffers and synchronize, evaluate_points may not.
  inline bool evaluate_surface_points(CheckLog& log,
                                      SeaSurface& surface,
                                      const std::vector<Position>& positions,
                                      const std::vector<double>& times_s,
                                      SurfaceOutputs& outputs,
                                      SurfaceStatistics& statistics,
                                      cudaStream_t stream,
                                      HostOutputs& host) {
    std::vector<double> interleaved;
    interleaved.reserve(2 * positions.size());
    for (const Position& position : positions) {
      interleaved.push_back(position[0]);
      interleaved.push_back(position[1]);
    }
    const TimeTable table = time_table(times_s);
    DeviceArray<double> device_points;
    DeviceArray<double> device_times;
    DeviceArray<std::uint32_t> device_index;
    if (!device_points.allocate(log, std::max<std::size_t>(1, interleaved.size())) ||
        !device_times.allocate(log, std::max<std::size_t>(1, table.times_s.size())) ||
        !device_index.allocate(log, std::max<std::size_t>(1, table.index.size())) ||
        !cuda_ok(log,
                 "upload query points",
                 cudaMemcpyAsync(device_points.data(),
                                 interleaved.data(),
                                 interleaved.size() * sizeof(double),
                                 cudaMemcpyHostToDevice,
                                 stream)) ||
        !cuda_ok(log,
                 "upload the time table",
                 cudaMemcpyAsync(device_times.data(),
                                 table.times_s.data(),
                                 table.times_s.size() * sizeof(double),
                                 cudaMemcpyHostToDevice,
                                 stream)) ||
        !cuda_ok(log,
                 "upload the time index",
                 cudaMemcpyAsync(device_index.data(),
                                 table.index.data(),
                                 table.index.size() * sizeof(std::uint32_t),
                                 cudaMemcpyHostToDevice,
                                 stream)) ||
        !cuda_ok(log, "synchronize the uploads", cudaStreamSynchronize(stream))) {
      return false;
    }
    const std::int64_t count = static_cast<std::int64_t>(positions.size());
    const std::int32_t time_count = static_cast<std::int32_t>(table.times_s.size());
    const std::array<float*, kSurfaceFieldTotal> pointers = outputs.table();
    statistics = SurfaceStatistics{};
    return quiet_status_ok(log,
                           "SeaSurface::reserve_points (" + std::to_string(positions.size()) +
                               " points, " + std::to_string(time_count) + " times)",
                           surface.reserve_points(count, time_count, outputs.mask(), stream)) &&
           quiet_status_ok(
               log,
               "SeaSurface::evaluate_points (" + std::to_string(positions.size()) + " points)",
               surface.evaluate_points(device_points.data(),
                                       count,
                                       device_times.data(),
                                       time_count,
                                       device_index.data(),
                                       kNoBandLimit_rad_m,
                                       outputs.mask(),
                                       pointers.data(),
                                       &statistics,
                                       stream)) &&
           outputs.download(log, positions.size(), stream, host);
  }

  // ---- Comparisons shared by the surface tests ----

  // Two tiles with small grids, cheap to reference. Sea state 4 has k_min >= 0.0233 rad/m, so
  // 4 * 2 pi / k_min <= 1078 m <= L0 = 1100 m; the coarse ceiling 0.6 pi 512 / 1100 = 0.877 rad/m
  // is above the fine floor 16 pi / 97.3 = 0.517; the fine ceiling 0.6 pi 256 / 97.3 = 4.96 is
  // above k_max = pi / 0.7 = 4.49; the size ratio 11.305 is not near an integer.
  inline SurfaceCase two_tile_case(double choppiness) {
    SurfaceCase sea;
    sea.sea_state = 4;
    sea.direction_deg = 30.0;
    sea.current_x_mps = 0.4;
    sea.current_y_mps = -0.2;
    sea.seed = 21;
    sea.choppiness = choppiness;
    sea.mean_level_m = 0.7;
    sea.extent_m = 1000.0;
    sea.spacing_m = 0.7;
    sea.cascade = {{1100.0, 512}, {97.3, 256}};
    return sea;
  }

  inline constexpr double kTwoTileTime_s = 37.25;

  inline bool is_geometric(SurfaceField field) {
    return field == SurfaceField::slope_x || field == SurfaceField::slope_y ||
           field == SurfaceField::normal_x || field == SurfaceField::normal_y ||
           field == SurfaceField::normal_z;
  }

  // The scale of each surface field over the reference points: the RMS of its departure from
  // calm water. Elevation - mean level; the slope magnitude for slopes and normals (normal_z
  // departs from 1 only at second order); |c D|; the orbital speed |(u - U, v - V, w)|; J - 1;
  // the velocity divergence, from 0.
  inline SurfaceValues field_scales(const std::vector<ReferenceSolution>& reference,
                                    const SeaParameters& parameters) {
    CompensatedSum elevation;
    CompensatedSum slope;
    CompensatedSum displacement;
    CompensatedSum orbital;
    CompensatedSum jacobian;
    CompensatedSum divergence;
    for (const ReferenceSolution& solution : reference) {
      const SurfaceValues& values = solution.surface;
      const auto squared = [&](SurfaceField field, double offset) {
        const double departure = values[index_of(field)] - offset;
        return departure * departure;
      };
      elevation.add(squared(SurfaceField::elevation, parameters.mean_level_m));
      slope.add(squared(SurfaceField::slope_x, 0.0) + squared(SurfaceField::slope_y, 0.0));
      displacement.add(squared(SurfaceField::displacement_x, 0.0) +
                       squared(SurfaceField::displacement_y, 0.0));
      orbital.add(squared(SurfaceField::velocity_u, parameters.current_mps[0]) +
                  squared(SurfaceField::velocity_v, parameters.current_mps[1]) +
                  squared(SurfaceField::velocity_w, 0.0));
      jacobian.add(squared(SurfaceField::jacobian, 1.0));
      divergence.add(squared(SurfaceField::velocity_divergence, 0.0));
    }
    const double count = static_cast<double>(reference.size());
    SurfaceValues scales{};
    scales[index_of(SurfaceField::elevation)] = std::sqrt(elevation.value() / count);
    for (const SurfaceField field : {SurfaceField::slope_x,
                                     SurfaceField::slope_y,
                                     SurfaceField::normal_x,
                                     SurfaceField::normal_y,
                                     SurfaceField::normal_z}) {
      scales[index_of(field)] = std::sqrt(slope.value() / count);
    }
    for (const SurfaceField field : {SurfaceField::displacement_x, SurfaceField::displacement_y}) {
      scales[index_of(field)] = std::sqrt(displacement.value() / count);
    }
    for (const SurfaceField field :
         {SurfaceField::velocity_u, SurfaceField::velocity_v, SurfaceField::velocity_w}) {
      scales[index_of(field)] = std::sqrt(orbital.value() / count);
    }
    scales[index_of(SurfaceField::jacobian)] = std::sqrt(jacobian.value() / count);
    scales[index_of(SurfaceField::velocity_divergence)] = std::sqrt(divergence.value() / count);
    return scales;
  }

  // Every field in mask against the reference: max |GPU - reference| / scale <= tolerance.
  // Slopes and normals carry 1/J (the inverse Jacobian), so their difference is weighted by J^2
  // and compared where J >= minimum_jacobian. With choppiness 0 the label is the query point,
  // so displacement must be exactly 0 and the Jacobian exactly 1.
  inline void compare_with_reference(CheckLog& log,
                                     const std::string& label,
                                     const HostOutputs& outputs,
                                     std::uint32_t mask,
                                     const std::vector<ReferenceSolution>& reference,
                                     const SurfaceValues& scales,
                                     double choppiness,
                                     double tolerance,
                                     double minimum_jacobian) {
    for (int field = 0; field < kSurfaceFieldTotal; ++field) {
      if (((mask >> field) & 1u) == 0) {
        continue;
      }
      const SurfaceField which = surface_field_at(field);
      const std::string name = label + ", " + surface_field_name(which);
      const std::vector<float>& measured = outputs[field];
      const bool displacement =
          which == SurfaceField::displacement_x || which == SurfaceField::displacement_y;
      if (choppiness == 0.0 && (displacement || which == SurfaceField::jacobian)) {
        const float expected = displacement ? 0.0f : 1.0f;
        std::int64_t different = 0;
        for (const float value : measured) {
          different += value == expected ? 0 : 1;
        }
        log.equal(name + ": points not exactly " + format(expected) + " with choppiness 0",
                  different,
                  0);
        continue;
      }
      double worst = 0.0;
      std::int64_t skipped = 0;
      for (std::size_t point = 0; point < measured.size(); ++point) {
        const double jacobian = reference[point].surface[index_of(SurfaceField::jacobian)];
        double weight = 1.0;
        if (is_geometric(which) && choppiness > 0.0) {
          if (!(jacobian >= minimum_jacobian)) {
            ++skipped;
            continue;
          }
          weight = jacobian * jacobian;
        }
        worst = worst_of(
            worst,
            std::abs(static_cast<double>(measured[point]) - reference[point].surface[field]) *
                weight);
      }
      log.at_most(name + ": max |GPU - reference| / scale (scale " + format(scales[field]) +
                      (is_geometric(which) && choppiness > 0.0
                           ? ", weighted by J^2, " + std::to_string(skipped) + " points with J < " +
                                 format(minimum_jacobian) + " skipped"
                           : std::string()) +
                      ")",
                  worst / scales[field],
                  tolerance);
    }
  }

  inline std::int64_t folded_outputs(const HostOutputs& outputs) {
    std::int64_t folded = 0;
    for (const float value : outputs[index_of(SurfaceField::jacobian)]) {
      folded += value <= 0.0f ? 1 : 0;
    }
    return folded;
  }

  // point_count; folded_count equal to the jacobian outputs <= 0 (when requested); a finite
  // residual.
  inline void check_statistics(CheckLog& log,
                               const std::string& label,
                               const SurfaceStatistics& statistics,
                               std::size_t point_count,
                               const HostOutputs& outputs,
                               std::uint32_t mask) {
    log.equal(label + ": point_count",
              static_cast<std::int64_t>(statistics.point_count),
              static_cast<std::int64_t>(point_count));
    if ((mask & surface_bit(SurfaceField::jacobian)) != 0) {
      log.equal(label + ": folded_count equals the jacobian outputs <= 0",
                static_cast<std::int64_t>(statistics.folded_count),
                folded_outputs(outputs));
    }
    log.is_true(label + ": max_inversion_residual_m finite and >= 0",
                std::isfinite(statistics.max_inversion_residual_m) &&
                    statistics.max_inversion_residual_m >= 0.0,
                format(statistics.max_inversion_residual_m));
  }

  // Unit length, and upward (n_z >= 0, flipped where J <= 0) everywhere.
  inline void check_unit_normals(CheckLog& log,
                                 const std::string& label,
                                 const HostOutputs& outputs,
                                 double tolerance) {
    const std::vector<float>& nx = outputs[index_of(SurfaceField::normal_x)];
    const std::vector<float>& ny = outputs[index_of(SurfaceField::normal_y)];
    const std::vector<float>& nz = outputs[index_of(SurfaceField::normal_z)];
    double worst = 0.0;
    std::int64_t downward = 0;
    for (std::size_t point = 0; point < nz.size(); ++point) {
      const double x = nx[point];
      const double y = ny[point];
      const double z = nz[point];
      worst = worst_of(worst, std::abs(std::sqrt(x * x + y * y + z * z) - 1.0));
      downward += z >= 0.0 ? 0 : 1;
    }
    log.at_most(label + ": max ||normal| - 1|", worst, tolerance);
    log.equal(label + ": normals with n_z < 0 or NaN", downward, 0);
  }

  inline bool same_bits(const std::vector<float>& left, const std::vector<float>& right) {
    return left.size() == right.size() &&
           (left.empty() ||
            std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) == 0);
  }

  inline double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  // Free device memory now (bytes), after the device is idle.
  inline std::size_t free_device_bytes() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    cudaDeviceSynchronize();
    cudaMemGetInfo(&free_bytes, &total_bytes);
    return free_bytes;
  }

}  // namespace ocean_surface_test
