// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The FP64 host evaluation of the terrain fields from exported layers. Each expected
// value carries its own tolerance, derived from the FP32 arithmetic of a device evaluation.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "layer_files.hpp"

namespace terrain_test {

  // EnvField bits. The model tests static_assert these against the
  // contract; the host tests use them without it.
  inline constexpr std::uint32_t kBitElevation = 1u << 0;
  inline constexpr std::uint32_t kBitSlope = 1u << 1;
  inline constexpr std::uint32_t kBitWetness = 1u << 3;
  inline constexpr std::uint32_t kBitLandCover = 1u << 9;
  inline constexpr std::uint32_t kBitCanopy = 1u << 10;
  inline constexpr std::uint32_t kBitSoilRoughness = 1u << 11;
  inline constexpr std::uint32_t kBitRowDirection = 1u << 12;
  inline constexpr std::uint32_t kTerrainFields = kBitElevation | kBitSlope | kBitWetness |
                                                  kBitLandCover | kBitCanopy | kBitSoilRoughness |
                                                  kBitRowDirection;

  // Columns per bit (k); 0 for a bit the terrain does not provide.
  inline int terrain_components(std::uint32_t bit) {
    switch (bit) {
      case kBitElevation:
        return 1;
      case kBitSlope:
        return 2;
      case kBitWetness:
        return 1;
      case kBitLandCover:
        return 1;
      case kBitCanopy:
        return 4;
      case kBitSoilRoughness:
        return 2;
      case kBitRowDirection:
        return 1;
      default:
        return 0;
    }
  }

  // K of out [N, K]: the requested fields in ascending bit order, each with its k.
  inline int terrain_columns(std::uint32_t mask) {
    int columns = 0;
    for (int bit = 0; bit < 32; ++bit) {
      if (((mask >> bit) & 1u) != 0) {
        columns += terrain_components(1u << bit);
      }
    }
    return columns;
  }

  // The first column of `bit` in out [N, K] for `mask`; -1 when absent.
  inline int terrain_column_of(std::uint32_t mask, std::uint32_t bit) {
    if ((mask & bit) == 0) {
      return -1;
    }
    int column = 0;
    for (int other = 0; other < 32 && (1u << other) != bit; ++other) {
      if (((mask >> other) & 1u) != 0) {
        column += terrain_components(1u << other);
      }
    }
    return column;
  }

  // One expected output value: exact (bitwise, NaN equal to NaN) or within `tolerance`.
  struct Expected {
    double value = kNaN;
    double tolerance = 0.0;
    bool exact = true;

    bool accepts(float measured) const {
      if (std::isnan(value)) {
        return std::isnan(measured);
      }
      if (exact) {
        return static_cast<double>(measured) == value;
      }
      return std::abs(static_cast<double>(measured) - value) <= tolerance;
    }
  };

  inline constexpr double kRounding = 0x1p-20;  // 16 FP32 ulps of a stencil value

  // Position uncertainty of a device evaluation, in cells: the FP32
  // forming of x - x0 from the f64 anchor, the f32 point and the origin.
  inline double position_uncertainty_cells(const LayerGrid& grid, double x, double y) {
    const double coordinate = std::max(std::abs(x), std::abs(y)) +
                              std::max(std::abs(grid.x0), std::abs(grid.y0)) +
                              static_cast<double>(std::max(grid.nx, grid.ny)) * grid.spacing;
    return kRounding * (coordinate / grid.spacing + 1.0);
  }

  // Distance, in cells, of a point from the nearest line where a nearest-cell choice (cell
  // edges) or a bilinear stencil (cell centers) changes; the tests keep points >= 0.01 away.
  inline double switch_margin_cells(const LayerGrid& grid, double x, double y) {
    const auto margin = [](double s) {
      const double half_steps = s * 2.0;
      return std::abs(half_steps - std::round(half_steps)) * 0.5;
    };
    return std::min(margin((x - grid.x0) / grid.spacing), margin((y - grid.y0) / grid.spacing));
  }

  // Bilinear stencil of a point: cells (i0, i0 + 1) x (j0, j0 + 1) and weights.
  struct Stencil {
    std::array<int, 2> i{};
    std::array<int, 2> j{};
    double tx = 0.0;
    double ty = 0.0;
  };

  inline Stencil bilinear_stencil(const LayerGrid& grid, double x, double y) {
    Stencil stencil;
    const auto axis = [](double s, int n, std::array<int, 2>& index, double& t) {
      const double u = std::clamp(s - 0.5, 0.0, static_cast<double>(n - 1));
      const int low = std::min(static_cast<int>(std::floor(u)), std::max(n - 2, 0));
      index = {low, std::min(low + 1, n - 1)};
      t = u - static_cast<double>(low);
    };
    axis((x - grid.x0) / grid.spacing, grid.nx, stencil.i, stencil.tx);
    axis((y - grid.y0) / grid.spacing, grid.ny, stencil.j, stencil.ty);
    return stencil;
  }

  // FP64 bilinear value and tolerance of a cell function `value(i, j)`.
  template <typename CellValue>
  Expected bilinear_expected(const LayerGrid& grid,
                             const Stencil& stencil,
                             double position_cells,
                             const CellValue& value) {
    const double v00 = value(stencil.i[0], stencil.j[0]);
    const double v10 = value(stencil.i[1], stencil.j[0]);
    const double v01 = value(stencil.i[0], stencil.j[1]);
    const double v11 = value(stencil.i[1], stencil.j[1]);
    Expected expected;
    expected.exact = false;
    const double tx = stencil.tx;
    const double ty = stencil.ty;
    expected.value =
        (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11);
    const std::array<double, 4> values{v00, v10, v01, v11};
    double largest = 0.0;
    double spread = 0.0;
    for (const double a : values) {
      largest = std::max(largest, std::abs(a));
      for (const double b : values) {
        spread = std::max(spread, std::abs(a - b));
      }
    }
    (void)grid;
    expected.tolerance = kRounding * largest + 2.0 * spread * position_cells;
    return expected;
  }

  // FP64 central-difference gradient of the elevation layer at cell (i, j); one-sided first
  // differences on the border cells.
  inline std::array<double, 2> cell_gradient(const LayerGrid& grid,
                                             const std::vector<float>& elevation,
                                             int i,
                                             int j) {
    const auto h = [&](int a, int b) {
      return static_cast<double>(elevation[cell_index(grid, a, b)]);
    };
    const int il = std::max(i - 1, 0);
    const int ih = std::min(i + 1, grid.nx - 1);
    const int jl = std::max(j - 1, 0);
    const int jh = std::min(j + 1, grid.ny - 1);
    return {(h(ih, j) - h(il, j)) / (static_cast<double>(ih - il) * grid.spacing),
            (h(i, jh) - h(i, jl)) / (static_cast<double>(jh - jl) * grid.spacing)};
  }

  // The expected row of out [N, K] for one point at absolute scene position (x, y).
  inline std::vector<Expected> expected_row(const HostLayers& layers,
                                            std::uint32_t mask,
                                            double x,
                                            double y) {
    const LayerGrid& grid = layers.grid();
    std::vector<Expected> row;
    const int columns = terrain_columns(mask);
    if (!std::isfinite(x) || !std::isfinite(y) || !inside_rectangle(grid, x, y)) {
      row.assign(static_cast<std::size_t>(columns), Expected{});
      return row;
    }
    const double position = position_uncertainty_cells(grid, x, y);
    const Stencil stencil = bilinear_stencil(grid, x, y);
    const auto [ni, nj] = nearest_cell(grid, x, y);
    const std::size_t nearest = cell_index(grid, ni, nj);
    const auto layer_value = [&](const char* name) {
      const std::vector<float>* values = &layers.layer(name);
      return [values, &grid](int i, int j) {
        return static_cast<double>((*values)[cell_index(grid, i, j)]);
      };
    };
    const auto exact = [](double value) {
      Expected expected;
      expected.value = value;
      return expected;
    };
    if ((mask & kBitElevation) != 0) {
      row.push_back(bilinear_expected(grid, stencil, position, layer_value("elevation")));
    }
    if ((mask & kBitSlope) != 0) {
      const std::vector<float>& elevation = layers.layer("elevation");
      double largest_height = 0.0;
      for (int dj = -1; dj <= 2; ++dj) {
        for (int di = -1; di <= 2; ++di) {
          const int i = std::clamp(stencil.i[0] + di, 0, grid.nx - 1);
          const int j = std::clamp(stencil.j[0] + dj, 0, grid.ny - 1);
          largest_height =
              std::max(largest_height,
                       std::abs(static_cast<double>(elevation[cell_index(grid, i, j)])));
        }
      }
      for (int axis = 0; axis < 2; ++axis) {
        Expected component = bilinear_expected(grid, stencil, position, [&](int i, int j) {
          return cell_gradient(grid, elevation, i, j)[static_cast<std::size_t>(axis)];
        });
        component.tolerance += 2.0 * kRounding * largest_height / grid.spacing;
        row.push_back(component);
      }
    }
    if ((mask & kBitWetness) != 0) {
      row.push_back(bilinear_expected(grid, stencil, position, layer_value("soil_moisture")));
    }
    if ((mask & kBitLandCover) != 0) {
      row.push_back(exact(static_cast<double>(layers.classes()[nearest])));
    }
    if ((mask & kBitCanopy) != 0) {
      const std::vector<std::uint8_t>& templates = layers.templates();
      const std::uint8_t first = templates[cell_index(grid, stencil.i[0], stencil.j[0])];
      bool one_template = true;
      for (const int i : stencil.i) {
        for (const int j : stencil.j) {
          one_template = one_template && templates[cell_index(grid, i, j)] == first;
        }
      }
      for (const char* name : {"canopy_top", "canopy_base"}) {
        if (one_template) {
          row.push_back(bilinear_expected(grid, stencil, position, layer_value(name)));
        } else {
          row.push_back(exact(static_cast<double>(layers.layer(name)[nearest])));
        }
      }
      row.push_back(bilinear_expected(grid, stencil, position, layer_value("canopy_density")));
      const std::uint8_t id = templates[nearest];
      row.push_back(exact(id == kNoTemplate ? -1.0 : static_cast<double>(id)));
    }
    if ((mask & kBitSoilRoughness) != 0) {
      row.push_back(bilinear_expected(grid, stencil, position, layer_value("soil_rms_height")));
      row.push_back(
          bilinear_expected(grid, stencil, position, layer_value("soil_correlation_length")));
    }
    if ((mask & kBitRowDirection) != 0) {
      row.push_back(exact(static_cast<double>(layers.layer("row_direction")[nearest])));
    }
    return row;
  }

  // True when the point is within 1.5 cells of the rectangle's border, where the slope uses
  // one-sided differences (only finiteness is checked there).
  inline bool near_border(const LayerGrid& grid, double x, double y) {
    const double margin = 1.5 * grid.spacing;
    return x < grid.x0 + margin || x > grid.x0 + grid.nx * grid.spacing - margin ||
           y < grid.y0 + margin || y > grid.y0 + grid.ny * grid.spacing - margin;
  }

}  // namespace terrain_test
