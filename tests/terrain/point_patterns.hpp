// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Independent point-pattern and raster statistics for the vegetation checks
// (generator_test.cpp): neighbor search, nearest-neighbor distances, Ripley's
// L against a complete-spatial-randomness (CSR) envelope simulated on the same window, a
// Thomas cluster process for the self-tests, Moran's correlogram with a permutation null, an
// exact Euclidean distance transform and the union crown cover of a set of crowns.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

#include "host_numerics.hpp"
#include "layer_files.hpp"

namespace terrain_test {

  inline double distance(const Point& a, const Point& b) {
    return std::hypot(a.x - b.x, a.y - b.y);
  }

  // ---- Neighbor search on a uniform hash grid ----

  class NeighborGrid {
   public:
    NeighborGrid(const std::vector<Point>& points, double cell_m) : points_(points), cell_(cell_m) {
      for (std::size_t index = 0; index < points.size(); ++index) {
        buckets_[key(cell_of(points[index].x), cell_of(points[index].y))].push_back(index);
      }
    }

    // Calls visit(j, d) for every other point j with distance d <= radius from point i.
    void for_each_within(std::size_t i,
                         double radius,
                         const std::function<void(std::size_t, double)>& visit) const {
      const Point& center = points_[i];
      const std::int64_t reach = static_cast<std::int64_t>(std::ceil(radius / cell_));
      const std::int64_t cx = cell_of(center.x);
      const std::int64_t cy = cell_of(center.y);
      for (std::int64_t dy = -reach; dy <= reach; ++dy) {
        for (std::int64_t dx = -reach; dx <= reach; ++dx) {
          const auto found = buckets_.find(key(cx + dx, cy + dy));
          if (found == buckets_.end()) {
            continue;
          }
          for (const std::size_t j : found->second) {
            if (j == i) {
              continue;
            }
            const double d = distance(center, points_[j]);
            if (d <= radius) {
              visit(j, d);
            }
          }
        }
      }
    }

    // Nearest other point within `limit` (index, distance); index = size() when none.
    std::pair<std::size_t, double> nearest(std::size_t i, double limit) const {
      std::size_t best = points_.size();
      double best_distance = limit;
      for_each_within(i, limit, [&](std::size_t j, double d) {
        if (d < best_distance || (d == best_distance && j < best)) {
          best = j;
          best_distance = d;
        }
      });
      return {best, best == points_.size() ? kNaN : best_distance};
    }

   private:
    std::int64_t cell_of(double coordinate) const {
      return static_cast<std::int64_t>(std::floor(coordinate / cell_));
    }
    static std::uint64_t key(std::int64_t x, std::int64_t y) {
      return (static_cast<std::uint64_t>(x + (1LL << 31)) << 32) ^
             static_cast<std::uint64_t>(y + (1LL << 31));
    }

    const std::vector<Point>& points_;
    double cell_;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> buckets_;
  };

  // ---- Ripley's L against a CSR envelope on the same window ----

  // L(r) = sqrt(K(r) / pi), K(r) = |W| / (n (n - 1)) * #{ordered pairs i != j : d_ij <= r}, without
  // edge correction: the CSR simulations use the same window and estimator, so the edge bias is the
  // same in both (the clustering check).
  inline std::vector<double> ripley_l(const std::vector<Point>& points,
                                      double window_area_m2,
                                      const std::vector<double>& radii) {
    const std::size_t n = points.size();
    std::vector<double> result(radii.size(), kNaN);
    if (n < 2 || radii.empty()) {
      return result;
    }
    const double largest = radii.back();
    NeighborGrid neighbors(points, std::max(largest, 1e-6));
    std::vector<std::int64_t> counts(radii.size(), 0);
    for (std::size_t i = 0; i < n; ++i) {
      neighbors.for_each_within(i, largest, [&](std::size_t, double d) {
        const auto first = std::lower_bound(radii.begin(), radii.end(), d);
        for (auto at = first; at != radii.end(); ++at) {
          ++counts[static_cast<std::size_t>(at - radii.begin())];
        }
      });
    }
    for (std::size_t r = 0; r < radii.size(); ++r) {
      const double k = window_area_m2 * static_cast<double>(counts[r]) /
                       (static_cast<double>(n) * static_cast<double>(n - 1));
      result[r] = std::sqrt(k / kPi);
    }
    return result;
  }

  // n points uniform on the window given as a list of whole cells of `grid`.
  inline std::vector<Point> csr_on_cells(const LayerGrid& grid,
                                         const std::vector<std::size_t>& cells,
                                         std::size_t n,
                                         SplitMix64& numbers) {
    std::vector<Point> points;
    points.reserve(n);
    for (std::size_t k = 0; k < n; ++k) {
      const std::size_t cell = cells[numbers.below(cells.size())];
      const int i = static_cast<int>(cell % static_cast<std::size_t>(grid.nx));
      const int j = static_cast<int>(cell / static_cast<std::size_t>(grid.nx));
      points.push_back({grid.x0 + (i + numbers.uniform()) * grid.spacing,
                        grid.y0 + (j + numbers.uniform()) * grid.spacing});
    }
    return points;
  }

  struct ClusteringResult {
    double statistic = kNaN;     // D_obs = max_r (L(r) - mean_0(r)) / sd_0(r)
    std::int64_t exceeding = 0;  // simulations with D_sim >= D_obs
    std::int64_t simulations = 0;
    double p_value = kNaN;          // (exceeding + 1) / (simulations + 1)
    std::vector<double> observed;   // L(r)
    std::vector<double> null_mean;  // mean L(r) under CSR
    std::vector<double> null_sd;    // SD of L(r) under CSR
  };

  // One-sided global envelope test (maximum studentized deviation) of clustering against CSR
  // with the same n on the same cells.
  inline ClusteringResult clustering_test(const std::vector<Point>& points,
                                          const LayerGrid& grid,
                                          const std::vector<std::size_t>& window_cells,
                                          const std::vector<double>& radii,
                                          int simulations,
                                          std::uint64_t seed) {
    ClusteringResult result;
    const double area = static_cast<double>(window_cells.size()) * grid.spacing * grid.spacing;
    result.observed = ripley_l(points, area, radii);
    SplitMix64 numbers(seed);
    std::vector<std::vector<double>> simulated;
    for (int s = 0; s < simulations; ++s) {
      simulated.push_back(
          ripley_l(csr_on_cells(grid, window_cells, points.size(), numbers), area, radii));
    }
    result.null_mean.assign(radii.size(), 0.0);
    result.null_sd.assign(radii.size(), 0.0);
    for (std::size_t r = 0; r < radii.size(); ++r) {
      std::vector<double> values;
      for (const auto& curve : simulated) {
        values.push_back(curve[r]);
      }
      result.null_mean[r] = mean_of(values);
      result.null_sd[r] = sd_of(values);
    }
    const auto deviation = [&](const std::vector<double>& curve) {
      double largest = -std::numeric_limits<double>::infinity();
      for (std::size_t r = 0; r < radii.size(); ++r) {
        if (result.null_sd[r] > 0.0) {
          largest = std::max(largest, (curve[r] - result.null_mean[r]) / result.null_sd[r]);
        }
      }
      return largest;
    };
    result.statistic = deviation(result.observed);
    for (const auto& curve : simulated) {
      result.exceeding += deviation(curve) >= result.statistic ? 1 : 0;
    }
    result.simulations = simulations;
    result.p_value =
        static_cast<double>(result.exceeding + 1) / static_cast<double>(simulations + 1);
    return result;
  }

  // A Thomas process (self-tests only): parents Poisson with `parents` points on the window,
  // each with Poisson(children_mean) children displaced by N(0, sigma^2) per axis; children
  // outside the window cells are dropped.
  inline std::vector<Point> thomas_on_cells(const LayerGrid& grid,
                                            const std::vector<std::size_t>& cells,
                                            std::size_t parents,
                                            double children_mean,
                                            double sigma_m,
                                            SplitMix64& numbers) {
    std::vector<char> allowed(grid.cells(), 0);
    for (const std::size_t cell : cells) {
      allowed[cell] = 1;
    }
    std::vector<Point> points;
    for (const Point& parent : csr_on_cells(grid, cells, parents, numbers)) {
      // Poisson count by inversion.
      const double limit = std::exp(-children_mean);
      int count = 0;
      for (double product = numbers.open_uniform(); product > limit;
           product *= numbers.open_uniform()) {
        ++count;
      }
      for (int child = 0; child < count; ++child) {
        const Point point{parent.x + sigma_m * numbers.normal(),
                          parent.y + sigma_m * numbers.normal()};
        if (!inside_rectangle(grid, point.x, point.y)) {
          continue;
        }
        const auto [i, j] = nearest_cell(grid, point.x, point.y);
        if (allowed[cell_index(grid, i, j)] != 0) {
          points.push_back(point);
        }
      }
    }
    return points;
  }

  // ---- Moran correlogram of a mark with a permutation null for the first bin ----

  struct Correlogram {
    double bin_width_m = 0.0;
    std::vector<double> correlation;  // per bin [b w, (b + 1) w)
    std::vector<std::int64_t> pairs;
    double first_bin_null_max = kNaN;  // largest first-bin value over the permutations
    double first_bin_null_mean = kNaN;
  };

  // values standardized by the caller (mean 0, SD 1 per group). rho_b = mean over unordered
  // pairs in bin b of v_i v_j.
  inline Correlogram moran_correlogram(const std::vector<Point>& points,
                                       const std::vector<double>& values,
                                       double bin_width_m,
                                       int bins,
                                       int permutations,
                                       std::uint64_t seed) {
    Correlogram result;
    result.bin_width_m = bin_width_m;
    result.correlation.assign(static_cast<std::size_t>(bins), 0.0);
    result.pairs.assign(static_cast<std::size_t>(bins), 0);
    const double largest = bin_width_m * bins;
    NeighborGrid neighbors(points, largest);
    std::vector<std::pair<std::size_t, std::size_t>> first_pairs;
    for (std::size_t i = 0; i < points.size(); ++i) {
      neighbors.for_each_within(i, largest, [&](std::size_t j, double d) {
        if (j <= i || d >= largest) {
          return;
        }
        const std::size_t bin = static_cast<std::size_t>(d / bin_width_m);
        result.correlation[bin] += values[i] * values[j];
        ++result.pairs[bin];
        if (bin == 0) {
          first_pairs.push_back({i, j});
        }
      });
    }
    for (std::size_t bin = 0; bin < result.correlation.size(); ++bin) {
      result.correlation[bin] =
          result.pairs[bin] > 0 ? result.correlation[bin] / static_cast<double>(result.pairs[bin])
                                : kNaN;
    }
    SplitMix64 numbers(seed);
    std::vector<double> shuffled = values;
    std::vector<double> null_values;
    for (int p = 0; p < permutations; ++p) {
      for (std::size_t k = shuffled.size(); k > 1; --k) {
        std::swap(shuffled[k - 1], shuffled[numbers.below(k)]);
      }
      double sum = 0.0;
      for (const auto& pair : first_pairs) {
        sum += shuffled[pair.first] * shuffled[pair.second];
      }
      null_values.push_back(first_pairs.empty() ? kNaN
                                                : sum / static_cast<double>(first_pairs.size()));
    }
    if (!null_values.empty()) {
      result.first_bin_null_max = *std::max_element(null_values.begin(), null_values.end());
      result.first_bin_null_mean = mean_of(null_values);
    }
    return result;
  }

  // The 1/e correlation distance (the height_correlation check): the center of the first bin whose
  // correlation is at most rho_first / e; NaN when no bin falls that low.
  inline double one_over_e_distance(const Correlogram& correlogram) {
    if (correlogram.correlation.empty() || !(correlogram.correlation[0] > 0.0)) {
      return kNaN;
    }
    const double threshold = correlogram.correlation[0] / std::exp(1.0);
    for (std::size_t bin = 1; bin < correlogram.correlation.size(); ++bin) {
      if (correlogram.correlation[bin] <= threshold) {
        return (static_cast<double>(bin) + 0.5) * correlogram.bin_width_m;
      }
    }
    return kNaN;
  }

  // ---- Exact Euclidean distance transform (Felzenszwalb and Huttenlocher, 2012) ----

  // Distance in meters from each cell center to the nearest cell center with source != 0;
  // +inf when there is no source.
  inline std::vector<double> distance_transform(const LayerGrid& grid,
                                                const std::vector<char>& source) {
    const double infinity = std::numeric_limits<double>::infinity();
    const int nx = grid.nx;
    const int ny = grid.ny;
    std::vector<double> squared(grid.cells(), infinity);
    for (std::size_t cell = 0; cell < grid.cells(); ++cell) {
      squared[cell] = source[cell] != 0 ? 0.0 : infinity;
    }
    const auto transform_1d = [&](std::vector<double>& f) {
      const int n = static_cast<int>(f.size());
      std::vector<double> d(static_cast<std::size_t>(n));
      std::vector<int> v(static_cast<std::size_t>(n));
      std::vector<double> z(static_cast<std::size_t>(n) + 1);
      int k = -1;
      for (int q = 0; q < n; ++q) {
        if (!std::isfinite(f[q])) {
          continue;
        }
        while (k >= 0) {
          const int p = v[k];
          const double s =
              ((f[q] + q * static_cast<double>(q)) - (f[p] + p * static_cast<double>(p))) /
              (2.0 * (q - p));
          if (s <= z[k]) {
            --k;
          } else {
            break;
          }
        }
        ++k;
        v[k] = q;
        z[k] = k == 0 ? -infinity
                      : ((f[q] + q * static_cast<double>(q)) -
                         (f[v[k - 1]] + v[k - 1] * static_cast<double>(v[k - 1]))) /
                            (2.0 * (q - v[k - 1]));
        z[k + 1] = infinity;
      }
      if (k < 0) {
        return;  // no finite value: unchanged (all infinite)
      }
      int at = 0;
      for (int q = 0; q < n; ++q) {
        while (z[at + 1] < q) {
          ++at;
        }
        const double offset = q - v[at];
        d[q] = offset * offset + f[v[at]];
      }
      f = d;
    };
    std::vector<double> line;
    for (int j = 0; j < ny; ++j) {
      line.assign(squared.begin() + static_cast<std::ptrdiff_t>(j) * nx,
                  squared.begin() + static_cast<std::ptrdiff_t>(j + 1) * nx);
      transform_1d(line);
      std::copy(line.begin(), line.end(), squared.begin() + static_cast<std::ptrdiff_t>(j) * nx);
    }
    line.resize(static_cast<std::size_t>(ny));
    for (int i = 0; i < nx; ++i) {
      for (int j = 0; j < ny; ++j) {
        line[static_cast<std::size_t>(j)] = squared[cell_index(grid, i, j)];
      }
      transform_1d(line);
      for (int j = 0; j < ny; ++j) {
        squared[cell_index(grid, i, j)] = line[static_cast<std::size_t>(j)];
      }
    }
    for (double& value : squared) {
      value = std::sqrt(value) * grid.spacing;
    }
    return squared;
  }

  // ---- Union crown cover from the instance table ----

  // A crown footprint: an ellipse (semi-axes a >= b, rotation of a from +x toward +y), or for
  // the hedgerow template a rectangle 2a x 2b with the same rotation.
  struct Footprint {
    double x = 0.0;
    double y = 0.0;
    double a = 0.0;
    double b = 0.0;
    double rotation = 0.0;
    bool rectangle = false;

    bool contains(double px, double py) const {
      const double dx = px - x;
      const double dy = py - y;
      const double c = std::cos(rotation);
      const double s = std::sin(rotation);
      const double u = c * dx + s * dy;
      const double v = -s * dx + c * dy;
      if (rectangle) {
        return std::abs(u) <= a && std::abs(v) <= b;
      }
      return (u / a) * (u / a) + (v / b) * (v / b) <= 1.0;
    }
  };

  inline constexpr int kSupersampling = 4;  // 4 x 4 sub-points per cell

  // Fraction of each cell's 16 sub-points inside the union of the footprints.
  inline std::vector<double> union_cover(const LayerGrid& grid,
                                         const std::vector<Footprint>& crowns) {
    std::vector<std::uint16_t> covered(grid.cells(), 0);
    const double step = grid.spacing / kSupersampling;
    for (const Footprint& crown : crowns) {
      const double reach = std::max(crown.a, crown.b) * (crown.rectangle ? std::sqrt(2.0) : 1.0);
      const int i_low =
          std::max(0, static_cast<int>(std::floor((crown.x - reach - grid.x0) / grid.spacing)));
      const int i_high =
          std::min(grid.nx - 1,
                   static_cast<int>(std::floor((crown.x + reach - grid.x0) / grid.spacing)));
      const int j_low =
          std::max(0, static_cast<int>(std::floor((crown.y - reach - grid.y0) / grid.spacing)));
      const int j_high =
          std::min(grid.ny - 1,
                   static_cast<int>(std::floor((crown.y + reach - grid.y0) / grid.spacing)));
      for (int j = j_low; j <= j_high; ++j) {
        for (int i = i_low; i <= i_high; ++i) {
          std::uint16_t& mask = covered[cell_index(grid, i, j)];
          for (int sj = 0; sj < kSupersampling; ++sj) {
            for (int si = 0; si < kSupersampling; ++si) {
              const double px = grid.x0 + i * grid.spacing + (si + 0.5) * step;
              const double py = grid.y0 + j * grid.spacing + (sj + 0.5) * step;
              if (crown.contains(px, py)) {
                mask = static_cast<std::uint16_t>(mask | (1u << (sj * kSupersampling + si)));
              }
            }
          }
        }
      }
    }
    std::vector<double> cover(grid.cells(), 0.0);
    for (std::size_t cell = 0; cell < grid.cells(); ++cell) {
      int bits = 0;
      for (std::uint16_t mask = covered[cell]; mask != 0;
           mask = static_cast<std::uint16_t>(mask & (mask - 1))) {
        ++bits;
      }
      cover[cell] = static_cast<double>(bits) / (kSupersampling * kSupersampling);
    }
    return cover;
  }

}  // namespace terrain_test
