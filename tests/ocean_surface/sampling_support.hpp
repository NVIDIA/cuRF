// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the sampling checks: an FP64 modal sum over the realized h0 bins read through each
// tile's prefiltered cubic B-spline (or with exact phases), with an optional band limit applied
// by the test itself; the Newton inversion the surface performs, in FP64; the velocity
// divergence of every mode; a k_max between two bin radii; one-tile sea inputs; a counting
// allocator; and the inspection of a captured CUDA graph for host work. Expected values never
// come from the plugin: it is called only to realize the sea (resolve_sea_parameters,
// plan_cascade, initial_spectrum).

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <curf/core/allocator.hpp>
#include <curf/core/constants.hpp>
#include <curf/simulation/interfaces.hpp>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "bound_waves_support.hpp"
#include "cascade/cascade_plan.hpp"
#include "low_rank_support.hpp"
#include "sampling/sea_surface.hpp"
#include "spectrum/sea_inputs.hpp"
#include "surface_support.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace ocean_surface_test::sampling {

  using Complex = std::complex<double>;

  // ---- The modal sum read through the splines ----

  // Tile-field sums at one label (TileField indices; the elevation Hessian entries are not
  // formed) and the horizontal divergence of the orbital velocity there.
  struct LabelRead {
    LabelValues label{};
    double divergence = 0.0;  // du/da_x + dv/da_y (1/s)
  };

  // The sum over every kept bin of every tile of ExactSea's per-mode multipliers
  // (surface_support.hpp), with e^(i k.a) replaced by its reading through the tile's
  // prefiltered cubic B-spline (tile point m at m L / N, coefficients
  // e^(i u m) / beta(u), read with B(t - d), d = -1..2), or kept exact. A bin is kept when
  // |k| = hypot(i dk, j dk) < k_max. The divergence of mode k is -omega |k| Im(h~- e^(i k.a))
  // (the u and v multipliers omega k^ times i k, summed), with h~- = h~+ - h~-.
  class SplineSea {
   public:
    SplineSea(const ExactSea& exact,
              const SeaParameters& parameters,
              double k_max_rad_m,
              bool spline_reading)
        : spline_(spline_reading) {
      current_mps_[0] = parameters.current_mps[0];
      current_mps_[1] = parameters.current_mps[1];
      for (const ExactTile& tile : exact.tiles()) {
        ExactTile kept = tile;
        kept.bins.clear();
        for (const ExactBin& bin : tile.bins) {
          if (std::hypot(bin.i * tile.bin_rad_m, bin.j * tile.bin_rad_m) < k_max_rad_m) {
            kept.bins.push_back(bin);
          }
        }
        kept_bins_ += kept.bins.size();
        tiles_.push_back(std::move(kept));
      }
    }

    LabelRead read(double ax_m, double ay_m) const {
      std::array<double, kFieldCount> sums{};
      double divergence = 0.0;
      std::vector<Complex> x_phase;
      std::vector<Complex> y_phase;
      for (const ExactTile& tile : tiles_) {
        if (tile.bins.empty()) {
          continue;
        }
        const int half = tile.n / 2;
        axis_phases(tile, ax_m, x_phase);
        axis_phases(tile, ay_m, y_phase);
        for (const ExactBin& bin : tile.bins) {
          const Complex phase = x_phase[bin.i + half] * y_phase[bin.j + half];
          const Complex wave = bin.sum * phase;
          const Complex orbital = bin.difference * phase;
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
          divergence -= omega_rad_s * k_rad_m * orbital.imag();
        }
      }
      sums[index_of(TileField::velocity_u)] += current_mps_[0];
      sums[index_of(TileField::velocity_v)] += current_mps_[1];
      LabelRead result;
      result.label = sums;
      result.divergence = divergence;
      return result;
    }

    std::size_t kept_bins() const { return kept_bins_; }

    // The largest prefilter gain 1 / (beta(u_x) beta(u_y)) over the kept bins: how much larger
    // a B-spline coefficient array can be than the field it represents, per mode.
    double largest_prefilter_gain() const {
      double largest = 1.0;
      for (const ExactTile& tile : tiles_) {
        for (const ExactBin& bin : tile.bins) {
          const double gain = 1.0 / (spline_prefilter(kTwoPi * bin.i / tile.n) *
                                     spline_prefilter(kTwoPi * bin.j / tile.n));
          largest = std::max(largest, gain);
        }
      }
      return largest;
    }

   private:
    // e^(i k a) per signed index of one axis, exact or read through the spline.
    void axis_phases(const ExactTile& tile, double position_m, std::vector<Complex>& phases) const {
      const int half = tile.n / 2;
      phases.resize(static_cast<std::size_t>(tile.n));
      if (!spline_) {
        for (int index = -half; index < half; ++index) {
          phases[index + half] = std::polar(1.0, tile.bin_rad_m * index * position_m);
        }
        return;
      }
      const double cell = position_m / (tile.size_m / tile.n);
      const double base = std::floor(cell);
      const double fraction = cell - base;
      // e^(i u m0) depends on m0 only modulo N.
      const std::int64_t wrapped = ((static_cast<std::int64_t>(base) % tile.n) + tile.n) % tile.n;
      for (int index = -half; index < half; ++index) {
        const double phase_step = kTwoPi * index / tile.n;
        phases[index + half] = std::polar(1.0, phase_step * static_cast<double>(wrapped)) *
                               low_rank::spline_reading(phase_step, fraction);
      }
    }

    bool spline_;
    double current_mps_[2];
    std::vector<ExactTile> tiles_;
    std::size_t kept_bins_ = 0;
  };

  // ---- The inversion the surface performs, in FP64 ----

  struct Solved {
    Position label_m{};
    LabelRead read{};
    SurfaceValues surface{};  // surface_from_label of the read at the label
  };

  // `iterations` undamped Newton steps on a + c D(a) = x from a0 = x with
  // (I + c dD)^-1 from the Dxx, Dyy, Dxy reads, a step where |J| < 1e-12 skipped; then the
  // fields at a_n. With c = 0 the label stays x exactly.
  inline Solved solve(const SplineSea& sea,
                      double choppiness,
                      double mean_level_m,
                      double x_m,
                      double y_m,
                      int iterations) {
    double ax_m = x_m;
    double ay_m = y_m;
    LabelRead values = sea.read(ax_m, ay_m);
    for (int step = 0; step < iterations && choppiness != 0.0; ++step) {
      const LabelValues& label = values.label;
      const double fx_m = ax_m + choppiness * label[index_of(TileField::displacement_x)] - x_m;
      const double fy_m = ay_m + choppiness * label[index_of(TileField::displacement_y)] - y_m;
      const double a = 1.0 + choppiness * label[index_of(TileField::displacement_xx)];
      const double b = choppiness * label[index_of(TileField::displacement_xy)];
      const double c = 1.0 + choppiness * label[index_of(TileField::displacement_yy)];
      const double determinant = a * c - b * b;
      if (std::abs(determinant) >= 1e-12) {
        ax_m -= (c * fx_m - b * fy_m) / determinant;
        ay_m -= (a * fy_m - b * fx_m) / determinant;
      }
      values = sea.read(ax_m, ay_m);
    }
    Solved solved;
    solved.label_m = {ax_m, ay_m};
    solved.read = values;
    solved.surface = surface_from_label(values.label, choppiness, mean_level_m);
    solved.surface[index_of(SurfaceField::velocity_divergence)] = values.divergence;
    return solved;
  }

  // The reference value of column `component` of an EnvField at a solved point.
  inline double reference_value(std::uint32_t field, int component, const Solved& solved) {
    const SurfaceValues& surface = solved.surface;
    switch (field) {
      case curf::kEnvElevation:
        return surface[index_of(SurfaceField::elevation)];
      case curf::kEnvSlope:
        return surface[index_of(component == 0 ? SurfaceField::slope_x : SurfaceField::slope_y)];
      case curf::kEnvOrbitalVelocity:
        return surface[index_of(component == 0   ? SurfaceField::velocity_u
                                : component == 1 ? SurfaceField::velocity_v
                                                 : SurfaceField::velocity_w)];
      case curf::kEnvDisplacement:
        return surface[index_of(component == 0 ? SurfaceField::displacement_x
                                               : SurfaceField::displacement_y)];
      case curf::kEnvJacobian:
        return surface[index_of(SurfaceField::jacobian)];
      case curf::kEnvVelocityDivergence:
        return solved.read.divergence;
      default:
        return std::numeric_limits<double>::quiet_NaN();
    }
  }

  // The calm-water value a field departs from: the mean level, the current, 1 for the
  // Jacobian, 0 otherwise.
  inline double calm_value(std::uint32_t field, int component, const SeaParameters& parameters) {
    switch (field) {
      case curf::kEnvElevation:
        return parameters.mean_level_m;
      case curf::kEnvOrbitalVelocity:
        return component < 2 ? parameters.current_mps[component] : 0.0;
      case curf::kEnvJacobian:
        return 1.0;
      default:
        return 0.0;
    }
  }

  // ---- Band limits between bin radii ----

  // A k_max strictly between two consecutive distinct bin radii hypot(i, j) dk of a tile, the
  // pair that brackets `target`; margin is the distance to the nearer of the two.
  struct BandEdge {
    double k_max_rad_m = 0.0;
    double margin_rad_m = 0.0;
  };

  inline BandEdge band_edge_near(const TileBand& tile, double target_rad_m) {
    const double bin_rad_m = kTwoPi / tile.size_m;
    std::vector<std::int64_t> radii_squared;
    const int half = tile.n / 2;
    for (int j = -half; j < half; ++j) {
      for (int i = -half; i < half; ++i) {
        radii_squared.push_back(static_cast<std::int64_t>(i) * i +
                                static_cast<std::int64_t>(j) * j);
      }
    }
    std::sort(radii_squared.begin(), radii_squared.end());
    radii_squared.erase(std::unique(radii_squared.begin(), radii_squared.end()),
                        radii_squared.end());
    BandEdge edge;
    for (std::size_t index = 1; index < radii_squared.size(); ++index) {
      const double upper = std::sqrt(static_cast<double>(radii_squared[index])) * bin_rad_m;
      if (upper >= target_rad_m) {
        const double lower = std::sqrt(static_cast<double>(radii_squared[index - 1])) * bin_rad_m;
        edge.k_max_rad_m = 0.5 * (lower + upper);
        edge.margin_rad_m = 0.5 * (upper - lower);
        return edge;
      }
    }
    return edge;
  }

  // The same over several tiles: the target's bracket in every tile, and the k_max that is
  // farthest from every tile's radii among the per-tile midpoints.
  inline BandEdge band_edge_near(const CascadePlan& plan, double target_rad_m) {
    BandEdge best;
    for (const TileBand& candidate_tile : plan.tiles) {
      const BandEdge candidate = band_edge_near(candidate_tile, target_rad_m);
      double margin = std::numeric_limits<double>::infinity();
      for (const TileBand& tile : plan.tiles) {
        const double bin_rad_m = kTwoPi / tile.size_m;
        const double cell = candidate.k_max_rad_m / bin_rad_m;
        // The nearest radius hypot(i, j) to k_max / dk: check the integer radii squared around.
        const double squared = cell * cell;
        const double below = std::floor(squared);
        const double above = std::ceil(squared);
        margin = std::min(margin, (cell - std::sqrt(below)) * bin_rad_m);
        margin = std::min(margin, (std::sqrt(above) - cell) * bin_rad_m);
      }
      if (margin > best.margin_rad_m) {
        best = {candidate.k_max_rad_m, margin};
      }
    }
    return best;
  }

  // ---- One-tile seas as model inputs ----

  // The inputs of bound::single_tile_sea (one tile of size L0 = ceil(1.02 * 8 pi / k_min) m and
  // N points, the region one tile) with the band top at k_max_rad_m: region.spacing_m =
  // pi / k_max. The plan's band is then [k_min, k_max).
  inline bool single_tile_inputs(CheckLog& log,
                                 const bound::SingleTileCase& sea_case,
                                 double k_max_rad_m,
                                 curf::ocean_surface::SeaInputs& inputs,
                                 bound::SingleTileSea& sea) {
    // The probe fixes the tile size (from k_min only); its own band (sea_case's k_max_over_peak
    // or k_max_over_edge) must satisfy the plan rules, so callers choose one that does.
    if (!bound::single_tile_sea(log, sea_case, sea)) {
      return false;
    }
    inputs = curf::ocean_surface::SeaInputs{};
    inputs.sea_state = sea_case.sea_state;
    inputs.direction_deg = sea_case.direction_deg;
    inputs.seed = sea_case.seed;
    inputs.choppiness = sea_case.choppiness;
    inputs.mean_level_m = sea_case.mean_level_m;
    inputs.current_mps[0] = sea_case.current_mps[0];
    inputs.current_mps[1] = sea_case.current_mps[1];
    inputs.second_order.enabled = sea_case.second_order;
    inputs.second_order.rank = sea_case.rank;
    inputs.region.extent_m[0] = sea.tile.size_m;
    inputs.region.extent_m[1] = sea.tile.size_m;
    inputs.region.spacing_m = kPi / k_max_rad_m;
    inputs.cascade = {{sea.tile.size_m, sea_case.n}};
    curf::ocean_surface::SeaParameters parameters{};
    CascadePlan plan;
    if (!quiet_status_ok(log,
                         "resolve_sea_parameters (one tile, k_max " + format(k_max_rad_m) + ")",
                         curf::ocean_surface::resolve_sea_parameters(inputs, parameters)) ||
        !quiet_status_ok(log,
                         "plan_cascade (one tile, k_max " + format(k_max_rad_m) + ")",
                         curf::ocean_surface::plan_cascade(parameters, plan))) {
      return false;
    }
    if (plan.tiles.size() != 1) {
      return log.is_true("one-tile plan", false, std::to_string(plan.tiles.size()) + " tiles");
    }
    sea.parameters = parameters;
    sea.tile = plan.tiles[0];
    return true;
  }

  // ---- An allocator that counts the calls it forwards ----

  class CountingAllocator final : public curf::IAllocator {
   public:
    explicit CountingAllocator(curf::IAllocator* inner) : inner_(inner) {}

    void* allocate(std::size_t bytes, cudaStream_t stream) noexcept override {
      allocations_.fetch_add(1);
      return inner_->allocate(bytes, stream);
    }

    void deallocate(void* pointer, std::size_t bytes, cudaStream_t stream) noexcept override {
      deallocations_.fetch_add(1);
      inner_->deallocate(pointer, bytes, stream);
    }

    std::int64_t allocations() const { return allocations_.load(); }
    std::int64_t deallocations() const { return deallocations_.load(); }

   private:
    curf::IAllocator* inner_;
    std::atomic<std::int64_t> allocations_{0};
    std::atomic<std::int64_t> deallocations_{0};
  };

  // ---- Host work in a captured graph ----

  struct GraphCensus {
    std::int64_t nodes = 0;
    std::int64_t kernels = 0;
    std::int64_t host_nodes = 0;        // cudaGraphNodeTypeHost
    std::int64_t allocation_nodes = 0;  // cudaGraphNodeTypeMemAlloc or MemFree
    std::int64_t host_copies = 0;       // memcpy nodes that touch host memory
    std::int64_t unknown_copies = 0;    // memcpy nodes whose endpoints could not be resolved
    bool inspected = true;
  };

  inline bool device_pointer(const void* pointer) {
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, pointer) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return attributes.type == cudaMemoryTypeDevice;
  }

  inline void take_census(cudaGraph_t graph, GraphCensus& census) {
    std::size_t count = 0;
    if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess) {
      census.inspected = false;
      return;
    }
    std::vector<cudaGraphNode_t> nodes(count);
    if (count > 0 && cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess) {
      census.inspected = false;
      return;
    }
    for (const cudaGraphNode_t node : nodes) {
      cudaGraphNodeType type{};
      if (cudaGraphNodeGetType(node, &type) != cudaSuccess) {
        census.inspected = false;
        continue;
      }
      ++census.nodes;
      switch (type) {
        case cudaGraphNodeTypeKernel:
          ++census.kernels;
          break;
        case cudaGraphNodeTypeHost:
          ++census.host_nodes;
          break;
        case cudaGraphNodeTypeMemAlloc:
        case cudaGraphNodeTypeMemFree:
          ++census.allocation_nodes;
          break;
        case cudaGraphNodeTypeMemcpy: {
          cudaMemcpy3DParms parameters{};
          if (cudaGraphMemcpyNodeGetParams(node, &parameters) != cudaSuccess) {
            ++census.unknown_copies;
            break;
          }
          const bool device_kind = parameters.kind == cudaMemcpyDeviceToDevice;
          const bool device_ends =
              parameters.srcArray == nullptr && parameters.dstArray == nullptr &&
              device_pointer(parameters.srcPtr.ptr) && device_pointer(parameters.dstPtr.ptr);
          if (parameters.kind == cudaMemcpyHostToDevice ||
              parameters.kind == cudaMemcpyDeviceToHost ||
              parameters.kind == cudaMemcpyHostToHost) {
            ++census.host_copies;
          } else if (!device_kind && !device_ends) {
            ++census.host_copies;
          }
          break;
        }
        case cudaGraphNodeTypeGraph: {
          cudaGraph_t child = nullptr;
          if (cudaGraphChildGraphNodeGetGraph(node, &child) == cudaSuccess) {
            take_census(child, census);
          } else {
            census.inspected = false;
          }
          break;
        }
        default:
          break;  // memset, empty, event record and wait: device-side
      }
    }
  }

}  // namespace ocean_surface_test::sampling
