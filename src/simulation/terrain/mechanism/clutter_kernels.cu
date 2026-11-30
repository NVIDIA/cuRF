// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Kernels of curf.terrain.clutter (docs/explanation/simulation/physics/terrain.md). Layers
 * are read with the surface model's sampling rules in FP64 positions; the horizon test is `march`.
 * Every draw is a keyed Philox draw of (seed, component, patch, layer, draw), so a carrier never
 * depends on its tile, block, row or launch.
 */
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cub/device/device_select.cuh>
#include <curf/core/constants.hpp>
#include <curf/core/rng.hpp>
#include <curf/simulation/land/internal_motion.hpp>
#include <limits>
#include <vector>

#include "generator/vegetation_templates.hpp"
#include "mechanism/clutter_kernels.hpp"

namespace curf::terrain::clutter {
  namespace {
    constexpr int kThreads = 256;
    constexpr int kMaximumBlocks = 65535;
    constexpr int kExtremeBlocks = 1024;
    constexpr int kExtremeCount = 5;
    // A ray closer to vertical than this horizontal range is tested on its own column.
    constexpr double kVerticalRange_m = 1e-6;
    // The knot TX is rounded to this grid (2^-20 m), so the rows of one knot interval share it
    // bitwise (their extrapolations differ only by rounding) and the carrier kernel reuses their
    // horizon test.
    constexpr double kKnotGrid_per_m = 1048576.0;
    // Billingsley DC/AC ratio r = 489.8 w^-1.55 f^-1.21
    // (docs/explanation/simulation/physics/land-clutter.md): the carrier exponent scales the ratio
    // from the reference carrier to each row's carrier.
    constexpr double kRatioCarrierExponent = -1.21;
    // RowState::srp_window of a row that no window names as its nominal transmission.
    constexpr std::int32_t kNoWindow = 0x7fffffff;

    int block_count(std::int64_t items) {
      return static_cast<int>(
          std::clamp<std::int64_t>((items + kThreads - 1) / kThreads, 1, kMaximumBlocks));
    }

    // ---- Layer sampling ----

    struct Stencil {
      int i0, i1, j0, j1;
      double tx, ty;
      int nearest_i, nearest_j;
    };

    // s is the position in cells from the rectangle's edge, in [0, n].
    __device__ void axis_stencil(double s, int n, int& low, int& high, double& t, int& nearest) {
      const double u = fmin(fmax(s - 0.5, 0.0), static_cast<double>(n - 1));
      low = min(static_cast<int>(floor(u)), max(n - 2, 0));
      high = min(low + 1, n - 1);
      t = u - static_cast<double>(low);
      nearest = min(max(static_cast<int>(floor(s)), 0), n - 1);
    }

    // The closed layer rectangle.
    __host__ __device__ bool inside(const LayerGrid& grid, double x_m, double y_m) {
      return x_m >= grid.origin_m[0] && x_m <= grid.origin_m[0] + grid.nx * grid.spacing_m &&
             y_m >= grid.origin_m[1] && y_m <= grid.origin_m[1] + grid.ny * grid.spacing_m;
    }

    __device__ Stencil stencil_at(const LayerGrid& grid, double x_m, double y_m) {
      Stencil s{};
      axis_stencil((x_m - grid.origin_m[0]) / grid.spacing_m,
                   grid.nx,
                   s.i0,
                   s.i1,
                   s.tx,
                   s.nearest_i);
      axis_stencil((y_m - grid.origin_m[1]) / grid.spacing_m,
                   grid.ny,
                   s.j0,
                   s.j1,
                   s.ty,
                   s.nearest_j);
      return s;
    }

    __host__ __device__ std::size_t cell_index(const LayerGrid& grid, int i, int j) {
      return static_cast<std::size_t>(j) * static_cast<std::size_t>(grid.nx) +
             static_cast<std::size_t>(i);
    }

    __device__ std::size_t nearest_cell(const LayerGrid& grid, const Stencil& s) {
      return cell_index(grid, s.nearest_i, s.nearest_j);
    }

    __device__ double lerp2(double v00, double v10, double v01, double v11, double tx, double ty) {
      return (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11);
    }

    __device__ double bilinear(const float* layer, const LayerGrid& grid, const Stencil& s) {
      return lerp2(layer[cell_index(grid, s.i0, s.j0)],
                   layer[cell_index(grid, s.i1, s.j0)],
                   layer[cell_index(grid, s.i0, s.j1)],
                   layer[cell_index(grid, s.i1, s.j1)],
                   s.tx,
                   s.ty);
    }

    // Central difference of the elevation at cell (i, j), one-sided on the border.
    __device__ double cell_gradient(const float* elevation,
                                    const LayerGrid& grid,
                                    int i,
                                    int j,
                                    int axis) {
      if (axis == 0) {
        const int low = max(i - 1, 0);
        const int high = min(i + 1, grid.nx - 1);
        if (high == low) return 0.0;
        return (static_cast<double>(elevation[cell_index(grid, high, j)]) -
                static_cast<double>(elevation[cell_index(grid, low, j)])) /
               (static_cast<double>(high - low) * grid.spacing_m);
      }
      const int low = max(j - 1, 0);
      const int high = min(j + 1, grid.ny - 1);
      if (high == low) return 0.0;
      return (static_cast<double>(elevation[cell_index(grid, i, high)]) -
              static_cast<double>(elevation[cell_index(grid, i, low)])) /
             (static_cast<double>(high - low) * grid.spacing_m);
    }

    // The slope: the bilinear interpolation of the cell-centered central differences.
    __device__ double slope(const LayerViews& layers, const Stencil& s, int axis) {
      const LayerGrid& grid = layers.grid;
      return lerp2(cell_gradient(layers.elevation, grid, s.i0, s.j0, axis),
                   cell_gradient(layers.elevation, grid, s.i1, s.j0, axis),
                   cell_gradient(layers.elevation, grid, s.i0, s.j1, axis),
                   cell_gradient(layers.elevation, grid, s.i1, s.j1, axis),
                   s.tx,
                   s.ty);
    }

    // Canopy top and base above ground: bilinear within one template, else the nearest cell.
    struct CanopyColumn {
      std::uint8_t template_id;
      double base_m;
      double top_m;
    };

    __device__ CanopyColumn canopy_at(const LayerViews& layers, const Stencil& s) {
      const LayerGrid& grid = layers.grid;
      const std::uint8_t* templates = layers.canopy_template;
      const std::uint8_t first = templates[cell_index(grid, s.i0, s.j0)];
      const bool one_template = templates[cell_index(grid, s.i1, s.j0)] == first &&
                                templates[cell_index(grid, s.i0, s.j1)] == first &&
                                templates[cell_index(grid, s.i1, s.j1)] == first;
      const std::size_t nearest = nearest_cell(grid, s);
      CanopyColumn column{};
      column.template_id = templates[nearest];
      column.top_m = one_template ? bilinear(layers.canopy_top, grid, s)
                                  : static_cast<double>(layers.canopy_top[nearest]);
      column.base_m = one_template ? bilinear(layers.canopy_base, grid, s)
                                   : static_cast<double>(layers.canopy_base[nearest]);
      return column;
    }

    // A patch center with canopy (template set, top above base, density > 0).
    __device__ bool canopy_patch(const LayerViews& layers, const Stencil& s) {
      const CanopyColumn column = canopy_at(layers, s);
      return column.template_id != kNoTemplate && column.top_m > column.base_m &&
             bilinear(layers.canopy_density, layers.grid, s) > 0.0;
    }

    // ---- Objects ----

    // The closed footprint test; (u, v) the body offsets of the point.
    __host__ __device__ bool covers(const TerrainObjectShape& shape,
                                    double x_m,
                                    double y_m,
                                    double& u_m,
                                    double& v_m) {
      const double dx_m = x_m - shape.center_m[0];
      const double dy_m = y_m - shape.center_m[1];
      u_m = dx_m * shape.along[0] + dy_m * shape.along[1];
      v_m = dx_m * shape.across[0] + dy_m * shape.across[1];
      return fabs(u_m) <= 0.5 * shape.length_m && fabs(v_m) <= 0.5 * shape.width_m;
    }

    // with_meshes false skips the mesh objects (their ground stays).
    __device__ bool masked(const ObjectView& objects, double x_m, double y_m, bool with_meshes) {
      for (std::int32_t k = 0; k < objects.count; ++k) {
        if (!with_meshes && objects.meshed != nullptr && objects.meshed[k]) continue;
        double u_m = 0.0;
        double v_m = 0.0;
        if (covers(objects.shapes[k], x_m, y_m, u_m, v_m)) return true;
      }
      return false;
    }

    __device__ void patch_center(const PatchLattice& lattice,
                                 std::int64_t patch,
                                 double& x_m,
                                 double& y_m) {
      const std::int64_t column = patch % lattice.nx;
      const std::int64_t row = patch / lattice.nx;
      x_m = lattice.origin_m[0] + (static_cast<double>(column) + 0.5) * lattice.spacing_m;
      y_m = lattice.origin_m[1] + (static_cast<double>(row) + 0.5) * lattice.spacing_m;
    }

    // ---- Draws ----

    // Four words of draw group `group` of (patch, layer) under a component's key.
    __device__ rng::Words patch_words(RngKey key,
                                      std::int64_t patch,
                                      std::uint32_t layer,
                                      std::uint64_t group) {
      rng::Words counter{};
      std::uint32_t lane = 0;
      rng::counter_for(key, {patch, layer, 4 * group}, counter, lane);
      return rng::philox4x32_10(counter, key.k0);
    }

    // ---- Prepare kernels ----

    // A mesh object's cells hold -FLT_MAX: never opaque, cleared for crowns, below
    // every box top that shares the cell.
    __global__ void object_raster_kernel(LayerGrid grid,
                                         const TerrainObjectShape* shapes,
                                         std::int32_t count,
                                         const std::uint8_t* meshed,
                                         float* top_m,
                                         unsigned long long* covered_cells) {
      const std::int64_t cells = static_cast<std::int64_t>(grid.nx) * grid.ny;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t cell = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           cell < cells;
           cell += stride) {
        const double x_m =
            grid.origin_m[0] + (static_cast<double>(cell % grid.nx) + 0.5) * grid.spacing_m;
        const double y_m =
            grid.origin_m[1] + (static_cast<double>(cell / grid.nx) + 0.5) * grid.spacing_m;
        double top = -INFINITY;
        for (std::int32_t k = 0; k < count; ++k) {
          const TerrainObjectShape& shape = shapes[k];
          double u_m = 0.0;
          double v_m = 0.0;
          if (covers(shape, x_m, y_m, u_m, v_m)) {
            if (meshed != nullptr && meshed[k])
              top = fmax(top, -static_cast<double>(FLT_MAX));
            else
              top = fmax(top,
                         shape.base_z_m + shape.slope_along * u_m + shape.slope_across * v_m +
                             shape.height_m);
            atomicAdd(&covered_cells[k], 1ULL);
          }
        }
        top_m[cell] = static_cast<float>(top);
      }
    }

    // Per block: max(e + c), max e, max c, max object top, min e, in that order.
    __global__ void extremes_kernel(LayerViews layers, const float* object_top_m, double* partial) {
      __shared__ double values[kExtremeCount][kThreads];
      double local[kExtremeCount] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, INFINITY};
      const std::int64_t cells = static_cast<std::int64_t>(layers.grid.nx) * layers.grid.ny;
      const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
      for (std::int64_t cell = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           cell < cells;
           cell += stride) {
        const double elevation = layers.elevation[cell];
        const double top = layers.canopy_top[cell];
        local[0] = fmax(local[0], elevation + top);
        local[1] = fmax(local[1], elevation);
        local[2] = fmax(local[2], top);
        if (object_top_m != nullptr)
          local[3] = fmax(local[3], static_cast<double>(object_top_m[cell]));
        local[4] = fmin(local[4], elevation);
      }
      for (int k = 0; k < kExtremeCount; ++k) values[k][threadIdx.x] = local[k];
      __syncthreads();
      for (unsigned half = blockDim.x / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
          for (int k = 0; k < kExtremeCount - 1; ++k)
            values[k][threadIdx.x] = fmax(values[k][threadIdx.x], values[k][threadIdx.x + half]);
          values[4][threadIdx.x] = fmin(values[4][threadIdx.x], values[4][threadIdx.x + half]);
        }
        __syncthreads();
      }
      if (threadIdx.x == 0)
        for (int k = 0; k < kExtremeCount; ++k)
          partial[blockIdx.x * kExtremeCount + k] = values[k][0];
    }

    struct GroundSelect {
      PatchLattice lattice;
      ObjectView objects;

      __device__ bool operator()(std::int32_t patch) const {
        double x_m = 0.0;
        double y_m = 0.0;
        patch_center(lattice, patch, x_m, y_m);
        return !masked(objects, x_m, y_m, false);
      }
    };

    struct CanopySelect {
      LayerViews layers;
      PatchLattice lattice;
      ObjectView objects;

      __device__ bool operator()(std::int32_t patch) const {
        double x_m = 0.0;
        double y_m = 0.0;
        patch_center(lattice, patch, x_m, y_m);
        return canopy_patch(layers, stencil_at(layers.grid, x_m, y_m)) &&
               !masked(objects, x_m, y_m, true);
      }
    };

    struct TrunkSelect {
      const VegetationInstance* instances;
      ObjectView objects;
      double region_origin_m[2];
      double region_end_m[2];

      __device__ bool operator()(std::int32_t row) const {
        const VegetationInstance& tree = instances[row];
        return vegetation::has_trunk(tree.template_id) && tree.trunk_diameter_m > 0.0f &&
               tree.x_m >= region_origin_m[0] && tree.x_m < region_end_m[0] &&
               tree.y_m >= region_origin_m[1] && tree.y_m < region_end_m[1] &&
               !masked(objects, tree.x_m, tree.y_m, true);
      }
    };

    // Trunk labels carry the instance id as an i64.
    constexpr std::uint64_t kLargestTrunkId = 0x7fffffffffffffffULL;

    __global__ void trunk_id_kernel(const VegetationInstance* instances,
                                    const std::int32_t* rows,
                                    std::int64_t count,
                                    int* overflow) {
      const std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (k < count && instances[rows[k]].instance_id > kLargestTrunkId) atomicOr(overflow, 1);
    }

    // Selects, in ascending order, the indices in [0, count) that `select` accepts into a new
    // exact-length list (null when none).
    template <class Select>
    Status compact(std::int32_t count,
                   const Select& select,
                   std::int32_t*& out,
                   std::int64_t& selected,
                   cudaStream_t stream) {
      out = nullptr;
      selected = 0;
      if (count <= 0) return success();
      const thrust::counting_iterator<std::int32_t> indices(0);
      const thrust::discard_iterator<> discard;
      int* device_selected = nullptr;
      void* temporary = nullptr;
      std::size_t count_bytes = 0;
      std::size_t select_bytes = 0;
      Status status = cuda_status(cub::DeviceSelect::If(nullptr,
                                                        count_bytes,
                                                        indices,
                                                        discard,
                                                        device_selected,
                                                        count,
                                                        select,
                                                        stream));
      if (is_ok(status))
        status = cuda_status(cub::DeviceSelect::If(nullptr,
                                                   select_bytes,
                                                   indices,
                                                   static_cast<std::int32_t*>(nullptr),
                                                   device_selected,
                                                   count,
                                                   select,
                                                   stream));
      const std::size_t temporary_bytes = std::max(count_bytes, select_bytes);
      if (is_ok(status)) status = cuda_status(cudaMalloc(&device_selected, sizeof(int)));
      if (is_ok(status)) status = cuda_status(cudaMalloc(&temporary, temporary_bytes));
      std::size_t bytes = temporary_bytes;
      if (is_ok(status))
        status = cuda_status(cub::DeviceSelect::If(temporary,
                                                   bytes,
                                                   indices,
                                                   discard,
                                                   device_selected,
                                                   count,
                                                   select,
                                                   stream));
      int host_selected = 0;
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(&host_selected,
                                             device_selected,
                                             sizeof(int),
                                             cudaMemcpyDeviceToHost,
                                             stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      if (is_ok(status) && host_selected > 0) {
        status = cuda_status(cudaMalloc(&out, sizeof(std::int32_t) * host_selected));
        bytes = temporary_bytes;
        if (is_ok(status))
          status = cuda_status(cub::DeviceSelect::If(temporary,
                                                     bytes,
                                                     indices,
                                                     out,
                                                     device_selected,
                                                     count,
                                                     select,
                                                     stream));
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      }
      if (temporary != nullptr) cudaFree(temporary);
      if (device_selected != nullptr) cudaFree(device_selected);
      if (!is_ok(status)) {
        if (out != nullptr) cudaFree(out);
        out = nullptr;
        return status;
      }
      selected = host_selected;
      return success();
    }

    // ---- Evaluate kernels ----

    // floor(value / divisor) for a positive divisor.
    __device__ std::int64_t floor_divide(std::int64_t value, std::int64_t divisor) {
      std::int64_t quotient = value / divisor;
      if (value % divisor != 0 && value < 0) --quotient;
      return quotient;
    }

    __global__ void row_state_kernel(RowInputs inputs, RowSettings settings, RowState* out) {
      const std::int32_t row = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
      if (row >= inputs.rows) return;
      double anchor_m[3];
      for (int k = 0; k < 3; ++k) anchor_m[k] = inputs.anchor[k];

      // The pulse's absolute GPS time in whole ns.
      const std::int64_t time_ns = inputs.epoch_ns + __double2ll_rn(inputs.tx_time[row] * 1e9);
      const double frequency_hz = inputs.carrier_hz[row];
      RowState state{};
      for (int k = 0; k < 3; ++k) state.tx_m[k] = anchor_m[k] + inputs.tx_pos[3 * row + k];
      state.wavenumber_rad_m = 2.0 * kPi * frequency_hz / kSpeedOfLight;
      state.doppler_per_velocity = 2.0 * frequency_hz / kSpeedOfLight;
      state.motion_time_s = static_cast<double>(time_ns - settings.motion_reference_ns) * 1e-9;

      // Billingsley r at the row's carrier; m = sqrt(r / (1 + r)) + sqrt(1 / (1 + r)) g.
      const double ratio =
          settings.ratio_reference *
          pow(frequency_hz / settings.reference_frequency_hz, kRatioCarrierExponent);
      state.motion_dc = static_cast<float>(sqrt(ratio / (1.0 + ratio)));
      state.motion_ac = static_cast<float>(sqrt(1.0 / (1.0 + ratio)));

      // Hold the nearest knot k = floor((t + tau / 2) / tau), ties to the later knot,
      // with the TX extrapolated from the row: R + V (k tau - t).
      if (settings.interval_ns > 0) {
        const std::int64_t knot =
            floor_divide(time_ns + settings.interval_ns / 2, settings.interval_ns);
        const double offset_s = static_cast<double>(knot * settings.interval_ns - time_ns) * 1e-9;
        for (int k = 0; k < 3; ++k)
          state.visibility_m[k] =
              rint((state.tx_m[k] + static_cast<double>(inputs.tx_vel[3 * row + k]) * offset_s) *
                   kKnotGrid_per_m) /
              kKnotGrid_per_m;
      } else {
        for (int k = 0; k < 3; ++k) state.visibility_m[k] = state.tx_m[k];
      }
      state.srp_window = kNoWindow;
      out[row] = state;
    }

    // Each window's scene reference point on its nominal TX row.
    // Several windows may share a nominal row: the lowest window index claims it, then only
    // that window writes the row's SRP (no race, independent of thread order).
    __global__ void row_srp_claim_kernel(RowInputs inputs, RowState* out) {
      const std::int32_t window = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
      if (window >= inputs.windows) return;
      const std::int32_t row = inputs.nominal_tx[window];
      if (row < 0 || row >= inputs.rows) return;
      atomicMin(&out[row].srp_window, window);
    }

    __global__ void row_srp_kernel(RowInputs inputs, RowState* out) {
      const std::int32_t window = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
      if (window >= inputs.windows) return;
      const std::int32_t row = inputs.nominal_tx[window];
      if (row < 0 || row >= inputs.rows || out[row].srp_window != window) return;
      for (int k = 0; k < 2; ++k) {
        const double relative_m =
            inputs.srp_is_f64
                ? static_cast<const double*>(inputs.srp)[3 * window + k]
                : static_cast<double>(static_cast<const float*>(inputs.srp)[3 * window + k]);
        out[row].srp_m[k] = inputs.anchor[k] + relative_m;
      }
      out[row].has_srp = 1;
    }

    // Per-polarization two-way transmissivity [HH, VV].
    struct Transmissivity {
      float hh;
      float vv;
    };

    __device__ void add_crown(const CarrierConstants& constants,
                              std::uint8_t template_id,
                              double& depth_hh,
                              double& depth_vv) {
      const auto crown = static_cast<VegetationTemplate>(template_id);
      const auto band = static_cast<Band>(constants.band);
      depth_hh += canopy_terms(constants.tables, crown, band, Pol::hh).kappa_np_per_m;
      depth_vv += canopy_terms(constants.tables, crown, band, Pol::vv).kappa_np_per_m;
    }

    /**
     * The horizon march from `origin` toward `tx`: samples s_i = i delta_s (i >= 1) along the
     * horizontal ray, stopping at the radar, above stop_height_m or outside the layers. Opaque
     * (Tr = 0) when the ray is below the elevation by more than epsilon or below an object top;
     * inside a crown (strictly between e + base and e + top, outside footprints) each sample
     * adds kappa delta_s sqrt(1 + m^2) to the optical depth; Tr = exp(-2 depth).
     */
    __device__ Transmissivity march(const CarrierConstants& constants,
                                    const double (&origin)[3],
                                    const double (&tx)[3]) {
      const LayerViews& layers = constants.layers;
      const LayerGrid& grid = layers.grid;
      const double dx_m = tx[0] - origin[0];
      const double dy_m = tx[1] - origin[1];
      const double range_m = hypot(dx_m, dy_m);
      double depth_hh = 0.0;
      double depth_vv = 0.0;
      double path_m = constants.march_step_m;

      if (!(range_m > kVerticalRange_m)) {
        // A vertical ray: the object and crown above the origin's own column.
        if (!inside(grid, origin[0], origin[1])) return {1.0f, 1.0f};
        const Stencil s = stencil_at(grid, origin[0], origin[1]);
        if (constants.objects.top_m != nullptr) {
          const float top_m = constants.objects.top_m[nearest_cell(grid, s)];
          if (origin[2] < top_m) return {0.0f, 0.0f};
          if (top_m > -INFINITY) return {1.0f, 1.0f};
        }
        const double elevation_m = bilinear(layers.elevation, grid, s);
        const CanopyColumn column = canopy_at(layers, s);
        const double crown_top_m = elevation_m + column.top_m;
        if (column.template_id == kNoTemplate || !(origin[2] < crown_top_m)) return {1.0f, 1.0f};
        add_crown(constants, column.template_id, depth_hh, depth_vv);
        path_m = crown_top_m - fmax(origin[2], elevation_m + column.base_m);
      } else {
        const double ux = dx_m / range_m;
        const double uy = dy_m / range_m;
        const double rise = (tx[2] - origin[2]) / range_m;
        const double step_m = constants.march_step_m;
        for (std::int64_t i = 1;; ++i) {
          const double s_m = static_cast<double>(i) * step_m;
          if (s_m >= range_m) break;
          const double z_m = origin[2] + rise * s_m;
          if (z_m > constants.stop_height_m) break;
          const double x_m = origin[0] + ux * s_m;
          const double y_m = origin[1] + uy * s_m;
          if (!inside(grid, x_m, y_m)) break;
          const Stencil s = stencil_at(grid, x_m, y_m);
          const double elevation_m = bilinear(layers.elevation, grid, s);
          if (z_m < elevation_m - constants.self_shadow_m) return {0.0f, 0.0f};
          if (constants.objects.top_m != nullptr) {
            const float top_m = constants.objects.top_m[nearest_cell(grid, s)];
            if (z_m < top_m) return {0.0f, 0.0f};
            if (top_m > -INFINITY) continue;  // cleared under a footprint: kappa 0
          }
          const CanopyColumn column = canopy_at(layers, s);
          if (column.template_id != kNoTemplate && z_m > elevation_m + column.base_m &&
              z_m < elevation_m + column.top_m)
            add_crown(constants, column.template_id, depth_hh, depth_vv);
        }
        path_m = step_m * sqrt(1.0 + rise * rise);
      }
      return {static_cast<float>(exp(-2.0 * depth_hh * path_m)),
              static_cast<float>(exp(-2.0 * depth_vv * path_m))};
    }

    // Inside the receive window (with its slack) and, with footprint culling, near the SRP.
    __device__ bool kept(const CarrierConstants& constants,
                         const RowState& row,
                         const double (&position_m)[3]) {
      if (constants.span.enabled) {
        const double range_m = norm3d(position_m[0] - row.tx_m[0],
                                      position_m[1] - row.tx_m[1],
                                      position_m[2] - row.tx_m[2]);
        const double delay_s = 2.0 * range_m / kSpeedOfLight;
        if (delay_s < constants.span.lower_s - constants.span.slack_s ||
            delay_s > constants.span.upper_s + constants.span.slack_s)
          return false;
      }
      if (constants.footprint_radius_m > 0.0 && row.has_srp &&
          hypot(position_m[0] - row.srp_m[0], position_m[1] - row.srp_m[1]) >
              constants.footprint_radius_m)
        return false;
      return true;
    }

    __device__ float amplitude_of(float power) {
      return power > 0.0f && isfinite(power) ? sqrtf(power) : 0.0f;
    }

    // One carrier and what does not change over the rows.
    struct Site {
      int component;
      std::int64_t patch;
      std::uint32_t layer;
      std::int64_t instance_id;
      std::uint16_t class_id;
      std::uint8_t bounce_order;
      double position_m[3];
      double visibility_m[3];  // the origin of the horizon test
      // Ground.
      std::uint8_t land_class;
      double slope[2];
      float area_m2;
      float moisture;
      float rms_height_m;
      // Canopy: sigma_v V g per polarization.
      float volume_power[2];
      // Trunk; its ground slope is `slope`, the slope at the stem.
      float radius_m;
      float crown_base_m;
      double stem_axis[3];  // unit, from the instance lean
      // Ground and canopy.
      bool moving;
      float speckle[2];  // CN(0, 1), shared by HH and VV
    };

    __device__ Site describe(const CarrierConstants& constants, std::int64_t index) {
      const LayerViews& layers = constants.layers;
      const LayerGrid& grid = layers.grid;
      const CarrierLists& lists = constants.lists;
      const double spacing_m = constants.lattice.spacing_m;
      Site site{};
      const std::int64_t canopy_count = lists.canopy_patch_count * lists.canopy_layers;

      if (index < lists.ground_count) {
        site.component = kGroundComponent;
        site.patch = lists.ground_patches != nullptr ? lists.ground_patches[index] : index;
        double x_m = 0.0;
        double y_m = 0.0;
        patch_center(constants.lattice, site.patch, x_m, y_m);
        const Stencil s = stencil_at(grid, x_m, y_m);
        site.position_m[0] = x_m;
        site.position_m[1] = y_m;
        site.position_m[2] = bilinear(layers.elevation, grid, s);
        site.land_class = layers.land_cover[nearest_cell(grid, s)];
        site.slope[0] = slope(layers, s, 0);
        site.slope[1] = slope(layers, s, 1);
        // The patch area on the slope.
        site.area_m2 = static_cast<float>(
            spacing_m * spacing_m *
            sqrt(1.0 + site.slope[0] * site.slope[0] + site.slope[1] * site.slope[1]));
        site.moisture = static_cast<float>(bilinear(layers.soil_moisture, grid, s));
        site.rms_height_m = static_cast<float>(bilinear(layers.soil_rms_height, grid, s));
        site.class_id = site.land_class;
        site.instance_id = site.patch;
        site.bounce_order = 1;
        site.moving = constants.motion && (site.land_class == id_of(LandClass::crop) ||
                                           site.land_class == id_of(LandClass::shrub));
      } else if (index < lists.ground_count + canopy_count) {
        const std::int64_t local = index - lists.ground_count;
        site.component = kCanopyComponent;
        site.patch = lists.canopy_patches[local / lists.canopy_layers];
        site.layer = static_cast<std::uint32_t>(local % lists.canopy_layers);
        double x_m = 0.0;
        double y_m = 0.0;
        patch_center(constants.lattice, site.patch, x_m, y_m);
        const Stencil center = stencil_at(grid, x_m, y_m);
        const CanopyColumn column = canopy_at(layers, center);
        const double density = bilinear(layers.canopy_density, grid, center);
        const double layer_depth_m = (column.top_m - column.base_m) / lists.canopy_layers;

        // Uniform in the patch cell and in the layer's height slab, above the bilinear
        // elevation at the dithered point.
        const rng::Words dither = patch_words(constants.dither_key, site.patch, site.layer, 0);
        const double dithered_x_m =
            x_m + spacing_m * (static_cast<double>(rng::uniform_from_word(dither.v[0])) - 0.5);
        const double dithered_y_m =
            y_m + spacing_m * (static_cast<double>(rng::uniform_from_word(dither.v[1])) - 0.5);
        const double height_m =
            column.base_m +
            layer_depth_m * (site.layer + static_cast<double>(rng::uniform_from_word(dither.v[2])));
        site.position_m[0] = dithered_x_m;
        site.position_m[1] = dithered_y_m;
        site.position_m[2] =
            bilinear(layers.elevation, grid, stencil_at(grid, dithered_x_m, dithered_y_m)) +
            height_m;

        // The canopy power: sigma_v V g with V = spacing^2 density t / n and g the
        // canopy_gain of the patch center's nearest cell.
        const double volume_m3 = spacing_m * spacing_m * density * layer_depth_m;
        const double gain = static_cast<double>(layers.canopy_gain[nearest_cell(grid, center)]);
        const auto crown = static_cast<VegetationTemplate>(column.template_id);
        const auto band = static_cast<Band>(constants.band);
        site.volume_power[0] = static_cast<float>(
            canopy_terms(constants.tables, crown, band, Pol::hh).sigma_v_m2_per_m3 * volume_m3 *
            gain);
        site.volume_power[1] = static_cast<float>(
            canopy_terms(constants.tables, crown, band, Pol::vv).sigma_v_m2_per_m3 * volume_m3 *
            gain);
        site.class_id = static_cast<std::uint16_t>((kCanopyComponent << 8) | (site.layer << 4) |
                                                   column.template_id);
        site.instance_id = site.patch;
        site.bounce_order = 1;
        site.moving = constants.motion;
      } else {
        const VegetationInstance& tree =
            layers.instances[lists.trunk_instances[index - lists.ground_count - canopy_count]];
        site.component = kTrunkComponent;
        site.position_m[0] = tree.x_m;
        site.position_m[1] = tree.y_m;
        site.position_m[2] = tree.ground_elevation_m;
        const Stencil s = stencil_at(grid, tree.x_m, tree.y_m);
        site.moisture = static_cast<float>(bilinear(layers.soil_moisture, grid, s));
        site.rms_height_m = static_cast<float>(bilinear(layers.soil_rms_height, grid, s));
        site.radius_m = 0.5f * tree.trunk_diameter_m;
        site.crown_base_m = tree.crown_base_m;
        site.slope[0] = slope(layers, s, 0);
        site.slope[1] = slope(layers, s, 1);
        // u = (tan(lean) cos(azimuth), tan(lean) sin(azimuth), 1) / sqrt(1 + tan^2(lean)).
        const double lean = tan(static_cast<double>(tree.lean_angle_rad));
        const double scale = 1.0 / sqrt(1.0 + lean * lean);
        site.stem_axis[0] = lean * cos(static_cast<double>(tree.lean_azimuth_rad)) * scale;
        site.stem_axis[1] = lean * sin(static_cast<double>(tree.lean_azimuth_rad)) * scale;
        site.stem_axis[2] = scale;
        site.class_id = static_cast<std::uint16_t>((kTrunkComponent << 8) | tree.template_id);
        site.instance_id = static_cast<std::int64_t>(tree.instance_id);
        site.bounce_order = 2;
      }

      for (int k = 0; k < 3; ++k) site.visibility_m[k] = site.position_m[k];
      // Trunks are tested from mid-trunk.
      if (site.component == kTrunkComponent) site.visibility_m[2] += 0.5 * site.crown_base_m;

      if (site.component != kTrunkComponent) {
        const rng::Words words =
            patch_words(constants.speckle_key[site.component], site.patch, site.layer, 0);
        const float magnitude = sqrtf(-logf(rng::open_uniform_from_word(words.v[0])));
        float sine = 0.0f;
        float cosine = 0.0f;
        sincospif(2.0f * rng::uniform_from_word(words.v[1]), &sine, &cosine);
        site.speckle[0] = magnitude * cosine;
        site.speckle[1] = magnitude * sine;
      }
      return site;
    }

    // Local incidence: the angle between the upward normal of the slope and the direction to
    // the TX.
    __device__ float local_incidence(const Site& site, const double (&tx)[3]) {
      const double normal[3] = {-site.slope[0], -site.slope[1], 1.0};
      const double direction[3] = {tx[0] - site.position_m[0],
                                   tx[1] - site.position_m[1],
                                   tx[2] - site.position_m[2]};
      const double cosine =
          (normal[0] * direction[0] + normal[1] * direction[1] + normal[2] * direction[2]) /
          (norm3d(normal[0], normal[1], normal[2]) *
           norm3d(direction[0], direction[1], direction[2]));
      return static_cast<float>(acos(fmin(fmax(cosine, -1.0), 1.0)));
    }

    // |S_pp|^2 before speckle and motion for the row.
    __device__ void powers(const CarrierConstants& constants,
                           const Site& site,
                           const RowState& row,
                           const Transmissivity& transmissivity,
                           float (&power)[2]) {
      const auto band = static_cast<Band>(constants.band);
      const float through[2] = {transmissivity.hh, transmissivity.vv};
      const Pol pols[2] = {Pol::hh, Pol::vv};
      if (site.component == kGroundComponent) {
        const float incidence_rad = local_incidence(site, row.tx_m);
        const auto land_class = static_cast<LandClass>(site.land_class);
        for (int pol = 0; pol < 2; ++pol) {
          const float class_sigma0 = sigma0(constants.tables,
                                            land_class,
                                            band,
                                            pols[pol],
                                            incidence_rad,
                                            site.moisture,
                                            site.rms_height_m);
          power[pol] = class_sigma0 * site.area_m2 * through[pol];
        }
      } else if (site.component == kCanopyComponent) {
        for (int pol = 0; pol < 2; ++pol) power[pol] = site.volume_power[pol] * through[pol];
      } else {
        // Trunk: 4 k a h_b^2 sqrt(|w|^2 - (u.w)^2) sinc^2(k h_b u.w) Gamma_p(theta_l), with
        // r the unit direction from the junction to the TX, n the ground normal at the stem,
        // cos(theta_l) = r.n and w = r - (r.n) n; 0 for a back-facing junction.
        const double direction[3] = {row.tx_m[0] - site.position_m[0],
                                     row.tx_m[1] - site.position_m[1],
                                     row.tx_m[2] - site.position_m[2]};
        const double range_m = norm3d(direction[0], direction[1], direction[2]);
        const double normal_scale = 1.0 / norm3d(site.slope[0], site.slope[1], 1.0);
        const double normal[3] = {-site.slope[0] * normal_scale,
                                  -site.slope[1] * normal_scale,
                                  normal_scale};
        double ray[3];
        for (int k = 0; k < 3; ++k) ray[k] = direction[k] / range_m;
        const double cosine = ray[0] * normal[0] + ray[1] * normal[1] + ray[2] * normal[2];
        if (!(cosine > 0.0)) {
          power[0] = power[1] = 0.0f;
          return;
        }
        double in_plane[3];
        for (int k = 0; k < 3; ++k) in_plane[k] = ray[k] - cosine * normal[k];
        const double along = site.stem_axis[0] * in_plane[0] + site.stem_axis[1] * in_plane[1] +
                             site.stem_axis[2] * in_plane[2];
        const double across = sqrt(fmax(in_plane[0] * in_plane[0] + in_plane[1] * in_plane[1] +
                                            in_plane[2] * in_plane[2] - along * along,
                                        0.0));
        const double length_m = site.crown_base_m;
        const double argument = row.wavenumber_rad_m * length_m * along;
        const double length_factor =
            fabs(argument) < 1e-6 ? 1.0 - argument * argument / 6.0 : sin(argument) / argument;
        const double dihedral_m2 = 4.0 * row.wavenumber_rad_m * site.radius_m * length_m *
                                   length_m * across * length_factor * length_factor;
        const float incidence_rad = static_cast<float>(acos(fmin(cosine, 1.0)));
        for (int pol = 0; pol < 2; ++pol) {
          const float reflectivity = coherent_reflectivity(constants.tables,
                                                           band,
                                                           pols[pol],
                                                           incidence_rad,
                                                           site.moisture,
                                                           site.rms_height_m);
          power[pol] = static_cast<float>(dihedral_m2) * reflectivity * through[pol];
        }
      }
    }

    // The carrier's index among the tile's mesh-shadow candidates, or -1 (binary search).
    __device__ std::int32_t candidate_of(const MeshTile& mesh, std::int64_t carrier) {
      const std::int32_t* begin = mesh.candidates + mesh.first;
      std::int32_t low = 0;
      std::int32_t high = mesh.count;
      while (low < high) {
        const std::int32_t middle = low + (high - low) / 2;
        if (begin[middle] < carrier)
          low = middle + 1;
        else
          high = middle;
      }
      return low < mesh.count && begin[low] == carrier ? low : -1;
    }

    // The march through the knot cache; bitwise the march itself.
    __device__ Transmissivity knot_transmissivity(const CarrierConstants& constants,
                                                  const KnotCacheView& cache,
                                                  std::int32_t row,
                                                  std::int64_t carrier,
                                                  const double (&origin)[3],
                                                  const double (&tx)[3]) {
      if (cache.rows == nullptr) return march(constants, origin, tx);
      const RowKnot knot = cache.rows[row];
      if (knot.slot < 0) return march(constants, origin, tx);
      KnotEntry& entry =
          cache.entries[static_cast<std::int64_t>(knot.slot) * cache.stride + carrier];
      if (entry.generation == knot.generation) return {entry.hh, entry.vv};
      const Transmissivity through = march(constants, origin, tx);
      entry = KnotEntry{through.hh, through.vv, knot.generation, 0u};
      return through;
    }

    __global__ void knot_slots_kernel(const RowState* rows,
                                      std::int32_t count,
                                      KnotSlotState* state,
                                      RowKnot* out) {
      if (blockIdx.x != 0 || threadIdx.x != 0) return;
      KnotSlotState slots = *state;
      if (slots.next_generation == 0) slots.next_generation = 1;
      bool held[kKnotSlots] = {};
      for (std::int32_t r = 0; r < count; ++r) {
        const double* knot = rows[r].visibility_m;
        std::int32_t slot = -1;
        for (int k = 0; k < kKnotSlots; ++k)
          if (slots.generation[k] != 0 && slots.key[k][0] == knot[0] &&
              slots.key[k][1] == knot[1] && slots.key[k][2] == knot[2])
            slot = k;
        if (slot < 0) {
          for (int k = 0; k < kKnotSlots; ++k) {
            if (held[k]) continue;
            const bool empty = slots.generation[k] == 0;
            if (slot < 0 || (empty && slots.generation[slot] != 0) ||
                (empty == (slots.generation[slot] == 0) &&
                 slots.last_used[k] < slots.last_used[slot]))
              slot = k;
          }
          if (slot >= 0) {
            for (int a = 0; a < 3; ++a) slots.key[slot][a] = knot[a];
            slots.generation[slot] = slots.next_generation++;
          }
        }
        if (slot >= 0) {
          held[slot] = true;
          slots.last_used[slot] = slots.blocks;
          out[r] = RowKnot{slot, slots.generation[slot]};
        } else {
          out[r] = RowKnot{-1, 0u};
        }
      }
      ++slots.blocks;
      *state = slots;
    }

    __global__ void carriers_kernel(CarrierConstants constants, CarrierTile tile) {
      const std::int64_t local = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (local == 0)
        for (int k = 0; k < 3; ++k) tile.anchor[k] = tile.block_anchor[k];
      if (local >= tile.count) return;

      const Site site = describe(constants, tile.first + local);
      // A mesh-shadow candidate reads its segment's occlusion at the row of each march evaluation.
      const std::int32_t candidate =
          tile.mesh.blocked != nullptr ? candidate_of(tile.mesh, tile.first + local) : -1;
      bool mesh_dark = false;
      tile.instance_id[local] = site.instance_id;
      tile.class_id[local] = site.class_id;
      tile.bounce_order[local] = site.bounce_order;

      double relative[3];
      for (int k = 0; k < 3; ++k) relative[k] = site.position_m[k] - tile.block_anchor[k];

      // The motion phasors' Doppler velocities and phases, keyed by the carrier only.
      double velocity_mps[kMotionPhasors];
      double phase[kMotionPhasors];
      if (site.moving) {
        for (int group = 0; 2 * group < kMotionPhasors; ++group) {
          const rng::Words words =
              patch_words(constants.motion_key[site.component], site.patch, site.layer, group);
          for (int half = 0; half < 2; ++half) {
            velocity_mps[2 * group + half] = land_clutter::billingsley_ac_velocity(
                constants.beta_s_per_m,
                rng::open_uniform_from_word(words.v[2 * half]));
            phase[2 * group + half] = rng::open_uniform_from_word(words.v[2 * half + 1]);
          }
        }
      }

      Transmissivity transmissivity{1.0f, 1.0f};
      double tested_tx[3] = {NAN, NAN, NAN};
      for (std::int32_t r = 0; r < tile.rows; ++r) {
        const RowState& row = tile.row_states[r];
        float power[2] = {0.0f, 0.0f};
        if (kept(constants, row, site.position_m)) {
          // The test is a pure function of its two points, so equal TX rows share it.
          if (constants.shadow &&
              !(row.visibility_m[0] == tested_tx[0] && row.visibility_m[1] == tested_tx[1] &&
                row.visibility_m[2] == tested_tx[2])) {
            transmissivity = knot_transmissivity(constants,
                                                 tile.knots,
                                                 r,
                                                 tile.first + local,
                                                 site.visibility_m,
                                                 row.visibility_m);
            for (int k = 0; k < 3; ++k) tested_tx[k] = row.visibility_m[k];
            if (candidate >= 0)
              mesh_dark =
                  tile.mesh.blocked[static_cast<std::int64_t>(r) * tile.mesh.count + candidate] !=
                  0;
          }
          if (!mesh_dark) powers(constants, site, row, transmissivity, power);
        }

        float factor[2] = {1.0f, 0.0f};
        if (site.component != kTrunkComponent) {
          factor[0] = site.speckle[0];
          factor[1] = site.speckle[1];
          if (site.moving) {
            double sum[2] = {0.0, 0.0};
            for (int k = 0; k < kMotionPhasors; ++k) {
              double cycles =
                  velocity_mps[k] * row.doppler_per_velocity * row.motion_time_s + phase[k];
              cycles -= floor(cycles);
              double sine = 0.0;
              double cosine = 0.0;
              sincospi(2.0 * cycles, &sine, &cosine);
              sum[0] += cosine;
              sum[1] += sine;
            }
            const double scale = row.motion_ac * rsqrt(static_cast<double>(kMotionPhasors));
            const float motion[2] = {static_cast<float>(row.motion_dc + scale * sum[0]),
                                     static_cast<float>(scale * sum[1])};
            const float speckle[2] = {factor[0], factor[1]};
            factor[0] = speckle[0] * motion[0] - speckle[1] * motion[1];
            factor[1] = speckle[0] * motion[1] + speckle[1] * motion[0];
          }
        }

        const float hh = amplitude_of(power[0]);
        float vv = amplitude_of(power[1]);
        if (site.component == kTrunkComponent) vv = -vv;  // the dihedral's co-pol phase pi
        const std::size_t cell = static_cast<std::size_t>(r) * tile.count + local;
        tile.amplitude[2 * cell] = c64(hh * factor[0], hh * factor[1]);
        tile.amplitude[2 * cell + 1] = c64(vv * factor[0], vv * factor[1]);
        for (int k = 0; k < 3; ++k) {
          tile.position[3 * cell + k] = relative[k];
          tile.velocity[3 * cell + k] = 0.0f;
        }
      }
    }

    // ---- Mesh shadows ----

    // Whether the segment from p to t passes within the sphere (closed).
    __device__ bool segment_meets_sphere(const double (&p)[3],
                                         const double* t,
                                         const MeshSphere& sphere) {
      double span[3];
      double offset[3];
      for (int k = 0; k < 3; ++k) {
        span[k] = t[k] - p[k];
        offset[k] = sphere.center_m[k] - p[k];
      }
      const double length2 = span[0] * span[0] + span[1] * span[1] + span[2] * span[2];
      const double along = offset[0] * span[0] + offset[1] * span[1] + offset[2] * span[2];
      const double fraction = length2 > 0.0 ? fmin(fmax(along / length2, 0.0), 1.0) : 0.0;
      double distance2 = 0.0;
      for (int k = 0; k < 3; ++k) {
        const double gap = offset[k] - fraction * span[k];
        distance2 += gap * gap;
      }
      return distance2 <= sphere.radius_m * sphere.radius_m;
    }

    // A carrier whose segment to some planned visibility TX can meet a mesh's bounding sphere.
    struct CandidateSelect {
      CarrierConstants constants;
      const MeshSphere* spheres;
      std::int32_t sphere_count;
      const double* visibility_tx;
      std::int32_t tx_count;

      __device__ bool operator()(std::int32_t index) const {
        if (visibility_tx == nullptr) return true;  // the TX are unknown: every carrier
        const Site site = describe(constants, index);
        for (std::int32_t m = 0; m < sphere_count; ++m) {
          const MeshSphere& sphere = spheres[m];
          if (!(hypot(site.visibility_m[0] - sphere.center_m[0],
                      site.visibility_m[1] - sphere.center_m[1]) <= sphere.disk_m))
            continue;
          for (std::int32_t t = 0; t < tx_count; ++t)
            if (segment_meets_sphere(site.visibility_m, visibility_tx + 3 * t, sphere)) return true;
        }
        return false;
      }
    };

    // Doubles as signed 64-bit integers in the same order (finite values), for atomic min/max.
    __device__ long long ordered_key(double value) {
      const long long bits = __double_as_longlong(value);
      return bits >= 0 ? bits : bits ^ 0x7fffffffffffffffLL;
    }

    // keys[0] = min, keys[1] = max of the carriers' visibility-point z (ordered keys).
    __global__ void visibility_heights_kernel(CarrierConstants constants,
                                              std::int64_t count,
                                              long long* keys) {
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const long long key = ordered_key(describe(constants, index).visibility_m[2]);
      atomicMin(&keys[0], key);
      atomicMax(&keys[1], key);
    }

    struct VertexPose {
      double rotation[3][3];
      double origin_m[3];
    };

    __device__ void posed_vertex(const VertexPose& pose,
                                 const double* vertices,
                                 std::int64_t v,
                                 double (&x)[3]) {
      for (int i = 0; i < 3; ++i) {
        x[i] = pose.origin_m[i];
        for (int j = 0; j < 3; ++j) x[i] += pose.rotation[i][j] * vertices[3 * v + j];
      }
    }

    // keys[0..2] = min, keys[3..5] = max of the posed vertices' x, y, z (ordered keys).
    __global__ void vertex_box_kernel(VertexPose pose,
                                      const double* vertices,
                                      std::int64_t count,
                                      long long* keys) {
      const std::int64_t v = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (v >= count) return;
      double x[3];
      posed_vertex(pose, vertices, v, x);
      for (int i = 0; i < 3; ++i) {
        atomicMin(&keys[i], ordered_key(x[i]));
        atomicMax(&keys[3 + i], ordered_key(x[i]));
      }
    }

    // keys[6] = max over the posed vertices of the squared distance to center (ordered key).
    __global__ void vertex_reach_kernel(VertexPose pose,
                                        const double* vertices,
                                        std::int64_t count,
                                        double center_x,
                                        double center_y,
                                        double center_z,
                                        long long* keys) {
      const std::int64_t v = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (v >= count) return;
      double x[3];
      posed_vertex(pose, vertices, v, x);
      const double d[3] = {x[0] - center_x, x[1] - center_y, x[2] - center_z};
      atomicMax(&keys[6], ordered_key(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
    }

    double key_value(long long key) {
      const long long bits = key >= 0 ? key : key ^ 0x7fffffffffffffffLL;
      double out = 0.0;
      std::memcpy(&out, &bits, sizeof(out));
      return out;
    }

    // offsets[t] = the first candidate at or after carrier t tile, t in [0, tiles].
    __global__ void tile_offsets_kernel(const std::int32_t* candidates,
                                        std::int64_t count,
                                        std::int64_t tile,
                                        std::int64_t tiles,
                                        std::int64_t* offsets) {
      const std::int64_t t = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (t > tiles) return;
      const std::int64_t boundary = t * tile;
      std::int64_t low = 0;
      std::int64_t high = count;
      while (low < high) {
        const std::int64_t middle = low + (high - low) / 2;
        if (candidates[middle] < boundary)
          low = middle + 1;
        else
          high = middle;
      }
      offsets[t] = low;
    }

    /**
     * Segment (r, j) of the tile's candidate j: traced at the rows where the carrier kernel
     * evaluates the candidate's march (kept, and a visibility TX other than the last one
     * tested), from its visibility point to the row's visibility TX; otherwise empty.
     */
    __global__ void mesh_segments_kernel(CarrierConstants constants,
                                         MeshSegments segments,
                                         std::int64_t first,
                                         std::int64_t count,
                                         complex_scene::SegmentRay* rays,
                                         std::uint32_t* frames) {
      const std::int64_t local = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (local >= count) return;
      const std::int64_t index = first + local;
      const auto row = static_cast<std::int32_t>(index / segments.count);
      const std::int64_t candidate = index % segments.count;
      const Site site = describe(constants, segments.candidates[segments.first + candidate]);

      double tested_tx[3] = {NAN, NAN, NAN};
      std::int32_t evaluated = -1;
      for (std::int32_t r = 0; r <= row; ++r) {
        const RowState& state = segments.row_states[r];
        if (kept(constants, state, site.position_m) &&
            !(state.visibility_m[0] == tested_tx[0] && state.visibility_m[1] == tested_tx[1] &&
              state.visibility_m[2] == tested_tx[2])) {
          for (int k = 0; k < 3; ++k) tested_tx[k] = state.visibility_m[k];
          evaluated = r;
        }
      }

      complex_scene::SegmentRay& ray = rays[local];
      double span[3];
      for (int k = 0; k < 3; ++k) {
        ray.origin_m[k] = site.visibility_m[k] - segments.anchor_m[k];
        span[k] = segments.row_states[row].visibility_m[k] - site.visibility_m[k];
      }
      const double length = norm3d(span[0], span[1], span[2]);
      const bool traced = evaluated == row && length > 0.0;
      for (int k = 0; k < 3; ++k)
        ray.direction[k] = traced ? span[k] / length : (k == 2 ? 1.0 : 0.0);
      ray.max_distance_m = traced ? length : complex_scene::kEmptySegment_m;
      frames[local] = 0;
    }
  }  // namespace

  Status launch_object_raster(const LayerGrid& grid,
                              const TerrainObjectShape* shapes,
                              std::int32_t count,
                              const std::uint8_t* meshed,
                              float* top_m,
                              unsigned long long* covered_cells,
                              cudaStream_t stream) noexcept {
    Status status =
        cuda_status(cudaMemsetAsync(covered_cells, 0, sizeof(unsigned long long) * count, stream));
    if (!is_ok(status)) return status;
    object_raster_kernel<<<block_count(static_cast<std::int64_t>(grid.nx) * grid.ny),
                           kThreads,
                           0,
                           stream>>>(grid, shapes, count, meshed, top_m, covered_cells);
    return cuda_status(cudaGetLastError());
  }

  Status scene_extremes(const LayerViews& layers,
                        const float* object_top_m,
                        SceneExtremes& out,
                        cudaStream_t stream) noexcept {
    const int blocks = static_cast<int>(std::clamp<std::int64_t>(
        (static_cast<std::int64_t>(layers.grid.nx) * layers.grid.ny + kThreads - 1) / kThreads,
        1,
        kExtremeBlocks));
    double* partial = nullptr;
    Status status = cuda_status(cudaMalloc(&partial, sizeof(double) * kExtremeCount * blocks));
    if (!is_ok(status)) return status;
    std::vector<double> host;
    try {
      host.resize(static_cast<std::size_t>(kExtremeCount) * blocks);
    } catch (...) {
      cudaFree(partial);
      return failure(StatusCode::out_of_memory, "terrain clutter extremes allocation failed");
    }
    extremes_kernel<<<blocks, kThreads, 0, stream>>>(layers, object_top_m, partial);
    status = cuda_status(cudaGetLastError());
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(host.data(),
                                           partial,
                                           sizeof(double) * host.size(),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    cudaFree(partial);
    if (!is_ok(status)) return status;
    SceneExtremes extremes{-INFINITY, -INFINITY, -INFINITY, -INFINITY, INFINITY};
    for (int block = 0; block < blocks; ++block) {
      const double* values = host.data() + static_cast<std::size_t>(block) * kExtremeCount;
      extremes.surface_max_m = std::max(extremes.surface_max_m, values[0]);
      extremes.elevation_max_m = std::max(extremes.elevation_max_m, values[1]);
      extremes.canopy_top_max_m = std::max(extremes.canopy_top_max_m, values[2]);
      extremes.object_top_max_m = std::max(extremes.object_top_max_m, values[3]);
      extremes.elevation_min_m = std::min(extremes.elevation_min_m, values[4]);
    }
    out = extremes;
    return success();
  }

  Status build_lists(const ListRequest& request, ListResult& out, cudaStream_t stream) noexcept {
    ListResult result{};
    const std::int64_t patches = static_cast<std::int64_t>(request.lattice.nx) * request.lattice.ny;
    if (patches > std::numeric_limits<std::int32_t>::max() ||
        request.layers.instance_count > std::numeric_limits<std::int32_t>::max())
      return failure(StatusCode::invalid_argument,
                     "terrain clutter region or instance table exceeds 2^31 entries");
    const auto patch_count = static_cast<std::int32_t>(patches);
    const auto release = [&result] {
      if (result.ground_patches != nullptr) cudaFree(result.ground_patches);
      if (result.canopy_patches != nullptr) cudaFree(result.canopy_patches);
      if (result.trunk_instances != nullptr) cudaFree(result.trunk_instances);
    };

    Status status = success();
    if (request.ground && request.objects.count > 0)
      status = compact(patch_count,
                       GroundSelect{request.lattice, request.objects},
                       result.ground_patches,
                       result.ground_count,
                       stream);
    else if (request.ground)
      result.ground_count = patches;
    if (is_ok(status) && request.canopy)
      status = compact(patch_count,
                       CanopySelect{request.layers, request.lattice, request.objects},
                       result.canopy_patches,
                       result.canopy_patch_count,
                       stream);
    if (is_ok(status) && request.trunk && request.layers.instance_count > 0) {
      TrunkSelect select{request.layers.instances,
                         request.objects,
                         {request.region_origin_m[0], request.region_origin_m[1]},
                         {request.region_origin_m[0] + request.region_extent_m[0],
                          request.region_origin_m[1] + request.region_extent_m[1]}};
      status = compact(static_cast<std::int32_t>(request.layers.instance_count),
                       select,
                       result.trunk_instances,
                       result.trunk_count,
                       stream);
    }
    if (is_ok(status) && result.trunk_count > 0) {
      int* overflow = nullptr;
      int host_overflow = 0;
      status = cuda_status(cudaMalloc(&overflow, sizeof(int)));
      if (is_ok(status)) status = cuda_status(cudaMemsetAsync(overflow, 0, sizeof(int), stream));
      if (is_ok(status)) {
        trunk_id_kernel<<<block_count(result.trunk_count), kThreads, 0, stream>>>(
            request.layers.instances,
            result.trunk_instances,
            result.trunk_count,
            overflow);
        status = cuda_status(cudaGetLastError());
      }
      if (is_ok(status))
        status = cuda_status(
            cudaMemcpyAsync(&host_overflow, overflow, sizeof(int), cudaMemcpyDeviceToHost, stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      if (overflow != nullptr) cudaFree(overflow);
      result.trunk_id_overflow = host_overflow != 0;
    }
    if (!is_ok(status)) {
      release();
      return status;
    }
    out = result;
    return success();
  }

  Status launch_row_states(const RowInputs& inputs,
                           const RowSettings& settings,
                           RowState* out,
                           cudaStream_t stream) noexcept {
    if (inputs.rows <= 0) return success();
    row_state_kernel<<<(inputs.rows + kThreads - 1) / kThreads, kThreads, 0, stream>>>(inputs,
                                                                                       settings,
                                                                                       out);
    Status status = cuda_status(cudaGetLastError());
    if (is_ok(status) && inputs.srp != nullptr && inputs.windows > 0) {
      const int blocks = (inputs.windows + kThreads - 1) / kThreads;
      row_srp_claim_kernel<<<blocks, kThreads, 0, stream>>>(inputs, out);
      status = cuda_status(cudaGetLastError());
      if (is_ok(status)) {
        row_srp_kernel<<<blocks, kThreads, 0, stream>>>(inputs, out);
        status = cuda_status(cudaGetLastError());
      }
    }
    return status;
  }

  Status launch_knot_slots(const RowState* rows,
                           std::int32_t count,
                           KnotSlotState* state,
                           RowKnot* out,
                           cudaStream_t stream) noexcept {
    if (count <= 0) return success();
    knot_slots_kernel<<<1, 1, 0, stream>>>(rows, count, state, out);
    return cuda_status(cudaGetLastError());
  }

  Status launch_carriers(const CarrierConstants& constants,
                         const CarrierTile& tile,
                         cudaStream_t stream) noexcept {
    const int blocks =
        static_cast<int>(std::max<std::int64_t>(1, (tile.count + kThreads - 1) / kThreads));
    carriers_kernel<<<blocks, kThreads, 0, stream>>>(constants, tile);
    return cuda_status(cudaGetLastError());
  }

  Status build_mesh_candidates(const CarrierConstants& constants,
                               std::int64_t carrier_count,
                               const MeshSphere* spheres,
                               std::int32_t sphere_count,
                               const double* visibility_tx,
                               std::int32_t tx_count,
                               std::int32_t*& candidates,
                               std::int64_t& candidate_count,
                               cudaStream_t stream) noexcept {
    candidates = nullptr;
    candidate_count = 0;
    if (carrier_count > std::numeric_limits<std::int32_t>::max())
      return failure(StatusCode::invalid_argument,
                     "terrain clutter mesh candidates exceed 2^31 carriers");
    if (carrier_count <= 0 || sphere_count <= 0 || (visibility_tx != nullptr && tx_count <= 0))
      return success();
    return compact(static_cast<std::int32_t>(carrier_count),
                   CandidateSelect{constants, spheres, sphere_count, visibility_tx, tx_count},
                   candidates,
                   candidate_count,
                   stream);
  }

  Status visibility_heights(const CarrierConstants& constants,
                            std::int64_t carrier_count,
                            double& low_m,
                            double& high_m,
                            cudaStream_t stream) noexcept {
    low_m = INFINITY;
    high_m = -INFINITY;
    if (carrier_count <= 0) return success();
    long long* keys = nullptr;
    Status status = cuda_status(cudaMalloc(&keys, 2 * sizeof(long long)));
    if (!is_ok(status)) return status;
    long long host[2] = {std::numeric_limits<long long>::max(),
                         std::numeric_limits<long long>::min()};
    status = cuda_status(cudaMemcpyAsync(keys, host, sizeof(host), cudaMemcpyHostToDevice, stream));
    if (is_ok(status)) {
      visibility_heights_kernel<<<block_count(carrier_count), kThreads, 0, stream>>>(constants,
                                                                                     carrier_count,
                                                                                     keys);
      status = cuda_status(cudaGetLastError());
    }
    if (is_ok(status))
      status =
          cuda_status(cudaMemcpyAsync(host, keys, sizeof(host), cudaMemcpyDeviceToHost, stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    cudaFree(keys);
    if (!is_ok(status)) return status;
    low_m = key_value(host[0]);
    high_m = key_value(host[1]);
    return success();
  }

  Status mesh_sphere(const double* vertices,
                     std::int64_t count,
                     const double (&rotation)[3][3],
                     const double (&origin_m)[3],
                     double margin_m,
                     MeshSphere& out,
                     cudaStream_t stream) noexcept {
    out = {};
    if (count <= 0)
      return failure(StatusCode::invalid_argument, "terrain clutter mesh has no vertices");
    VertexPose pose{};
    for (int i = 0; i < 3; ++i) {
      pose.origin_m[i] = origin_m[i];
      for (int j = 0; j < 3; ++j) pose.rotation[i][j] = rotation[i][j];
    }
    long long* keys = nullptr;
    Status status = cuda_status(cudaMalloc(&keys, 7 * sizeof(long long)));
    if (!is_ok(status)) return status;
    constexpr long long kLow = std::numeric_limits<long long>::min();
    constexpr long long kHigh = std::numeric_limits<long long>::max();
    long long host[7] = {kHigh, kHigh, kHigh, kLow, kLow, kLow, kLow};
    status = cuda_status(cudaMemcpyAsync(keys, host, sizeof(host), cudaMemcpyHostToDevice, stream));
    if (is_ok(status)) {
      vertex_box_kernel<<<block_count(count), kThreads, 0, stream>>>(pose, vertices, count, keys);
      status = cuda_status(cudaGetLastError());
    }
    if (is_ok(status))
      status =
          cuda_status(cudaMemcpyAsync(host, keys, sizeof(host), cudaMemcpyDeviceToHost, stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    double center[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < 3 && is_ok(status); ++i)
      center[i] = 0.5 * (key_value(host[i]) + key_value(host[3 + i]));
    if (is_ok(status)) {
      vertex_reach_kernel<<<block_count(count), kThreads, 0, stream>>>(pose,
                                                                       vertices,
                                                                       count,
                                                                       center[0],
                                                                       center[1],
                                                                       center[2],
                                                                       keys);
      status = cuda_status(cudaGetLastError());
    }
    if (is_ok(status))
      status = cuda_status(
          cudaMemcpyAsync(&host[6], keys + 6, sizeof(long long), cudaMemcpyDeviceToHost, stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    cudaFree(keys);
    if (!is_ok(status)) return status;
    for (int i = 0; i < 3; ++i) out.center_m[i] = center[i];
    out.radius_m = std::sqrt(key_value(host[6])) + margin_m;
    out.disk_m = INFINITY;
    return success();
  }

  Status tile_candidate_offsets(const std::int32_t* candidates,
                                std::int64_t candidate_count,
                                std::int64_t tile,
                                std::int64_t tiles,
                                std::vector<std::int64_t>& offsets,
                                cudaStream_t stream) noexcept {
    try {
      offsets.assign(static_cast<std::size_t>(tiles + 1), 0);
    } catch (...) {
      return failure(StatusCode::out_of_memory, "terrain clutter tile offsets allocation failed");
    }
    if (candidate_count <= 0) return success();
    std::int64_t* device_offsets = nullptr;
    Status status = cuda_status(cudaMalloc(&device_offsets, sizeof(std::int64_t) * offsets.size()));
    if (!is_ok(status)) return status;
    tile_offsets_kernel<<<block_count(tiles + 1), kThreads, 0, stream>>>(candidates,
                                                                         candidate_count,
                                                                         tile,
                                                                         tiles,
                                                                         device_offsets);
    status = cuda_status(cudaGetLastError());
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(offsets.data(),
                                           device_offsets,
                                           sizeof(std::int64_t) * offsets.size(),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    cudaFree(device_offsets);
    return status;
  }

  Status launch_mesh_segments(const CarrierConstants& constants,
                              const MeshSegments& segments,
                              std::int64_t first_segment,
                              std::int64_t segment_count,
                              complex_scene::SegmentRay* rays,
                              std::uint32_t* frames,
                              cudaStream_t stream) noexcept {
    if (segment_count <= 0) return success();
    const auto blocks = static_cast<unsigned>((segment_count + kThreads - 1) / kThreads);
    mesh_segments_kernel<<<blocks, kThreads, 0, stream>>>(constants,
                                                          segments,
                                                          first_segment,
                                                          segment_count,
                                                          rays,
                                                          frames);
    return cuda_status(cudaGetLastError());
  }
}  // namespace curf::terrain::clutter
