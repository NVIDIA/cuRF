// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Stamping of the instance table into the canopy layers. Each cell is sampled
 * at 4 x 4 sub-points, with every crown's extent converted to heights above the cell's own
 * ground: the union of the crowns over the sub-points gives canopy_density (atomic OR of a
 * coverage mask), the highest crown top gives canopy_top (atomic maximum of the non-negative
 * float bits), the lowest crown base gives canopy_base (atomic minimum, so an understory crown
 * keeps its base under a taller one), and the instance whose top wins (the lowest table row on
 * ties) gives canopy_template and canopy_gain. Every step is order-independent, so the
 * layers are deterministic.
 */
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/constants.hpp>

#include "generator/raster_ops.cuh"
#include "generator/vegetation_crowns.hpp"
#include "generator/vegetation_internal.hpp"
#include "generator/vegetation_random.hpp"

namespace curf::terrain::vegetation {
  namespace {
    constexpr int kSupersampling = 4;  // sub-point (si, sj) is mask bit sj * 4 + si
    constexpr float kSubPointShare = 1.0f / (kSupersampling * kSupersampling);
    constexpr std::uint32_t kNoWinner = 0xffffffffu;
    constexpr std::uint32_t kNoBase = 0xffffffffu;  // above the bits of every finite float
    constexpr int kWarpSize = 32;

    struct StampSetup {
      LayerGrid grid;
      const float* elevation;  // the final elevation layer, [ny, nx]
      std::uint64_t edge_key;
      bool variations;
    };

    /**
     * canopy_gain: g = exp(a_t z_t - a_t^2 / 2) exp(a_c z_c - a_c^2 / 2), a = spread_dB
     * ln(10) / 10, both factors unit-mean lognormals. z_t is a standard normal keyed by the
     * winning instance's id; z_c is that instance's value noise on a lattice of clump_scale_m in
     * the scene frame: standard normals at the nodes (floor(x / L), floor(y / L)) keyed by the
     * id and the node, bilinear at the cell center and divided by the root sum of the squared
     * weights, so z_c ~ N(0, 1) exactly. Like the crown edge, the keys use seed 0, so the layer
     * is a function of the instance table alone.
     */
    struct GainSetup {
      bool enabled;            // false: g = 1 everywhere
      double tree_spread_np;   // a_t
      double clump_spread_np;  // a_c
      double clump_scale_m;
      std::uint64_t tree_key;
      std::uint64_t clump_key;
    };

    // The generated canopy layers; null where imported.
    struct CanopyOutputs {
      float* top_m;
      float* base_m;
      float* density;
      std::uint8_t* template_id;
      float* gain;
    };

    // The work buffers, one word per cell: the non-negative float bits of the highest top and
    // of the lowest base, the coverage mask and the winning table row.
    struct StampWork {
      std::uint32_t* top_bits;
      std::uint32_t* base_bits;
      std::uint32_t* masks;
      std::uint32_t* winners;
    };

    // One crown over one cell, heights above the cell's ground.
    struct CellCover {
      std::uint32_t mask;
      float top_m;   // the highest top over the covered sub-points
      float base_m;  // the lowest base over the covered sub-points
    };

    struct CellRange {
      int i_first;
      int j_first;
      int width;
      int height;
    };

    __device__ bool stampable(const VegetationInstance& instance) {
      return instance.template_id < kTemplateCount && isfinite(instance.x_m) &&
             isfinite(instance.y_m) && isfinite(instance.ground_elevation_m) &&
             instance.height_m > 0.0f && instance.crown_semi_minor_m > 0.0f &&
             instance.crown_semi_major_m >= instance.crown_semi_minor_m &&
             isfinite(instance.crown_semi_major_m) && instance.crown_base_m >= 0.0f &&
             instance.crown_base_m < instance.height_m && isfinite(instance.lean_angle_rad) &&
             fabsf(instance.lean_angle_rad) < 0.25f * static_cast<float>(kPi);
    }

    // The crown edge is a function of the instance id (and the variations switch), so the
    // stamped canopy is a function of the instance table alone.
    __device__ CrownEdge crown_edge_of(const VegetationInstance& instance,
                                       const StampSetup& setup) {
      CrownEdge edge;
      if (!setup.variations || instance.template_id == id_of(VegetationTemplate::hedgerow))
        return edge;
      const std::uint32_t id_low = static_cast<std::uint32_t>(instance.instance_id);
      const std::uint32_t id_high = static_cast<std::uint32_t>(instance.instance_id >> 32);
      const rng::Words first = draw_block(setup.edge_key, id_low, id_high, 0, 0);
      const rng::Words second = draw_block(setup.edge_key, id_low, id_high, 1, 0);
      edge.irregularity = kEdgeIrregularityMax * uniform(first.v[0]);
      const std::uint32_t phase_words[kEdgeModeCount] = {first.v[1],
                                                         first.v[2],
                                                         first.v[3],
                                                         second.v[0],
                                                         second.v[1]};
      for (int mode = 0; mode < kEdgeModeCount; ++mode) {
        const double phase_rad = 2.0 * kPi * uniform(phase_words[mode]);
        edge.phase_cos[mode] = ::cos(phase_rad);
        edge.phase_sin[mode] = ::sin(phase_rad);
      }
      return edge;
    }

    __device__ int clamped_cell(double position_cells, int count) {
      const double clamped = fmin(fmax(::floor(position_cells), -1.0), static_cast<double>(count));
      return static_cast<int>(clamped);
    }

    __device__ CellRange cells_in_reach(const PreparedCrown& crown, const LayerGrid& grid) {
      const double spacing_m = grid.spacing_m;
      int i_first =
          clamped_cell((crown.stem_x_m - crown.reach_m - grid.origin_m[0]) / spacing_m, grid.nx);
      int i_last =
          clamped_cell((crown.stem_x_m + crown.reach_m - grid.origin_m[0]) / spacing_m, grid.nx);
      int j_first =
          clamped_cell((crown.stem_y_m - crown.reach_m - grid.origin_m[1]) / spacing_m, grid.ny);
      int j_last =
          clamped_cell((crown.stem_y_m + crown.reach_m - grid.origin_m[1]) / spacing_m, grid.ny);
      i_first = i_first < 0 ? 0 : i_first;
      j_first = j_first < 0 ? 0 : j_first;
      i_last = i_last > grid.nx - 1 ? grid.nx - 1 : i_last;
      j_last = j_last > grid.ny - 1 ? grid.ny - 1 : j_last;
      if (i_last < i_first || j_last < j_first) return {0, 0, 0, 0};
      return {i_first, j_first, i_last - i_first + 1, j_last - j_first + 1};
    }

    // ground_offset_m: the stem's ground elevation minus the cell's.
    __device__ CellCover cover_cell(const PreparedCrown& crown,
                                    const LayerGrid& grid,
                                    int i,
                                    int j,
                                    double ground_offset_m) {
      const double step_m = grid.spacing_m / kSupersampling;
      const double cell_dx_m = grid.origin_m[0] + i * grid.spacing_m - crown.stem_x_m;
      const double cell_dy_m = grid.origin_m[1] + j * grid.spacing_m - crown.stem_y_m;
      CellCover cover{0u, 0.0f, 0.0f};
      for (int sub_j = 0; sub_j < kSupersampling; ++sub_j) {
        for (int sub_i = 0; sub_i < kSupersampling; ++sub_i) {
          const CrownColumn column = crown_column(crown,
                                                  cell_dx_m + (sub_i + 0.5) * step_m,
                                                  cell_dy_m + (sub_j + 0.5) * step_m,
                                                  ground_offset_m);
          if (!column.covered) continue;
          if (cover.mask == 0u || column.top_m > cover.top_m) cover.top_m = column.top_m;
          if (cover.mask == 0u || column.base_m < cover.base_m) cover.base_m = column.base_m;
          cover.mask |= 1u << (sub_j * kSupersampling + sub_i);
        }
      }
      return cover;
    }

    // One warp per instance; its lanes share the cells in reach. `winners_pass` false: the
    // first pass (mask, top and base); true: the second (the rows whose top equals the cell's
    // maximum, the lowest row kept).
    __global__ void stamp_crowns_kernel(const VegetationInstance* rows,
                                        std::int64_t row_count,
                                        StampSetup setup,
                                        StampWork work,
                                        bool winners_pass) {
      const std::int64_t row =
          (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarpSize;
      const int lane = static_cast<int>(threadIdx.x % kWarpSize);
      if (row >= row_count) return;
      const VegetationInstance instance = rows[row];
      if (!stampable(instance)) return;
      const PreparedCrown crown = prepare_crown(instance, crown_edge_of(instance, setup));
      const CellRange range = cells_in_reach(crown, setup.grid);
      const std::int64_t cell_count = static_cast<std::int64_t>(range.width) * range.height;
      for (std::int64_t k = lane; k < cell_count; k += kWarpSize) {
        const int i = range.i_first + static_cast<int>(k % range.width);
        const int j = range.j_first + static_cast<int>(k / range.width);
        const std::size_t cell = static_cast<std::size_t>(j) * setup.grid.nx + i;
        const double ground_offset_m = static_cast<double>(instance.ground_elevation_m) -
                                       static_cast<double>(setup.elevation[cell]);
        const CellCover cover = cover_cell(crown, setup.grid, i, j, ground_offset_m);
        if (cover.mask == 0u) continue;
        const std::uint32_t top_bits = __float_as_uint(cover.top_m);
        if (!winners_pass) {
          atomicOr(&work.masks[cell], cover.mask);
          atomicMax(&work.top_bits[cell], top_bits);
          atomicMin(&work.base_bits[cell], __float_as_uint(cover.base_m));
        } else if (top_bits == work.top_bits[cell]) {
          atomicMin(&work.winners[cell], static_cast<std::uint32_t>(row));
        }
      }
    }

    __device__ double standard_normal(std::uint64_t key,
                                      std::uint32_t c0,
                                      std::uint32_t c1,
                                      std::uint32_t c2,
                                      std::uint32_t c3) {
      const rng::Words words = draw_block(key, c0, c1, c2, c3);
      double normal = 0.0;
      double unused = 0.0;
      normal_pair(words.v[0], words.v[1], normal, unused);
      return normal;
    }

    // g of a cell whose winning crown is `instance_id`, at the cell center (x_m, y_m).
    __device__ float canopy_gain_at(const GainSetup& gain,
                                    std::uint64_t instance_id,
                                    double x_m,
                                    double y_m) {
      if (!gain.enabled) return 1.0f;
      const std::uint32_t id_low = static_cast<std::uint32_t>(instance_id);
      const std::uint32_t id_high = static_cast<std::uint32_t>(instance_id >> 32);
      const double tree_normal = standard_normal(gain.tree_key, id_low, id_high, 0, 0);

      const double u = x_m / gain.clump_scale_m;
      const double v = y_m / gain.clump_scale_m;
      const double node_x = ::floor(u);
      const double node_y = ::floor(v);
      const double tx = u - node_x;
      const double ty = v - node_y;
      const double weights[4] = {(1.0 - tx) * (1.0 - ty),
                                 tx * (1.0 - ty),
                                 (1.0 - tx) * ty,
                                 tx * ty};
      const auto ix = static_cast<std::int32_t>(node_x);
      const auto iy = static_cast<std::int32_t>(node_y);
      double sum = 0.0;
      double squares = 0.0;
      for (int corner = 0; corner < 4; ++corner) {
        const std::int32_t node_i = ix + (corner & 1);
        const std::int32_t node_j = iy + (corner >> 1);
        sum += weights[corner] * standard_normal(gain.clump_key,
                                                 id_low,
                                                 id_high,
                                                 static_cast<std::uint32_t>(node_i),
                                                 static_cast<std::uint32_t>(node_j));
        squares += weights[corner] * weights[corner];
      }
      const double clump_normal = sum / ::sqrt(squares);
      const double a_t = gain.tree_spread_np;
      const double a_c = gain.clump_spread_np;
      return static_cast<float>(
          ::exp(a_t * tree_normal - 0.5 * a_t * a_t + a_c * clump_normal - 0.5 * a_c * a_c));
    }

    // Converts the work buffers into the canopy layers. A work buffer may alias the output
    // layer of the same cell (top bits in canopy_top, base bits in canopy_base, masks in
    // canopy_density): each cell reads its work values before writing.
    __global__ void finalize_canopy_kernel(const VegetationInstance* rows,
                                           LayerGrid grid,
                                           GainSetup gain_setup,
                                           StampWork work,
                                           CanopyOutputs outputs) {
      const std::size_t cell_count =
          static_cast<std::size_t>(grid.nx) * static_cast<std::size_t>(grid.ny);
      for (std::size_t cell = raster::first_index(); cell < cell_count;
           cell += raster::index_stride()) {
        const std::uint32_t winner = work.winners[cell];
        const std::uint32_t top_bits = work.top_bits[cell];
        const std::uint32_t base_bits = work.base_bits[cell];
        const std::uint32_t mask = work.masks[cell];
        float top_m = 0.0f;
        float base_m = 0.0f;
        float density = 0.0f;
        std::uint8_t template_id = kNoTemplate;
        float gain = 1.0f;
        if (winner != kNoWinner) {
          top_m = __uint_as_float(top_bits);
          base_m = __uint_as_float(base_bits);
          density = static_cast<float>(__popc(mask)) * kSubPointShare;
          template_id = rows[winner].template_id;
          if (outputs.gain != nullptr) {
            const std::size_t i = cell % static_cast<std::size_t>(grid.nx);
            const std::size_t j = cell / static_cast<std::size_t>(grid.nx);
            gain =
                canopy_gain_at(gain_setup,
                               rows[winner].instance_id,
                               grid.origin_m[0] + (static_cast<double>(i) + 0.5) * grid.spacing_m,
                               grid.origin_m[1] + (static_cast<double>(j) + 0.5) * grid.spacing_m);
          }
        }
        if (outputs.top_m != nullptr) outputs.top_m[cell] = top_m;
        if (outputs.base_m != nullptr) outputs.base_m[cell] = base_m;
        if (outputs.density != nullptr) outputs.density[cell] = density;
        if (outputs.template_id != nullptr) outputs.template_id[cell] = template_id;
        if (outputs.gain != nullptr) outputs.gain[cell] = gain;
      }
    }

    // The generated f32 layer as a work buffer, or scratch when the layer is imported.
    Status work_buffer(LayerSet& layers,
                       LayerId id,
                       raster::DeviceBuffer& scratch,
                       std::uint32_t*& buffer) noexcept {
      if (!layers.layer_imported(id)) {
        buffer = reinterpret_cast<std::uint32_t*>(layers.f32(id));
        return success();
      }
      const Status status = scratch.allocate(layers.grid().cell_count() * sizeof(std::uint32_t));
      buffer = scratch.as<std::uint32_t>();
      return status;
    }
  }  // namespace

  Status stamp_canopy(const SurfaceParams& params,
                      LayerSet& layers,
                      const GenerationContext& context) noexcept {
    const std::int64_t row_count = layers.instance_count();
    if (row_count >= static_cast<std::int64_t>(kNoWinner))
      return failure(StatusCode::work_limit,
                     "terrain canopy stamping supports fewer than 2^32 - 1 instances");
    const std::size_t cell_count = layers.grid().cell_count();
    const StampSetup setup{layers.grid(),
                           layers.f32(LayerId::elevation),
                           stream_key(0, RandomStream::crown_edge),
                           params.templates.variations};

    raster::DeviceBuffer top_scratch(context);
    raster::DeviceBuffer base_scratch(context);
    raster::DeviceBuffer mask_scratch(context);
    raster::DeviceBuffer winner_scratch(context);
    StampWork work{};
    Status status = work_buffer(layers, LayerId::canopy_top, top_scratch, work.top_bits);
    if (is_ok(status))
      status = work_buffer(layers, LayerId::canopy_base, base_scratch, work.base_bits);
    if (is_ok(status))
      status = work_buffer(layers, LayerId::canopy_density, mask_scratch, work.masks);
    if (is_ok(status)) status = winner_scratch.allocate(cell_count * sizeof(std::uint32_t));
    if (!is_ok(status)) return status;
    work.winners = winner_scratch.as<std::uint32_t>();

    const std::size_t bytes = cell_count * sizeof(std::uint32_t);
    status = cuda_status(cudaMemsetAsync(work.top_bits, 0, bytes, context.stream));
    if (is_ok(status))
      status = cuda_status(cudaMemsetAsync(work.base_bits, 0xff, bytes, context.stream));
    if (is_ok(status)) status = cuda_status(cudaMemsetAsync(work.masks, 0, bytes, context.stream));
    if (is_ok(status))
      status = cuda_status(cudaMemsetAsync(work.winners, 0xff, bytes, context.stream));
    if (!is_ok(status)) return status;
    static_assert(kNoBase == 0xffffffffu && kNoWinner == 0xffffffffu, "the 0xff fills above");

    const VegetationInstance* rows = layers.instances();
    if (row_count > 0) {
      const unsigned int blocks = raster::blocks_for_each(row_count * kWarpSize);
      stamp_crowns_kernel<<<blocks, raster::kThreads, 0, context.stream>>>(rows,
                                                                           row_count,
                                                                           setup,
                                                                           work,
                                                                           false);
      status = cuda_status(cudaGetLastError());
      if (!is_ok(status)) return status;
      stamp_crowns_kernel<<<blocks, raster::kThreads, 0, context.stream>>>(rows,
                                                                           row_count,
                                                                           setup,
                                                                           work,
                                                                           true);
      status = cuda_status(cudaGetLastError());
      if (!is_ok(status)) return status;
    }

    const CanopyOutputs outputs{
        layers.layer_imported(LayerId::canopy_top) ? nullptr : layers.f32(LayerId::canopy_top),
        layers.layer_imported(LayerId::canopy_base) ? nullptr : layers.f32(LayerId::canopy_base),
        layers.layer_imported(LayerId::canopy_density) ? nullptr
                                                       : layers.f32(LayerId::canopy_density),
        layers.layer_imported(LayerId::canopy_template) ? nullptr
                                                        : layers.u8(LayerId::canopy_template),
        layers.layer_imported(LayerId::canopy_gain) ? nullptr : layers.f32(LayerId::canopy_gain)};
    const FoliageVariation& foliage = params.templates.foliage_variation;
    constexpr double kNepersPerDb = 0.23025850929940458;  // ln(10) / 10
    const GainSetup gain_setup{
        params.templates.variations && (foliage.tree_db > 0.0 || foliage.clump_db > 0.0),
        foliage.tree_db * kNepersPerDb,
        foliage.clump_db * kNepersPerDb,
        foliage.clump_scale_m,
        stream_key(0, RandomStream::canopy_gain_tree),
        stream_key(0, RandomStream::canopy_gain_clump)};
    if (gain_setup.enabled && !(foliage.clump_scale_m > 0.0))
      return failure(StatusCode::invalid_argument,
                     "terrain canopy_gain needs templates.foliage_variation.clump_scale_m > 0 m");
    finalize_canopy_kernel<<<raster::blocks_for(cell_count), raster::kThreads, 0, context.stream>>>(
        rows,
        setup.grid,
        gain_setup,
        work,
        outputs);
    return cuda_status(cudaGetLastError());
  }
}  // namespace curf::terrain::vegetation
