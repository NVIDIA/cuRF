// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The field-parcel layout, the roads along its boundaries, the parcel classes and the
 * crop row directions.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <curf/core/constants.hpp>
#include <curf/core/diagnostics.hpp>

#include "generator/parcels.hpp"
#include "generator/raster_ops.cuh"

namespace curf::terrain {
  namespace {
    constexpr std::uint64_t kSeedStage = 0x81237b468d7dfe07ULL;
    constexpr std::uint64_t kLineStage = 0xca926c112c662a41ULL;
    constexpr std::uint64_t kEdgeStage = 0xff563750834a8a10ULL;
    constexpr std::uint64_t kOrderStage = 0xc09332de0bcf8645ULL;
    constexpr std::uint64_t kRowStage = 0x579fd8bea9a3830fULL;

    constexpr int kMargin = 2;  // lattice cells around the rectangle
    // Parcel jitter (design value): seeds uniform in [0.1, 0.9] of their lattice cell, so
    // neighboring seeds stay at least 0.2 lattice cells apart.
    constexpr float kJitterLow = 0.1f;
    constexpr float kJitterSpan = 0.8f;
    constexpr double kMinimumSpacingCells = 4.0;

    // Road key, 64 bits, lexicographic: the lattice line's priority, then the
    // boundary edge's, then the cell's coordinates along and across the line. Every cell of a
    // line ranks before any cell of a lower-priority line, so roads follow whole lines; only the
    // last line taken is partial (its edges in seeded order, the last edge cut along the line).
    // Bit 63 stays 0, so kNoRoad is unused.
    constexpr int kCoordinateBits = 13;  // a cell row or column < 8192
    constexpr int kEdgeBits = 13;
    constexpr int kLineBits = 24;
    constexpr std::uint64_t kCoordinateMask = (std::uint64_t{1} << kCoordinateBits) - 1;
    constexpr std::uint64_t kNoRoad = ~std::uint64_t{0};
    static_assert(kLineBits + kEdgeBits + 2 * kCoordinateBits == 63);
    // The largest grid (extent 2000 m at 0.25 m) fits the coordinate fields.
    static_assert(kMaximumCellsPerSide <= (std::int64_t{1} << kCoordinateBits));

    constexpr float kPiFloat = static_cast<float>(kPi);

    __global__ void seeds_kernel(RngKey key,
                                 std::int32_t columns,
                                 std::int32_t rows,
                                 float spacing,
                                 float2* seeds) {
      const std::size_t count = static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows);
      for (std::size_t parcel = raster::first_index(); parcel < count;
           parcel += raster::index_stride()) {
        const std::int64_t row =
            static_cast<std::int64_t>(parcel / static_cast<std::size_t>(columns));
        const std::int64_t column = static_cast<std::int64_t>(parcel) - row * columns;
        const float jitter_x = raster::uniform_draw(key, parcel, 0);
        const float jitter_y = raster::uniform_draw(key, parcel, 1);
        seeds[parcel] = make_float2(
            (static_cast<float>(column - kMargin) + kJitterLow + kJitterSpan * jitter_x) * spacing,
            (static_cast<float>(row - kMargin) + kJitterLow + kJitterSpan * jitter_y) * spacing);
      }
    }

    __device__ inline float2 cell_center(std::size_t cell, std::int32_t nx, double spacing) {
      const std::size_t j = cell / static_cast<std::size_t>(nx);
      const std::size_t i = cell - j * static_cast<std::size_t>(nx);
      return make_float2(static_cast<float>((static_cast<double>(i) + 0.5) * spacing),
                         static_cast<float>((static_cast<double>(j) + 0.5) * spacing));
    }

    // The nearest and second-nearest seeds of a point (relative to the origin) among the
    // 5 x 5 lattice cells around it, in a fixed scan order with strict comparisons.
    __device__ inline void nearest_two(const ParcelSeeds& layout,
                                       float2 point,
                                       std::int32_t& first,
                                       float& first_d2,
                                       std::int32_t& second,
                                       float& second_d2) {
      const std::int32_t home_column =
          static_cast<std::int32_t>(floorf(point.x / layout.spacing_m)) + kMargin;
      const std::int32_t home_row =
          static_cast<std::int32_t>(floorf(point.y / layout.spacing_m)) + kMargin;
      first = -1;
      second = -1;
      first_d2 = 3.0e38f;
      second_d2 = 3.0e38f;
      for (std::int32_t row = home_row - 2; row <= home_row + 2; ++row) {
        if (row < 0 || row >= layout.rows) continue;
        for (std::int32_t column = home_column - 2; column <= home_column + 2; ++column) {
          if (column < 0 || column >= layout.columns) continue;
          const std::int32_t id = row * layout.columns + column;
          const float2 seed = layout.seeds[id];
          const float dx = point.x - seed.x;
          const float dy = point.y - seed.y;
          const float distance_squared = dx * dx + dy * dy;
          if (distance_squared < first_d2) {
            second = first;
            second_d2 = first_d2;
            first = id;
            first_d2 = distance_squared;
          } else if (distance_squared < second_d2) {
            second = id;
            second_d2 = distance_squared;
          }
        }
      }
    }

    __global__ void parcels_kernel(ParcelSeeds layout,
                                   std::int32_t nx,
                                   std::size_t cells,
                                   double spacing,
                                   std::int32_t* parcel_id) {
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride()) {
        std::int32_t first = -1;
        std::int32_t second = -1;
        float first_d2 = 0.0f;
        float second_d2 = 0.0f;
        nearest_two(layout, cell_center(cell, nx, spacing), first, first_d2, second, second_d2);
        parcel_id[cell] = first;
      }
    }

    // A road priority: the leading `bits` bits of a raw draw (smaller ranks first).
    __device__ inline std::uint64_t priority(std::uint32_t word, int bits) {
      return static_cast<std::uint64_t>(word >> (32 - bits));
    }

    // The road key of an unassigned cell within half a road width of its parcel boundary,
    // kNoRoad otherwise. The boundary between seeds in lattice columns c and c + 1 of one row
    // lies on vertical line c (along y), between rows r and r + 1 of one column on horizontal
    // line r (along x); a diagonal pair lies on both and takes the higher-priority one. Any other
    // pair is a line of its own, ranked by its edge draw.
    __global__ void road_key_kernel(ParcelSeeds layout,
                                    const std::uint8_t* land_cover,
                                    std::int32_t nx,
                                    std::size_t cells,
                                    double spacing,
                                    float half_width_m,
                                    RngKey lines,
                                    RngKey edges,
                                    std::uint64_t* keys) {
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride()) {
        keys[cell] = kNoRoad;
        if (land_cover[cell] != raster::kUnassigned) continue;
        std::int32_t first = -1;
        std::int32_t second = -1;
        float first_d2 = 0.0f;
        float second_d2 = 0.0f;
        nearest_two(layout, cell_center(cell, nx, spacing), first, first_d2, second, second_d2);
        if (second < 0) continue;
        const float2 first_seed = layout.seeds[first];
        const float2 second_seed = layout.seeds[second];
        const float seed_distance =
            sqrtf((first_seed.x - second_seed.x) * (first_seed.x - second_seed.x) +
                  (first_seed.y - second_seed.y) * (first_seed.y - second_seed.y));
        // Distance to the bisector of the two seeds.
        if (seed_distance <= 0.0f || (second_d2 - first_d2) > 2.0f * seed_distance * half_width_m)
          continue;
        const std::int32_t low = first < second ? first : second;
        const std::int32_t high = first < second ? second : first;
        const std::int32_t first_column = first % layout.columns;
        const std::int32_t first_row = first / layout.columns;
        const std::int32_t second_column = second % layout.columns;
        const std::int32_t second_row = second / layout.columns;
        const std::int32_t columns_apart = abs(second_column - first_column);
        const std::int32_t rows_apart = abs(second_row - first_row);
        const std::uint64_t j = cell / static_cast<std::size_t>(nx);
        const std::uint64_t i = cell - j * static_cast<std::size_t>(nx);

        const std::uint32_t edge_word = raster::raw_draw(edges,
                                                         static_cast<std::uint64_t>(low),
                                                         static_cast<std::uint64_t>(high));
        const std::uint32_t vertical_word =
            raster::raw_draw(lines,
                             static_cast<std::uint64_t>(min(first_column, second_column)),
                             0);
        const std::uint32_t horizontal_word =
            raster::raw_draw(lines, static_cast<std::uint64_t>(min(first_row, second_row)), 1);
        std::uint32_t line_word = edge_word;
        bool along_x = false;  // the line runs along x (horizontal): along i, across j
        if (columns_apart == 1 && rows_apart == 0) {
          line_word = vertical_word;
        } else if (columns_apart == 0 && rows_apart == 1) {
          line_word = horizontal_word;
          along_x = true;
        } else if (columns_apart == 1 && rows_apart == 1) {
          along_x = horizontal_word < vertical_word;
          line_word = along_x ? horizontal_word : vertical_word;
        }
        const std::uint64_t along = along_x ? i : j;
        const std::uint64_t across = along_x ? j : i;
        keys[cell] = (priority(line_word, kLineBits) << (kEdgeBits + 2 * kCoordinateBits)) |
                     (priority(edge_word, kEdgeBits) << (2 * kCoordinateBits)) |
                     ((along & kCoordinateMask) << kCoordinateBits) | (across & kCoordinateMask);
      }
    }

    struct RoadKey {
      const std::uint64_t* keys;
      __device__ bool operator()(std::size_t cell, std::uint64_t& key) const {
        key = keys[cell];
        return key != kNoRoad;
      }
    };

    struct IsRoadCandidate {
      const std::uint64_t* keys;
      __device__ bool operator()(std::size_t cell) const { return keys[cell] != kNoRoad; }
    };

    // Unassigned cells per parcel (integer atomics: order-independent).
    __global__ void area_kernel(const std::uint8_t* land_cover,
                                const std::int32_t* parcel_id,
                                std::size_t cells,
                                std::uint32_t* areas) {
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride())
        if (land_cover[cell] == raster::kUnassigned) atomicAdd(&areas[parcel_id[cell]], 1u);
    }

    __global__ void order_kernel(RngKey key,
                                 std::size_t parcels,
                                 std::uint32_t* order,
                                 std::int32_t* ids) {
      for (std::size_t parcel = raster::first_index(); parcel < parcels;
           parcel += raster::index_stride()) {
        order[parcel] = raster::raw_draw(key, parcel, 0);
        ids[parcel] = static_cast<std::int32_t>(parcel);
      }
    }

    __global__ void gather_kernel(const std::uint32_t* areas,
                                  const std::int32_t* sorted_ids,
                                  std::size_t parcels,
                                  std::uint64_t* sorted_areas) {
      for (std::size_t rank = raster::first_index(); rank < parcels; rank += raster::index_stride())
        sorted_areas[rank] = areas[sorted_ids[rank]];
    }

    // The parcel classes, in LandClass order: bare soil, grass, crop, shrub.
    constexpr int kParcelClassCount = id_of(LandClass::shrub) + 1;

    // Cumulative class targets over the parcel classes; the last is the area.
    struct Targets {
      std::int64_t cumulative[kParcelClassCount];
    };

    __global__ void class_kernel(Targets targets,
                                 const std::int32_t* sorted_ids,
                                 const std::uint64_t* sorted_areas,
                                 const std::uint64_t* offsets,
                                 std::size_t parcels,
                                 std::uint8_t* parcel_class) {
      for (std::size_t rank = raster::first_index(); rank < parcels;
           rank += raster::index_stride()) {
        // Twice the area midpoint against twice the targets: integers only.
        const std::int64_t twice_midpoint = 2 * static_cast<std::int64_t>(offsets[rank]) +
                                            static_cast<std::int64_t>(sorted_areas[rank]);
        std::uint8_t value = id_of(LandClass::shrub);
        for (int land_class = 0; land_class < kParcelClassCount; ++land_class) {
          if (twice_midpoint < 2 * targets.cumulative[land_class]) {
            value = static_cast<std::uint8_t>(land_class);
            break;
          }
        }
        parcel_class[sorted_ids[rank]] = value;
      }
    }

    __global__ void paint_kernel(const std::int32_t* parcel_id,
                                 const std::uint8_t* parcel_class,
                                 std::size_t cells,
                                 std::uint8_t* land_cover) {
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride())
        if (land_cover[cell] == raster::kUnassigned)
          land_cover[cell] = parcel_class[parcel_id[cell]];
    }

    __global__ void rows_kernel(RngKey key,
                                const std::uint8_t* land_cover,
                                const std::int32_t* parcel_id,
                                std::size_t cells,
                                float* rows) {
      const float below_pi = nextafterf(kPiFloat, 0.0f);
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride()) {
        if (land_cover[cell] != id_of(LandClass::crop)) {
          rows[cell] = __int_as_float(0x7fc00000);  // quiet NaN
          continue;
        }
        const float angle =
            raster::uniform_draw(key, static_cast<std::uint64_t>(parcel_id[cell]), 0) * kPiFloat;
        rows[cell] = angle < kPiFloat ? angle : below_pi;
      }
    }

    __global__ void restrict_kernel(const std::uint8_t* land_cover,
                                    std::size_t cells,
                                    std::int32_t* parcel_id) {
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride())
        if (land_cover[cell] > id_of(LandClass::shrub)) parcel_id[cell] = -1;
    }
  }  // namespace

  Status ParcelLayout::create(const SurfaceParams& params, const LayerGrid& grid) noexcept {
    const double spacing =
        std::max(params.land_cover.parcel_size_m, kMinimumSpacingCells * grid.spacing_m);
    columns_ =
        static_cast<std::int32_t>(std::ceil(grid.nx * grid.spacing_m / spacing)) + 2 * kMargin;
    rows_ = static_cast<std::int32_t>(std::ceil(grid.ny * grid.spacing_m / spacing)) + 2 * kMargin;
    spacing_m_ = static_cast<float>(spacing);
    const std::size_t count = static_cast<std::size_t>(parcel_count());
    Status status = seeds_.allocate(count * sizeof(float2));
    if (!is_ok(status)) return status;
    seeds_kernel<<<raster::blocks_for(count), raster::kThreads, 0, context_.stream>>>(
        raster::stage_key(params.seed, kSeedStage),
        columns_,
        rows_,
        spacing_m_,
        seeds_.as<float2>());
    return launch_status();
  }

  Status assign_parcels(const ParcelLayout& layout,
                        const LayerGrid& grid,
                        const GenerationContext& context,
                        std::int32_t* parcel_id) noexcept {
    parcels_kernel<<<raster::blocks_for(grid.cell_count()), raster::kThreads, 0, context.stream>>>(
        layout.seeds(),
        grid.nx,
        grid.cell_count(),
        grid.spacing_m,
        parcel_id);
    return launch_status();
  }

  Status generate_roads(const SurfaceParams& params,
                        LayerSet& layers,
                        const ParcelLayout& layout,
                        const GenerationContext& context) noexcept {
    const LayerGrid& grid = layers.grid();
    const std::size_t cells = grid.cell_count();
    const std::uint64_t road_cells =
        raster::cells_of(params.land_cover.fractions[id_of(LandClass::road)], cells);
    if (road_cells == 0) return success();
    if (grid.nx > kMaximumCellsPerSide || grid.ny > kMaximumCellsPerSide)
      return failure(StatusCode::invalid_argument,
                     "terrain roads support at most 8000 cells along each side of the grid");
    std::uint8_t* land_cover = layers.u8(LayerId::land_cover);
    raster::DeviceBuffer keys(context);
    raster::Workspace workspace(context);
    Status status = keys.allocate(cells * sizeof(std::uint64_t));
    if (is_ok(status)) status = workspace.allocate();
    if (!is_ok(status)) return status;
    road_key_kernel<<<raster::blocks_for(cells), raster::kThreads, 0, context.stream>>>(
        layout.seeds(),
        land_cover,
        grid.nx,
        cells,
        grid.spacing_m,
        static_cast<float>(0.5 * params.land_cover.road_width_m),
        raster::stage_key(params.seed, kLineStage),
        raster::stage_key(params.seed, kEdgeStage),
        keys.as<std::uint64_t>());
    status = launch_status();
    std::uint64_t candidates = 0;
    if (is_ok(status))
      status = raster::count_cells(workspace,
                                   IsRoadCandidate{keys.as<std::uint64_t>()},
                                   cells,
                                   candidates);
    if (!is_ok(status)) return status;
    if (candidates < road_cells) {
      char message[320];
      std::snprintf(message,
                    sizeof(message),
                    "curf.terrain.surface: the parcel boundaries hold %llu road cells, fewer "
                    "than the %llu that land_cover.fractions.road asks for; the road fraction is "
                    "met only in part (a wider road_width_m or a smaller parcel_size_m adds "
                    "boundary cells)",
                    static_cast<unsigned long long>(candidates),
                    static_cast<unsigned long long>(road_cells));
      log(LogLevel::warning, message);
    }
    const std::uint64_t taken = std::min(road_cells, candidates);
    if (taken == 0) return success();
    const RoadKey road{keys.as<std::uint64_t>()};
    std::uint64_t threshold = 0;
    status = raster::select_key(workspace, road, cells, taken - 1, threshold);
    if (!is_ok(status)) return status;
    return raster::mark_selected(workspace,
                                 road,
                                 cells,
                                 threshold,
                                 id_of(LandClass::road),
                                 land_cover);
  }

  Status assign_parcel_classes(const SurfaceParams& params,
                               LayerSet& layers,
                               const ParcelLayout& layout,
                               const std::int32_t* parcel_id,
                               const GenerationContext& context) noexcept {
    static_assert(kParcelClassCount == 4 && id_of(LandClass::bare_soil) == 0,
                  "the parcel classes are the land classes 0 to 3");
    const LayerGrid& grid = layers.grid();
    const std::size_t cells = grid.cell_count();
    std::uint8_t* land_cover = layers.u8(LayerId::land_cover);
    raster::Workspace workspace(context);
    Status status = workspace.allocate();
    std::uint64_t area = 0;
    if (is_ok(status))
      status = raster::count_cells(workspace, raster::IsUnassigned{land_cover}, cells, area);
    if (!is_ok(status) || area == 0) return status;

    // Cumulative targets over the parcel classes, scaled to the area left.
    std::array<std::uint64_t, kParcelClassCount> wanted{};
    std::uint64_t wanted_total = 0;
    for (int land_class = 0; land_class < kParcelClassCount; ++land_class) {
      wanted[land_class] = raster::cells_of(params.land_cover.fractions[land_class], cells);
      wanted_total += wanted[land_class];
    }
    Targets targets{};
    std::uint64_t running = 0;
    for (int land_class = 0; land_class < kParcelClassCount; ++land_class) {
      running += wanted[land_class];
      // Nothing requested: every parcel becomes grass.
      const bool none_before_grass = land_class == id_of(LandClass::bare_soil);
      targets.cumulative[land_class] =
          wanted_total == 0 ? (none_before_grass ? 0 : static_cast<std::int64_t>(area))
                            : static_cast<std::int64_t>(std::llround(
                                  static_cast<double>(area) * static_cast<double>(running) /
                                  static_cast<double>(wanted_total)));
    }
    targets.cumulative[kParcelClassCount - 1] = static_cast<std::int64_t>(area);

    const std::size_t parcels = static_cast<std::size_t>(layout.parcel_count());
    raster::DeviceBuffer areas(context);
    raster::DeviceBuffer order(context);
    raster::DeviceBuffer sorted_order(context);
    raster::DeviceBuffer ids(context);
    raster::DeviceBuffer sorted_ids(context);
    raster::DeviceBuffer sorted_areas(context);
    raster::DeviceBuffer offsets(context);
    raster::DeviceBuffer parcel_class(context);
    status = areas.allocate(parcels * sizeof(std::uint32_t));
    if (is_ok(status)) status = order.allocate(parcels * sizeof(std::uint32_t));
    if (is_ok(status)) status = sorted_order.allocate(parcels * sizeof(std::uint32_t));
    if (is_ok(status)) status = ids.allocate(parcels * sizeof(std::int32_t));
    if (is_ok(status)) status = sorted_ids.allocate(parcels * sizeof(std::int32_t));
    if (is_ok(status)) status = sorted_areas.allocate(parcels * sizeof(std::uint64_t));
    if (is_ok(status)) status = offsets.allocate(parcels * sizeof(std::uint64_t));
    if (is_ok(status)) status = parcel_class.allocate(parcels);
    if (is_ok(status))
      status = cuda_status(cudaMemsetAsync(areas.as<std::uint32_t>(),
                                           0,
                                           parcels * sizeof(std::uint32_t),
                                           context.stream));
    if (!is_ok(status)) return status;

    area_kernel<<<raster::blocks_for(cells), raster::kThreads, 0, context.stream>>>(
        land_cover,
        parcel_id,
        cells,
        areas.as<std::uint32_t>());
    status = launch_status();
    if (!is_ok(status)) return status;
    order_kernel<<<raster::blocks_for(parcels), raster::kThreads, 0, context.stream>>>(
        raster::stage_key(params.seed, kOrderStage),
        parcels,
        order.as<std::uint32_t>(),
        ids.as<std::int32_t>());
    status = launch_status();
    if (!is_ok(status)) return status;

    // A seeded random parcel order (stable radix sort: deterministic), then the exclusive
    // scan of the areas in that order.
    const int count = static_cast<int>(parcels);
    std::size_t sort_bytes = 0;
    std::size_t scan_bytes = 0;
    status = cuda_status(cub::DeviceRadixSort::SortPairs(nullptr,
                                                         sort_bytes,
                                                         order.as<std::uint32_t>(),
                                                         sorted_order.as<std::uint32_t>(),
                                                         ids.as<std::int32_t>(),
                                                         sorted_ids.as<std::int32_t>(),
                                                         count,
                                                         0,
                                                         32,
                                                         context.stream));
    if (is_ok(status))
      status = cuda_status(cub::DeviceScan::ExclusiveSum(nullptr,
                                                         scan_bytes,
                                                         sorted_areas.as<std::uint64_t>(),
                                                         offsets.as<std::uint64_t>(),
                                                         count,
                                                         context.stream));
    raster::DeviceBuffer temporary(context);
    if (is_ok(status))
      status = temporary.allocate(std::max<std::size_t>(std::max(sort_bytes, scan_bytes), 1));
    if (is_ok(status))
      status = cuda_status(cub::DeviceRadixSort::SortPairs(temporary.as<void>(),
                                                           sort_bytes,
                                                           order.as<std::uint32_t>(),
                                                           sorted_order.as<std::uint32_t>(),
                                                           ids.as<std::int32_t>(),
                                                           sorted_ids.as<std::int32_t>(),
                                                           count,
                                                           0,
                                                           32,
                                                           context.stream));
    if (!is_ok(status)) return status;
    gather_kernel<<<raster::blocks_for(parcels), raster::kThreads, 0, context.stream>>>(
        areas.as<std::uint32_t>(),
        sorted_ids.as<std::int32_t>(),
        parcels,
        sorted_areas.as<std::uint64_t>());
    status = launch_status();
    if (is_ok(status))
      status = cuda_status(cub::DeviceScan::ExclusiveSum(temporary.as<void>(),
                                                         scan_bytes,
                                                         sorted_areas.as<std::uint64_t>(),
                                                         offsets.as<std::uint64_t>(),
                                                         count,
                                                         context.stream));
    if (!is_ok(status)) return status;
    class_kernel<<<raster::blocks_for(parcels), raster::kThreads, 0, context.stream>>>(
        targets,
        sorted_ids.as<std::int32_t>(),
        sorted_areas.as<std::uint64_t>(),
        offsets.as<std::uint64_t>(),
        parcels,
        parcel_class.as<std::uint8_t>());
    status = launch_status();
    if (!is_ok(status)) return status;
    paint_kernel<<<raster::blocks_for(cells), raster::kThreads, 0, context.stream>>>(
        parcel_id,
        parcel_class.as<std::uint8_t>(),
        cells,
        land_cover);
    return launch_status();
  }

  Status generate_row_direction(const SurfaceParams& params,
                                LayerSet& layers,
                                const std::int32_t* parcel_id,
                                const GenerationContext& context) noexcept {
    if (layers.layer_imported(LayerId::row_direction)) return success();
    const std::size_t cells = layers.grid().cell_count();
    rows_kernel<<<raster::blocks_for(cells), raster::kThreads, 0, context.stream>>>(
        raster::stage_key(params.seed, kRowStage),
        layers.u8(LayerId::land_cover),
        parcel_id,
        cells,
        layers.f32(LayerId::row_direction));
    return launch_status();
  }

  Status restrict_parcels(const LayerSet& layers,
                          const GenerationContext& context,
                          std::int32_t* parcel_id) noexcept {
    const std::size_t cells = layers.grid().cell_count();
    restrict_kernel<<<raster::blocks_for(cells), raster::kThreads, 0, context.stream>>>(
        static_cast<const std::uint8_t*>(layers.data(LayerId::land_cover)),
        cells,
        parcel_id);
    return launch_status();
  }
}  // namespace curf::terrain
