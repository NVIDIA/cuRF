// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Placement of the vegetation instances on the GPU.
 * Stand, stand-edge and riparian stems come from bucketed Poisson-disk dart throwing: rounds
 * of keyed darts per bucket, the buckets processed in 3 x 3 color phases so concurrent buckets
 * never share a neighborhood, each bucket's darts in a fixed order. Hedgerow segments are
 * fitted to the parcel boundaries per 5 m cell; isolated trees and shrub clumps come from a
 * Thomas cluster process. Each process counts its instances, an exclusive scan sizes the
 * table, and the same keyed draws then write the rows, so the table is deterministic.
 */
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cub/device/device_scan.cuh>
#include <curf/core/constants.hpp>

#include "generator/device_buffer.hpp"
#include "generator/vegetation_internal.hpp"
#include "generator/vegetation_random.hpp"
#include "generator/vegetation_templates.hpp"

namespace curf::terrain::vegetation {
  namespace {
    // ---- Placement design values ----

    // Stand heights: a field with covariance exp(-d^2 / l^2), l = height_correlation_m, as a
    // sum of random Fourier features; with variations on a share of ln-height variance is
    // independent per instance (a nugget).
    constexpr int kHeightWaves = 256;
    constexpr double kHeightNugget = 0.1;

    // Poisson-disk passes. A candidate conflicts with a stem j of its pass or an earlier pass
    // when d < max(s (R + R_j), kMinimumStemDistance_m), s = stand_spacing x the pass scale and
    // R the nominal crown radius at the instance height, times templates.crown_scale for
    // broadleaf and conifer (stand trees keep their nominal crown size, so R is also the
    // crown's own radius there).
    enum Pass : int { kStandPass = 0, kEdgePass = 1, kRiparianPass = 2 };
    constexpr int kPassCount = 3;
    constexpr int kPassRounds[kPassCount] = {12, 8, 6};
    constexpr double kPassSpacingScale[kPassCount] = {1.0, 0.5, 1.0};
    constexpr double kMinimumStemDistance_m = 1.2;  // design value
    constexpr double kDartsPerSquareMeter = 0.25;   // per round
    constexpr int kPhaseColors = 9;
    constexpr int kSlotPassShift = 30;
    constexpr std::uint32_t kSlotIndexMask = (1u << kSlotPassShift) - 1u;
    constexpr std::uint32_t kMaximumDartIndex = 1u << 24;  // instance-id field width

    constexpr double kEdgeShrubShare = 0.5;
    constexpr double kEdgeTreeHeightScale = 0.75;  // edge trees are younger than the stand
    constexpr double kRiparianBand_m = 15.0;       // dart acceptance 1 - d / band
    constexpr double kRiparianShrubShare = 0.5;
    constexpr double kRiparianTreeHeight_m = 15.0;
    constexpr double kRiparianTreeHeightMax_m = 25.0;

    // Hedgerows: one segment per 5 m cell crossed by a parcel boundary.
    constexpr double kHedgerowElongation = 0.25;  // minor / major boundary-pixel variance
    constexpr double kHedgerowTreeShare = 0.15;   // segments with a small broadleaf tree
    constexpr double kHedgerowTreeHeight_m = 10.0;
    constexpr double kHedgerowTreeHeightMin_m = 8.0;
    constexpr double kHedgerowTreeHeightMax_m = 14.0;

    // Isolated vegetation: Thomas process, parents uniform, children Gaussian around them.
    // isolated_trees_per_km2 is the tree density over bare soil, grass and crop: a share in
    // tight copses (farm tree groups), the rest solitary field trees (one child at the parent);
    // shrub clumps add kShrubsPerTree shrubs per tree.
    constexpr double kParentCell_m = 100.0;
    constexpr int kClusterKinds = 3;
    enum ClusterKind : int { kCopse = 0, kShrubClump = 1, kSolitaryTree = 2 };
    constexpr double kSolitaryTreeShare = 0.4;
    constexpr double kCopseChildren = 5.0;  // mean children per parent
    constexpr double kCopseSpread_m = 3.0;  // SD of the child offset per axis
    constexpr double kShrubsPerTree = 0.5;
    constexpr double kShrubClumpChildren = 5.0;
    constexpr double kShrubClumpSpread_m = 2.0;
    constexpr double kIsolatedConiferShare = 0.2;
    constexpr std::uint32_t kChildDrawOffset = 0x10000;

    constexpr int kProcessIdShift = 56;
    constexpr int kBucketIdShift = 24;

    struct HeightRange {
      double nominal_m;
      double min_m;
      double max_m;
    };

    struct PlacementSetup {
      LayerGrid grid;
      const float* elevation;
      const std::uint8_t* land_cover;
      const std::int32_t* parcel_id;
      const float* water_distance_m;
      const std::uint8_t* stand_kind;
      bool variations;
      bool riparian;
      std::uint64_t dart_keys[kPassCount];
      std::uint64_t crown_key;
      std::uint64_t hedgerow_key;
      std::uint64_t isolated_key;
      const float4* height_waves;
      float height_wave_scale;
      double cd_normalization[kTemplateCount];
      double crown_scale[kTemplateCount];  // on the J17 diameter: crown_scale for trees
      // Poisson-disk buckets
      double bucket_m;
      int buckets_x;
      int buckets_y;
      int bucket_capacity;
      int darts_per_round;
      double spacing_factor[kPassCount];
      // hedgerows
      int segments_x;
      int segments_y;
      double gap_fraction;
      // isolated
      int parents_x;
      int parents_y;
      int parent_cap;
      int child_cap;
      double parent_mean[kClusterKinds];
    };

    // Accepted Poisson-disk stems: per bucket, slots of (offset x, offset y, spacing radius
    // as float bits; pass << 30 | dart index).
    struct BucketStore {
      uint4* slots;
      std::uint32_t* counts;
    };

    struct Candidate {
      bool valid;
      float offset_x_m;  // from the bucket corner
      float offset_y_m;
      double x_m;
      double y_m;
      VegetationTemplate crown;
      std::uint8_t process_id;
      bool size_variation;
      float height_m;
      float spacing_radius_m;
    };

    // ---- Shared device helpers ----

    __device__ bool cell_at(const LayerGrid& grid, double x_m, double y_m, std::size_t& cell) {
      const double u = (x_m - grid.origin_m[0]) / grid.spacing_m;
      const double v = (y_m - grid.origin_m[1]) / grid.spacing_m;
      if (!(u >= 0.0 && u < grid.nx && v >= 0.0 && v < grid.ny)) return false;
      const int i = min(static_cast<int>(::floor(u)), grid.nx - 1);
      const int j = min(static_cast<int>(::floor(v)), grid.ny - 1);
      cell = static_cast<std::size_t>(j) * grid.nx + i;
      return true;
    }

    // Bilinear elevation with the edge-extended border band.
    __device__ float ground_elevation(const PlacementSetup& setup, double x_m, double y_m) {
      const LayerGrid& grid = setup.grid;
      const auto axis = [](double position_cells, int count, int& low, int& high, double& weight) {
        const double u = fmin(fmax(position_cells - 0.5, 0.0), static_cast<double>(count - 1));
        low = min(static_cast<int>(::floor(u)), max(count - 2, 0));
        high = min(low + 1, count - 1);
        weight = u - low;
      };
      int i0 = 0, i1 = 0, j0 = 0, j1 = 0;
      double tx = 0.0, ty = 0.0;
      axis((x_m - grid.origin_m[0]) / grid.spacing_m, grid.nx, i0, i1, tx);
      axis((y_m - grid.origin_m[1]) / grid.spacing_m, grid.ny, j0, j1, ty);
      const auto value = [&](int i, int j) {
        return static_cast<double>(setup.elevation[static_cast<std::size_t>(j) * grid.nx + i]);
      };
      return static_cast<float>((1.0 - ty) * ((1.0 - tx) * value(i0, j0) + tx * value(i1, j0)) +
                                ty * ((1.0 - tx) * value(i0, j1) + tx * value(i1, j1)));
    }

    __device__ double height_field(const PlacementSetup& setup, double x_m, double y_m) {
      const float x = static_cast<float>(x_m - setup.grid.origin_m[0]);
      const float y = static_cast<float>(y_m - setup.grid.origin_m[1]);
      float sum = 0.0f;
      for (int m = 0; m < kHeightWaves; ++m) {
        const float4 wave = setup.height_waves[m];
        sum += cosf(wave.x * x + wave.y * y + wave.z);
      }
      return static_cast<double>(sum * setup.height_wave_scale);
    }

    // ln h = ln nominal + sigma (sqrt(1 - nugget) field + sqrt(nugget) normal), clamped.
    __device__ float draw_height(const TemplateConstants& constants,
                                 const HeightRange& range,
                                 double field,
                                 double nugget_normal,
                                 bool variations) {
      double deviate = ::sqrt(1.0 - kHeightNugget) * field;
      if (variations) deviate += ::sqrt(kHeightNugget) * nugget_normal;
      const double height_m = range.nominal_m * ::exp(constants.height_sigma_ln * deviate);
      return static_cast<float>(fmin(fmax(height_m, range.min_m), range.max_m));
    }

    __device__ HeightRange template_heights(const TemplateConstants& constants) {
      return {constants.height_nominal_m, constants.height_min_m, constants.height_max_m};
    }

    /**
     * One instance row at a stem. The crown diameter is the J17 nominal at the height times
     * templates.crown_scale for broadleaf and conifer; the J17 stem diameter follows it.
     * Crown variation, all zero-mean in crown area
     * and volume: crown-diameter factor from the J17 90 % prediction interval (only with
     * size_variation), asymmetry, rotation and, for trees, lean with the per-instance
     * compensation (horizontal x proj^-1/2, crown length x proj for the leaned bounding
     * ellipsoid). The crown edge is drawn at stamping from the instance id.
     */
    __device__ VegetationInstance make_instance(const PlacementSetup& setup,
                                                double x_m,
                                                double y_m,
                                                VegetationTemplate crown,
                                                std::uint8_t process_id,
                                                float height_m,
                                                std::uint64_t instance_id,
                                                bool size_variation) {
      const TemplateConstants constants = template_constants(crown);
      const std::uint8_t template_id = id_of(crown);
      const std::uint32_t id_low = static_cast<std::uint32_t>(instance_id);
      const std::uint32_t id_high = static_cast<std::uint32_t>(instance_id >> 32);
      const rng::Words first = draw_block(setup.crown_key, id_low, id_high, 0, 0);
      const rng::Words second = draw_block(setup.crown_key, id_low, id_high, 1, 0);
      const double height = height_m;

      double factor = 1.0;
      if (setup.variations && size_variation) {
        const double z = normcdfinv(0.05 + 0.9 * open_uniform(first.v[0]));
        factor = ::exp(constants.crown_sigma_ln * z - setup.cd_normalization[template_id]);
      }
      const double crown_diameter_m =
          nominal_crown_diameter_m(constants, height) * setup.crown_scale[template_id] * factor;
      const double radius_m = 0.5 * crown_diameter_m;

      // |ln(CD_x / CD_y)| uniform in [0, ln 1.3] with a uniform orientation is the log-uniform
      // ratio of the template with the major axis named a.
      double axis_scale = 1.0;
      double rotation_rad = 0.0;
      double lean_rad = 0.0;
      double azimuth_rad = 0.0;
      if (setup.variations) {
        axis_scale = ::exp(0.5 * ::log(kAsymmetryRatioMax) * uniform(first.v[1]));
        rotation_rad = kPi * uniform(first.v[2]);
        if (has_trunk(template_id)) {
          lean_rad = kLeanMax_rad * uniform(first.v[3]);
          azimuth_rad = 2.0 * kPi * uniform(second.v[0]);
        }
      }
      double semi_major_m = radius_m * axis_scale;
      double semi_minor_m = radius_m / axis_scale;
      double crown_length_m = height * constants.crown_ratio;
      if (lean_rad > 0.0) {
        const double slope = ::tan(lean_rad);
        const double aspect = 0.5 * crown_length_m / radius_m;
        const double projection = ::sqrt(1.0 + aspect * aspect * slope * slope);
        const double shrink = 1.0 / ::sqrt(projection);
        semi_major_m *= shrink;
        semi_minor_m *= shrink;
        crown_length_m *= projection;
      }

      VegetationInstance row{};
      row.instance_id = instance_id;
      row.x_m = x_m;
      row.y_m = y_m;
      row.ground_elevation_m = ground_elevation(setup, x_m, y_m);
      row.height_m = height_m;
      row.crown_semi_major_m = static_cast<float>(semi_major_m);
      row.crown_semi_minor_m = static_cast<float>(semi_minor_m);
      row.crown_rotation_rad = static_cast<float>(rotation_rad);
      row.crown_base_m = static_cast<float>(fmax(height - crown_length_m, 0.0));
      row.lean_azimuth_rad = static_cast<float>(azimuth_rad);
      row.lean_angle_rad = static_cast<float>(lean_rad);
      row.trunk_diameter_m =
          has_trunk(template_id)
              ? static_cast<float>(stem_diameter_m(constants, height, crown_diameter_m))
              : 0.0f;
      row.template_id = template_id;
      row.process_id = process_id;
      return row;
    }

    // ---- Poisson-disk passes (stand, stand edge, riparian) ----

    // Dart `dart` of bucket (bucket_x, bucket_y) in a pass: its position and, where the cell
    // admits the pass, its template, height and spacing radius.
    __device__ Candidate dart_candidate(const PlacementSetup& setup,
                                        int pass,
                                        int bucket_x,
                                        int bucket_y,
                                        std::uint32_t dart) {
      Candidate candidate{};
      candidate.valid = false;
      const std::uint32_t bucket =
          static_cast<std::uint32_t>(bucket_y) * setup.buckets_x + bucket_x;
      const rng::Words words = draw_block(setup.dart_keys[pass], bucket, dart, 0, 0);
      candidate.offset_x_m = static_cast<float>(uniform(words.v[0]) * setup.bucket_m);
      candidate.offset_y_m = static_cast<float>(uniform(words.v[1]) * setup.bucket_m);
      candidate.x_m = setup.grid.origin_m[0] + bucket_x * setup.bucket_m +
                      static_cast<double>(candidate.offset_x_m);
      candidate.y_m = setup.grid.origin_m[1] + bucket_y * setup.bucket_m +
                      static_cast<double>(candidate.offset_y_m);
      std::size_t cell = 0;
      if (!cell_at(setup.grid, candidate.x_m, candidate.y_m, cell)) return candidate;
      const auto land = static_cast<LandClass>(setup.land_cover[cell]);
      const std::uint8_t kind = setup.stand_kind[cell];
      // No stem on water, road or the shrub class, whose sigma0 holds its own vegetation.
      if (land == LandClass::water || land == LandClass::road || land == LandClass::shrub)
        return candidate;
      const VegetationTemplate forest_tree = land == LandClass::conifer_forest
                                                 ? VegetationTemplate::conifer
                                                 : VegetationTemplate::broadleaf;

      HeightRange range{};
      if (pass == kStandPass) {
        if (kind != kStandInterior || !is_forest(land)) return candidate;
        candidate.crown = forest_tree;
        candidate.process_id = kStandProcess;
        candidate.size_variation = false;
        range = template_heights(template_constants(candidate.crown));
      } else if (pass == kEdgePass) {
        if (kind != kStandEdge) return candidate;
        const bool shrub = uniform(words.v[3]) < kEdgeShrubShare;
        candidate.crown = shrub ? VegetationTemplate::shrub : forest_tree;
        candidate.process_id = kStandEdgeProcess;
        candidate.size_variation = true;
        range = template_heights(template_constants(candidate.crown));
        if (!shrub) range.nominal_m *= kEdgeTreeHeightScale;
      } else {
        if (!setup.riparian || kind != kNoStand || land > LandClass::crop) return candidate;
        const double distance_m = setup.water_distance_m[cell];
        if (!(distance_m > 0.0 && distance_m <= kRiparianBand_m)) return candidate;
        if (uniform(words.v[2]) >= 1.0 - distance_m / kRiparianBand_m) return candidate;
        const bool shrub = uniform(words.v[3]) < kRiparianShrubShare;
        candidate.crown = shrub ? VegetationTemplate::shrub : VegetationTemplate::broadleaf;
        candidate.process_id = kRiparianProcess;
        candidate.size_variation = true;
        range = shrub ? template_heights(template_constants(VegetationTemplate::shrub))
                      : HeightRange{kRiparianTreeHeight_m,
                                    template_constants(VegetationTemplate::broadleaf).height_min_m,
                                    kRiparianTreeHeightMax_m};
      }

      const rng::Words extra = draw_block(setup.dart_keys[pass], bucket, dart, 1, 0);
      double nugget = 0.0;
      double unused = 0.0;
      normal_pair(extra.v[0], extra.v[1], nugget, unused);
      const TemplateConstants constants = template_constants(candidate.crown);
      candidate.height_m = draw_height(constants,
                                       range,
                                       height_field(setup, candidate.x_m, candidate.y_m),
                                       nugget,
                                       setup.variations);
      candidate.spacing_radius_m =
          static_cast<float>(0.5 * nominal_crown_diameter_m(constants, candidate.height_m) *
                             setup.crown_scale[id_of(candidate.crown)]);
      candidate.valid = true;
      return candidate;
    }

    __device__ bool conflicts(const PlacementSetup& setup,
                              const BucketStore& store,
                              int bucket_x,
                              int bucket_y,
                              std::uint32_t own_count,
                              const Candidate& candidate,
                              double spacing_factor) {
      for (int neighbor_y = bucket_y - 1; neighbor_y <= bucket_y + 1; ++neighbor_y) {
        if (neighbor_y < 0 || neighbor_y >= setup.buckets_y) continue;
        for (int neighbor_x = bucket_x - 1; neighbor_x <= bucket_x + 1; ++neighbor_x) {
          if (neighbor_x < 0 || neighbor_x >= setup.buckets_x) continue;
          const std::size_t neighbor =
              static_cast<std::size_t>(neighbor_y) * setup.buckets_x + neighbor_x;
          const bool own = neighbor_x == bucket_x && neighbor_y == bucket_y;
          const std::uint32_t count = own ? own_count : store.counts[neighbor];
          const double corner_x_m = setup.grid.origin_m[0] + neighbor_x * setup.bucket_m;
          const double corner_y_m = setup.grid.origin_m[1] + neighbor_y * setup.bucket_m;
          const uint4* slots = store.slots + neighbor * setup.bucket_capacity;
          for (std::uint32_t slot = 0; slot < count; ++slot) {
            const uint4 stem = slots[slot];
            const double dx_m =
                corner_x_m + static_cast<double>(__uint_as_float(stem.x)) - candidate.x_m;
            const double dy_m =
                corner_y_m + static_cast<double>(__uint_as_float(stem.y)) - candidate.y_m;
            const double limit_m =
                fmax(spacing_factor * (static_cast<double>(candidate.spacing_radius_m) +
                                       static_cast<double>(__uint_as_float(stem.z))),
                     kMinimumStemDistance_m);
            if (dx_m * dx_m + dy_m * dy_m < limit_m * limit_m) return true;
          }
        }
      }
      return false;
    }

    // One thread per bucket of one color: the bucket's darts of this round, in order.
    __global__ void poisson_disk_phase_kernel(PlacementSetup setup,
                                              BucketStore store,
                                              int pass,
                                              int round,
                                              int color) {
      const int color_x = color % 3;
      const int color_y = color / 3;
      const int columns = (setup.buckets_x - color_x + 2) / 3;
      const int rows = (setup.buckets_y - color_y + 2) / 3;
      const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (columns <= 0 || rows <= 0 || thread >= static_cast<std::int64_t>(columns) * rows) return;
      const int bucket_x = color_x + 3 * static_cast<int>(thread % columns);
      const int bucket_y = color_y + 3 * static_cast<int>(thread / columns);
      const std::size_t bucket = static_cast<std::size_t>(bucket_y) * setup.buckets_x + bucket_x;
      uint4* slots = store.slots + bucket * setup.bucket_capacity;
      std::uint32_t count = store.counts[bucket];
      const double spacing_factor = setup.spacing_factor[pass];
      for (int dart = 0; dart < setup.darts_per_round; ++dart) {
        if (count >= static_cast<std::uint32_t>(setup.bucket_capacity)) break;
        const std::uint32_t index =
            static_cast<std::uint32_t>(round * setup.darts_per_round + dart);
        const Candidate candidate = dart_candidate(setup, pass, bucket_x, bucket_y, index);
        if (!candidate.valid ||
            conflicts(setup, store, bucket_x, bucket_y, count, candidate, spacing_factor))
          continue;
        slots[count] = make_uint4(__float_as_uint(candidate.offset_x_m),
                                  __float_as_uint(candidate.offset_y_m),
                                  __float_as_uint(candidate.spacing_radius_m),
                                  (static_cast<std::uint32_t>(pass) << kSlotPassShift) | index);
        ++count;
      }
      store.counts[bucket] = count;
    }

    __global__ void emit_poisson_disk_kernel(PlacementSetup setup,
                                             BucketStore store,
                                             const std::uint32_t* offsets,
                                             VegetationInstance* rows) {
      const std::int64_t thread = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      const std::int64_t bucket = thread / setup.bucket_capacity;
      const std::uint32_t slot = static_cast<std::uint32_t>(thread % setup.bucket_capacity);
      if (bucket >= static_cast<std::int64_t>(setup.buckets_x) * setup.buckets_y) return;
      if (slot >= store.counts[bucket]) return;
      const uint4 stem = store.slots[bucket * setup.bucket_capacity + slot];
      const int pass = static_cast<int>(stem.w >> kSlotPassShift);
      const std::uint32_t index = stem.w & kSlotIndexMask;
      const int bucket_x = static_cast<int>(bucket % setup.buckets_x);
      const int bucket_y = static_cast<int>(bucket / setup.buckets_x);
      const Candidate candidate = dart_candidate(setup, pass, bucket_x, bucket_y, index);
      const std::uint64_t instance_id =
          (static_cast<std::uint64_t>(candidate.process_id) << kProcessIdShift) |
          (static_cast<std::uint64_t>(bucket) << kBucketIdShift) | index;
      rows[offsets[bucket] + slot] = make_instance(setup,
                                                   candidate.x_m,
                                                   candidate.y_m,
                                                   candidate.crown,
                                                   candidate.process_id,
                                                   candidate.height_m,
                                                   instance_id,
                                                   candidate.size_variation);
    }

    // ---- Hedgerows ----

    struct HedgerowFit {
      bool found;
      double x_m;
      double y_m;
      double direction_rad;  // in [0, pi)
      double half_length_m;
    };

    /**
     * The boundary pixels (parcel cells with a 4-neighbor in another parcel) whose centers
     * lie in segment cell (segment_x, segment_y): their centroid and principal axis give one
     * straight segment, of half-length sqrt(3 lambda_1) (a uniform line), when there are at
     * least one per cell of segment length and they are elongated (corners are left open).
     */
    __device__ HedgerowFit fit_hedgerow(const PlacementSetup& setup, int segment_x, int segment_y) {
      HedgerowFit fit{false, 0.0, 0.0, 0.0, 0.0};
      const LayerGrid& grid = setup.grid;
      const double spacing_m = grid.spacing_m;
      const double left_m = segment_x * kHedgerowSegmentLength_m;
      const double bottom_m = segment_y * kHedgerowSegmentLength_m;
      const int i_first = max(0, static_cast<int>(::ceil(left_m / spacing_m - 0.5)));
      const int i_end =
          min(grid.nx,
              static_cast<int>(::ceil((left_m + kHedgerowSegmentLength_m) / spacing_m - 0.5)));
      const int j_first = max(0, static_cast<int>(::ceil(bottom_m / spacing_m - 0.5)));
      const int j_end =
          min(grid.ny,
              static_cast<int>(::ceil((bottom_m + kHedgerowSegmentLength_m) / spacing_m - 0.5)));
      const auto other_parcel = [&](int i, int j, std::int32_t parcel) {
        if (i < 0 || j < 0 || i >= grid.nx || j >= grid.ny) return false;
        const std::int32_t neighbor = setup.parcel_id[static_cast<std::size_t>(j) * grid.nx + i];
        return neighbor >= 0 && neighbor != parcel;
      };
      double count = 0.0;
      double sum_x = 0.0;
      double sum_y = 0.0;
      double sum_xx = 0.0;
      double sum_xy = 0.0;
      double sum_yy = 0.0;
      for (int j = j_first; j < j_end; ++j) {
        for (int i = i_first; i < i_end; ++i) {
          const std::int32_t parcel = setup.parcel_id[static_cast<std::size_t>(j) * grid.nx + i];
          if (parcel < 0) continue;
          if (!other_parcel(i - 1, j, parcel) && !other_parcel(i + 1, j, parcel) &&
              !other_parcel(i, j - 1, parcel) && !other_parcel(i, j + 1, parcel))
            continue;
          const double x = (i + 0.5) * spacing_m - left_m;
          const double y = (j + 0.5) * spacing_m - bottom_m;
          count += 1.0;
          sum_x += x;
          sum_y += y;
          sum_xx += x * x;
          sum_xy += x * y;
          sum_yy += y * y;
        }
      }
      if (count < kHedgerowSegmentLength_m / spacing_m) return fit;
      const double mean_x = sum_x / count;
      const double mean_y = sum_y / count;
      const double var_xx = sum_xx / count - mean_x * mean_x;
      const double var_xy = sum_xy / count - mean_x * mean_y;
      const double var_yy = sum_yy / count - mean_y * mean_y;
      const double half_difference = 0.5 * (var_xx - var_yy);
      const double root = ::sqrt(half_difference * half_difference + var_xy * var_xy);
      const double major = 0.5 * (var_xx + var_yy) + root;
      const double minor = 0.5 * (var_xx + var_yy) - root;
      if (!(major > 0.0) || minor > kHedgerowElongation * major) return fit;
      double direction_rad = 0.5 * ::atan2(2.0 * var_xy, var_xx - var_yy);
      if (direction_rad < 0.0) direction_rad += kPi;
      fit.found = true;
      fit.x_m = grid.origin_m[0] + left_m + mean_x;
      fit.y_m = grid.origin_m[1] + bottom_m + mean_y;
      fit.direction_rad = direction_rad >= kPi ? 0.0 : direction_rad;
      fit.half_length_m = fmin(::sqrt(3.0 * major), 0.75 * kHedgerowSegmentLength_m);
      return fit;
    }

    __device__ bool admits_stem(const PlacementSetup& setup, double x_m, double y_m) {
      std::size_t cell = 0;
      if (!cell_at(setup.grid, x_m, y_m, cell)) return false;
      const auto land = static_cast<LandClass>(setup.land_cover[cell]);
      return land != LandClass::water && land != LandClass::road && land != LandClass::shrub;
    }

    // The instances of one segment cell (0, 1 or 2: the segment and a small tree), written to
    // `rows` when it is not null.
    __device__ int hedgerow_instances(const PlacementSetup& setup,
                                      int segment_x,
                                      int segment_y,
                                      VegetationInstance* rows) {
      const HedgerowFit fit = fit_hedgerow(setup, segment_x, segment_y);
      if (!fit.found || !admits_stem(setup, fit.x_m, fit.y_m)) return 0;
      const std::uint32_t segment =
          static_cast<std::uint32_t>(segment_y) * setup.segments_x + segment_x;
      const rng::Words words = draw_block(setup.hedgerow_key, segment, 0, 0, 0);
      if (uniform(words.v[0]) < setup.gap_fraction) return 0;
      const double cos_direction = ::cos(fit.direction_rad);
      const double sin_direction = ::sin(fit.direction_rad);
      const double along_m = (2.0 * uniform(words.v[2]) - 1.0) * fit.half_length_m;
      const double tree_x_m = fit.x_m + along_m * cos_direction;
      const double tree_y_m = fit.y_m + along_m * sin_direction;
      const bool tree =
          uniform(words.v[1]) < kHedgerowTreeShare && admits_stem(setup, tree_x_m, tree_y_m);
      if (rows == nullptr) return tree ? 2 : 1;

      const std::uint64_t base_id =
          (static_cast<std::uint64_t>(kHedgerowProcess) << kProcessIdShift) |
          (static_cast<std::uint64_t>(segment) << 1);
      const rng::Words normals = draw_block(setup.hedgerow_key, segment, 1, 0, 0);
      double segment_nugget = 0.0;
      double tree_nugget = 0.0;
      normal_pair(normals.v[0], normals.v[1], segment_nugget, tree_nugget);

      const TemplateConstants hedgerow = template_constants(VegetationTemplate::hedgerow);
      const float height_m = draw_height(hedgerow,
                                         template_heights(hedgerow),
                                         height_field(setup, fit.x_m, fit.y_m),
                                         segment_nugget,
                                         setup.variations);
      const double width_factor =
          setup.variations ? 1.0 + kHedgerowWidthFactorSpread * (2.0 * uniform(words.v[3]) - 1.0)
                           : 1.0;
      const double semi_minor_m = 0.5 * kHedgerowWidthNominal_m * width_factor;
      VegetationInstance row{};
      row.instance_id = base_id;
      row.x_m = fit.x_m;
      row.y_m = fit.y_m;
      row.ground_elevation_m = ground_elevation(setup, fit.x_m, fit.y_m);
      row.height_m = height_m;
      row.crown_semi_major_m = static_cast<float>(fmax(fit.half_length_m, semi_minor_m));
      row.crown_semi_minor_m = static_cast<float>(semi_minor_m);
      row.crown_rotation_rad = static_cast<float>(fit.direction_rad);
      row.template_id = id_of(VegetationTemplate::hedgerow);
      row.process_id = kHedgerowProcess;
      rows[0] = row;
      if (!tree) return 1;

      const TemplateConstants broadleaf = template_constants(VegetationTemplate::broadleaf);
      const float tree_height_m =
          draw_height(broadleaf,
                      {kHedgerowTreeHeight_m, kHedgerowTreeHeightMin_m, kHedgerowTreeHeightMax_m},
                      height_field(setup, tree_x_m, tree_y_m),
                      tree_nugget,
                      setup.variations);
      rows[1] = make_instance(setup,
                              tree_x_m,
                              tree_y_m,
                              VegetationTemplate::broadleaf,
                              kHedgerowProcess,
                              tree_height_m,
                              base_id | 1u,
                              true);
      return 2;
    }

    __global__ void count_hedgerows_kernel(PlacementSetup setup, std::uint32_t* counts) {
      const std::int64_t segment = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (segment >= static_cast<std::int64_t>(setup.segments_x) * setup.segments_y) return;
      counts[segment] = static_cast<std::uint32_t>(
          hedgerow_instances(setup,
                             static_cast<int>(segment % setup.segments_x),
                             static_cast<int>(segment / setup.segments_x),
                             nullptr));
    }

    __global__ void emit_hedgerows_kernel(PlacementSetup setup,
                                          const std::uint32_t* offsets,
                                          VegetationInstance* rows) {
      const std::int64_t segment = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (segment >= static_cast<std::int64_t>(setup.segments_x) * setup.segments_y) return;
      VegetationInstance local[2];
      const int count = hedgerow_instances(setup,
                                           static_cast<int>(segment % setup.segments_x),
                                           static_cast<int>(segment / setup.segments_x),
                                           local);
      for (int k = 0; k < count; ++k) rows[offsets[segment] + k] = local[k];
    }

    // ---- Isolated trees and shrub clumps (Thomas process) ----

    /**
     * Candidate `index` = ((parent cell x 3 + kind) x parent_cap + parent) x child_cap + child.
     * Parent cells of kParentCell_m tile the scene with a one-cell margin, so clusters reach
     * across the border. A child is kept on bare soil, grass or crop. Written to `row` when it
     * is not null.
     */
    __device__ bool isolated_instance(const PlacementSetup& setup,
                                      std::int64_t index,
                                      VegetationInstance* row) {
      const int child = static_cast<int>(index % setup.child_cap);
      std::int64_t rest = index / setup.child_cap;
      const int parent = static_cast<int>(rest % setup.parent_cap);
      rest /= setup.parent_cap;
      const int kind = static_cast<int>(rest % kClusterKinds);
      const std::uint32_t parent_cell = static_cast<std::uint32_t>(rest / kClusterKinds);
      const int parent_cell_x =
          static_cast<int>(parent_cell % static_cast<std::uint32_t>(setup.parents_x));
      const int parent_cell_y =
          static_cast<int>(parent_cell / static_cast<std::uint32_t>(setup.parents_x));
      const std::uint32_t kind_word = static_cast<std::uint32_t>(kind);

      const int parents = poisson_count(setup.parent_mean[kind],
                                        setup.parent_cap,
                                        setup.isolated_key,
                                        parent_cell,
                                        kind_word,
                                        0,
                                        0);
      if (parent >= parents) return false;
      const std::uint32_t parent_word = static_cast<std::uint32_t>(parent) + 1u;
      const rng::Words parent_draws =
          draw_block(setup.isolated_key, parent_cell, kind_word, parent_word, 0);
      const double parent_x_m = setup.grid.origin_m[0] + (parent_cell_x - 1) * kParentCell_m +
                                uniform(parent_draws.v[0]) * kParentCell_m;
      const double parent_y_m = setup.grid.origin_m[1] + (parent_cell_y - 1) * kParentCell_m +
                                uniform(parent_draws.v[1]) * kParentCell_m;
      const int children =
          kind == kSolitaryTree
              ? 1
              : poisson_count(kind == kCopse ? kCopseChildren : kShrubClumpChildren,
                              setup.child_cap,
                              setup.isolated_key,
                              parent_cell,
                              kind_word,
                              parent_word,
                              1);
      if (child >= children) return false;

      const rng::Words child_draws =
          draw_block(setup.isolated_key,
                     parent_cell,
                     kind_word,
                     parent_word,
                     kChildDrawOffset + static_cast<std::uint32_t>(child));
      double offset_x = 0.0;
      double offset_y = 0.0;
      normal_pair(child_draws.v[0], child_draws.v[1], offset_x, offset_y);
      const double spread_m =
          kind == kCopse ? kCopseSpread_m : (kind == kShrubClump ? kShrubClumpSpread_m : 0.0);
      const double x_m = parent_x_m + spread_m * offset_x;
      const double y_m = parent_y_m + spread_m * offset_y;
      std::size_t cell = 0;
      if (!cell_at(setup.grid, x_m, y_m, cell)) return false;
      // Bare soil, grass and crop only.
      if (static_cast<LandClass>(setup.land_cover[cell]) > LandClass::crop) return false;
      if (row == nullptr) return true;

      const bool conifer = uniform(parent_draws.v[2]) < kIsolatedConiferShare;
      const VegetationTemplate crown =
          kind == kShrubClump
              ? VegetationTemplate::shrub
              : (conifer ? VegetationTemplate::conifer : VegetationTemplate::broadleaf);
      double nugget = 0.0;
      double unused = 0.0;
      normal_pair(child_draws.v[2], child_draws.v[3], nugget, unused);
      const TemplateConstants constants = template_constants(crown);
      const float height_m = draw_height(constants,
                                         template_heights(constants),
                                         height_field(setup, x_m, y_m),
                                         nugget,
                                         setup.variations);
      const std::uint64_t instance_id =
          (static_cast<std::uint64_t>(kIsolatedProcess) << kProcessIdShift) |
          static_cast<std::uint64_t>(index);
      *row = make_instance(setup, x_m, y_m, crown, kIsolatedProcess, height_m, instance_id, true);
      return true;
    }

    __global__ void count_isolated_kernel(PlacementSetup setup,
                                          std::int64_t candidates,
                                          std::uint32_t* flags) {
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= candidates) return;
      flags[index] = isolated_instance(setup, index, nullptr) ? 1u : 0u;
    }

    __global__ void emit_isolated_kernel(PlacementSetup setup,
                                         std::int64_t candidates,
                                         const std::uint32_t* offsets,
                                         VegetationInstance* rows) {
      const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= candidates) return;
      VegetationInstance row{};
      if (isolated_instance(setup, index, &row)) rows[offsets[index]] = row;
    }

    // ---- Height field ----

    __global__ void height_waves_kernel(std::uint64_t key, double wavenumber_sd, float4* waves) {
      const int wave = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
      if (wave >= kHeightWaves) return;
      const rng::Words words = draw_block(key, static_cast<std::uint32_t>(wave), 0, 0, 0);
      double kx = 0.0;
      double ky = 0.0;
      normal_pair(words.v[0], words.v[1], kx, ky);
      waves[wave] = make_float4(static_cast<float>(wavenumber_sd * kx),
                                static_cast<float>(wavenumber_sd * ky),
                                static_cast<float>(2.0 * kPi * uniform(words.v[2])),
                                0.0f);
    }

    // ---- Host helpers ----

    // Exclusive scan of counts[0..items) into offsets[0..items]; counts[items] must be 0.
    Status exclusive_scan(const std::uint32_t* counts,
                          std::uint32_t* offsets,
                          std::int64_t items,
                          raster::DeviceBuffer& temporary,
                          std::size_t& temporary_bytes,
                          cudaStream_t stream) noexcept {
      if (items + 1 > INT_MAX)
        return failure(StatusCode::work_limit, "terrain vegetation scan exceeds 2^31 items");
      const int scanned = static_cast<int>(items + 1);
      std::size_t needed = 0;
      Status status = cuda_status(
          cub::DeviceScan::ExclusiveSum(nullptr, needed, counts, offsets, scanned, stream));
      if (!is_ok(status)) return status;
      if (needed > temporary_bytes) {
        status = temporary.allocate(needed);
        if (!is_ok(status)) return status;
        temporary_bytes = needed;
      }
      return cuda_status(cub::DeviceScan::ExclusiveSum(temporary.as<void>(),
                                                       needed,
                                                       counts,
                                                       offsets,
                                                       scanned,
                                                       stream));
    }

    // A count buffer of items + 1 zeros and its offsets, zero too, so a process that is off
    // (never scanned) totals 0.
    Status allocate_counts(std::int64_t items,
                           raster::DeviceBuffer& counts,
                           raster::DeviceBuffer& offsets,
                           cudaStream_t stream) noexcept {
      const std::size_t bytes = static_cast<std::size_t>(items + 1) * sizeof(std::uint32_t);
      Status status = counts.allocate(bytes);
      if (is_ok(status)) status = offsets.allocate(bytes);
      if (is_ok(status)) status = cuda_status(cudaMemsetAsync(counts.as<void>(), 0, bytes, stream));
      if (is_ok(status))
        status = cuda_status(cudaMemsetAsync(offsets.as<void>(), 0, bytes, stream));
      return status;
    }

    int cells_covering(double length_m, double cell_m) noexcept {
      return static_cast<int>(std::ceil(length_m / cell_m - 1e-9));
    }
  }  // namespace

  Status place_instances(const SurfaceParams& params,
                         LayerSet& layers,
                         const LandCoverScratch& scratch,
                         const GenerationContext& context) noexcept {
    const LandCoverParams& land = params.land_cover;
    const LayerGrid& grid = layers.grid();
    const cudaStream_t stream = context.stream;
    if (scratch.stand_kind == nullptr || (land.hedgerows_enabled && scratch.parcel_id == nullptr) ||
        (land.riparian && scratch.water_distance_m == nullptr))
      return failure(StatusCode::invalid_argument,
                     "terrain vegetation needs the land-cover scratch of its generation");
    if (!(land.stand_spacing > 0.0 && land.stand_spacing <= kMaximumStandSpacing) ||
        !(land.height_correlation_m > 0.0) ||
        !(land.isolated_trees_per_km2 >= 0.0 &&
          land.isolated_trees_per_km2 <= kMaximumIsolatedTreesPerKm2))
      return failure(
          StatusCode::invalid_argument,
          "terrain vegetation needs stand_spacing in (0, 4], height_correlation_m > 0 m and "
          "isolated_trees_per_km2 in [0, 10000]");

    PlacementSetup setup{};
    setup.grid = grid;
    setup.elevation = layers.f32(LayerId::elevation);
    setup.land_cover = layers.u8(LayerId::land_cover);
    setup.parcel_id = scratch.parcel_id;
    setup.water_distance_m = scratch.water_distance_m;
    setup.stand_kind = scratch.stand_kind;
    setup.variations = params.templates.variations;
    setup.riparian = land.riparian;
    setup.dart_keys[kStandPass] = stream_key(params.seed, RandomStream::stand_darts);
    setup.dart_keys[kEdgePass] = stream_key(params.seed, RandomStream::edge_darts);
    setup.dart_keys[kRiparianPass] = stream_key(params.seed, RandomStream::riparian_darts);
    setup.crown_key = stream_key(params.seed, RandomStream::crown);
    setup.hedgerow_key = stream_key(params.seed, RandomStream::hedgerow);
    setup.isolated_key = stream_key(params.seed, RandomStream::isolated);
    setup.height_wave_scale = static_cast<float>(std::sqrt(2.0 / kHeightWaves));
    if (!(params.templates.crown_scale >= kMinimumCrownScale &&
          params.templates.crown_scale <= kMaximumCrownScale))
      return failure(StatusCode::invalid_argument,
                     "terrain vegetation needs templates.crown_scale in [0.5, 2.5]");
    for (int id = 0; id < kTemplateCount; ++id) {
      setup.cd_normalization[id] = cd_factor_normalization(
          template_constants(static_cast<VegetationTemplate>(id)).crown_sigma_ln);
      setup.crown_scale[id] =
          has_trunk(static_cast<std::uint8_t>(id)) ? params.templates.crown_scale : 1.0;
    }

    // Buckets hold every conflict distance: s (R_i + R_j) <= 2 s R_max, R_max the largest
    // spacing radius (the scaled J17 radius at the template's height cap).
    double largest_radius_m = 0.0;
    for (const VegetationTemplate crown :
         {VegetationTemplate::broadleaf, VegetationTemplate::conifer, VegetationTemplate::shrub}) {
      const TemplateConstants constants = template_constants(crown);
      largest_radius_m =
          std::max(largest_radius_m,
                   0.5 * nominal_crown_diameter_m(constants, constants.height_max_m) *
                       setup.crown_scale[id_of(crown)]);
    }
    double largest_factor = 0.0;
    for (int pass = 0; pass < kPassCount; ++pass) {
      setup.spacing_factor[pass] = land.stand_spacing * kPassSpacingScale[pass];
      largest_factor = std::max(largest_factor, setup.spacing_factor[pass]);
    }
    const double width_m = grid.nx * grid.spacing_m;
    const double height_m = grid.ny * grid.spacing_m;
    setup.bucket_m = std::max(kMinimumStemDistance_m, 2.0 * largest_factor * largest_radius_m);
    setup.buckets_x = cells_covering(width_m, setup.bucket_m);
    setup.buckets_y = cells_covering(height_m, setup.bucket_m);
    // Stems keep kMinimumStemDistance_m, so discs of half that radius around them are disjoint
    // inside the bucket grown by it: at most 4 (H + d)^2 / (pi d^2) stems per bucket.
    const double grown_m = setup.bucket_m + kMinimumStemDistance_m;
    setup.bucket_capacity =
        static_cast<int>(std::floor(4.0 * grown_m * grown_m /
                                    (kPi * kMinimumStemDistance_m * kMinimumStemDistance_m))) +
        1;
    setup.darts_per_round = std::max(
        1,
        static_cast<int>(std::ceil(kDartsPerSquareMeter * setup.bucket_m * setup.bucket_m)));
    const std::int64_t bucket_count = static_cast<std::int64_t>(setup.buckets_x) * setup.buckets_y;
    const int most_rounds = *std::max_element(kPassRounds, kPassRounds + kPassCount);
    if (static_cast<std::int64_t>(most_rounds) * setup.darts_per_round >= kMaximumDartIndex ||
        bucket_count >= (std::int64_t{1} << 32))
      return failure(StatusCode::work_limit,
                     "terrain stand_spacing too large for the vegetation dart buckets");

    setup.segments_x = cells_covering(width_m, kHedgerowSegmentLength_m);
    setup.segments_y = cells_covering(height_m, kHedgerowSegmentLength_m);
    setup.gap_fraction = land.hedgerow_gap_fraction;

    // Thomas parents per parent cell and kind: rate x share / mean children x cell area.
    const double rate_per_m2 = land.isolated_trees_per_km2 * 1e-6;
    const double kind_share[kClusterKinds] = {1.0 - kSolitaryTreeShare,
                                              kShrubsPerTree,
                                              kSolitaryTreeShare};
    const double kind_children[kClusterKinds] = {kCopseChildren, kShrubClumpChildren, 1.0};
    double largest_parent_mean = 0.0;
    for (int kind = 0; kind < kClusterKinds; ++kind) {
      setup.parent_mean[kind] =
          rate_per_m2 * kind_share[kind] / kind_children[kind] * kParentCell_m * kParentCell_m;
      largest_parent_mean = std::max(largest_parent_mean, setup.parent_mean[kind]);
    }
    const double largest_children = std::max(kCopseChildren, kShrubClumpChildren);
    setup.parent_cap = static_cast<int>(
        std::ceil(largest_parent_mean + 6.0 * std::sqrt(largest_parent_mean) + 4.0));
    setup.child_cap =
        static_cast<int>(std::ceil(largest_children + 6.0 * std::sqrt(largest_children) + 4.0));
    setup.parents_x = cells_covering(width_m, kParentCell_m) + 2;
    setup.parents_y = cells_covering(height_m, kParentCell_m) + 2;
    const std::int64_t isolated_candidates = land.isolated_trees_per_km2 > 0.0
                                                 ? static_cast<std::int64_t>(setup.parents_x) *
                                                       setup.parents_y * kClusterKinds *
                                                       setup.parent_cap * setup.child_cap
                                                 : 0;
    const std::int64_t segment_count =
        land.hedgerows_enabled ? static_cast<std::int64_t>(setup.segments_x) * setup.segments_y : 0;

    // Scratch.
    raster::DeviceBuffer waves(context);
    raster::DeviceBuffer slots(context);
    raster::DeviceBuffer bucket_counts(context);
    raster::DeviceBuffer bucket_offsets(context);
    raster::DeviceBuffer hedgerow_counts(context);
    raster::DeviceBuffer hedgerow_offsets(context);
    raster::DeviceBuffer isolated_flags(context);
    raster::DeviceBuffer isolated_offsets(context);
    raster::DeviceBuffer scan_temporary(context);
    std::size_t scan_bytes = 0;
    Status status = waves.allocate(kHeightWaves * sizeof(float4));
    if (is_ok(status))
      status = slots.allocate(static_cast<std::size_t>(bucket_count) * setup.bucket_capacity *
                              sizeof(uint4));
    if (is_ok(status))
      status = allocate_counts(bucket_count, bucket_counts, bucket_offsets, stream);
    if (is_ok(status))
      status = allocate_counts(segment_count, hedgerow_counts, hedgerow_offsets, stream);
    if (is_ok(status))
      status = allocate_counts(isolated_candidates, isolated_flags, isolated_offsets, stream);
    if (!is_ok(status)) return status;
    setup.height_waves = waves.as<float4>();
    const BucketStore store{slots.as<uint4>(), bucket_counts.as<std::uint32_t>()};

    // Heights: k ~ N(0, 2 / l^2) per axis gives the covariance exp(-d^2 / l^2).
    height_waves_kernel<<<1, kHeightWaves, 0, stream>>>(
        stream_key(params.seed, RandomStream::height_field),
        std::sqrt(2.0) / land.height_correlation_m,
        waves.as<float4>());
    status = cuda_status(cudaGetLastError());

    // Poisson-disk passes, the phase order rotated per round.
    for (int pass = 0; is_ok(status) && pass < kPassCount; ++pass) {
      if (pass == kRiparianPass && !land.riparian) continue;
      for (int round = 0; is_ok(status) && round < kPassRounds[pass]; ++round) {
        for (int phase = 0; is_ok(status) && phase < kPhaseColors; ++phase) {
          const int color = (phase + round) % kPhaseColors;
          const std::int64_t columns = (setup.buckets_x - color % 3 + 2) / 3;
          const std::int64_t rows = (setup.buckets_y - color / 3 + 2) / 3;
          if (columns <= 0 || rows <= 0) continue;
          poisson_disk_phase_kernel<<<raster::blocks_for_each(columns * rows),
                                      raster::kThreads,
                                      0,
                                      stream>>>(setup, store, pass, round, color);
          status = cuda_status(cudaGetLastError());
        }
      }
    }
    if (is_ok(status))
      status = exclusive_scan(bucket_counts.as<std::uint32_t>(),
                              bucket_offsets.as<std::uint32_t>(),
                              bucket_count,
                              scan_temporary,
                              scan_bytes,
                              stream);
    if (is_ok(status) && segment_count > 0) {
      count_hedgerows_kernel<<<raster::blocks_for_each(segment_count),
                               raster::kThreads,
                               0,
                               stream>>>(setup, hedgerow_counts.as<std::uint32_t>());
      status = cuda_status(cudaGetLastError());
      if (is_ok(status))
        status = exclusive_scan(hedgerow_counts.as<std::uint32_t>(),
                                hedgerow_offsets.as<std::uint32_t>(),
                                segment_count,
                                scan_temporary,
                                scan_bytes,
                                stream);
    }
    if (is_ok(status) && isolated_candidates > 0) {
      count_isolated_kernel<<<raster::blocks_for_each(isolated_candidates),
                              raster::kThreads,
                              0,
                              stream>>>(setup,
                                        isolated_candidates,
                                        isolated_flags.as<std::uint32_t>());
      status = cuda_status(cudaGetLastError());
      if (is_ok(status))
        status = exclusive_scan(isolated_flags.as<std::uint32_t>(),
                                isolated_offsets.as<std::uint32_t>(),
                                isolated_candidates,
                                scan_temporary,
                                scan_bytes,
                                stream);
    }
    if (!is_ok(status)) return status;

    // Size the table: the three totals are the last offsets.
    std::uint32_t totals[3] = {0, 0, 0};
    const std::uint32_t* last_offsets[3] = {
        bucket_offsets.as<std::uint32_t>() + bucket_count,
        hedgerow_offsets.as<std::uint32_t>() + segment_count,
        isolated_offsets.as<std::uint32_t>() + isolated_candidates};
    for (int process = 0; process < 3 && is_ok(status); ++process)
      status = cuda_status(cudaMemcpyAsync(&totals[process],
                                           last_offsets[process],
                                           sizeof(std::uint32_t),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    if (!is_ok(status)) return status;
    const std::int64_t poisson_disk_rows = totals[0];
    const std::int64_t hedgerow_rows = totals[1];
    const std::int64_t isolated_rows = totals[2];
    status = layers.resize_instances(poisson_disk_rows + hedgerow_rows + isolated_rows);
    if (!is_ok(status) || layers.instance_count() == 0) return status;

    VegetationInstance* rows = layers.instances();
    if (poisson_disk_rows > 0) {
      emit_poisson_disk_kernel<<<raster::blocks_for_each(bucket_count * setup.bucket_capacity),
                                 raster::kThreads,
                                 0,
                                 stream>>>(setup, store, bucket_offsets.as<std::uint32_t>(), rows);
      status = cuda_status(cudaGetLastError());
    }
    if (is_ok(status) && hedgerow_rows > 0 && segment_count > 0) {
      emit_hedgerows_kernel<<<raster::blocks_for_each(segment_count),
                              raster::kThreads,
                              0,
                              stream>>>(setup,
                                        hedgerow_offsets.as<std::uint32_t>(),
                                        rows + poisson_disk_rows);
      status = cuda_status(cudaGetLastError());
    }
    if (is_ok(status) && isolated_rows > 0 && isolated_candidates > 0) {
      emit_isolated_kernel<<<raster::blocks_for_each(isolated_candidates),
                             raster::kThreads,
                             0,
                             stream>>>(setup,
                                       isolated_candidates,
                                       isolated_offsets.as<std::uint32_t>(),
                                       rows + poisson_disk_rows + hedgerow_rows);
      status = cuda_status(cudaGetLastError());
    }
    return status;
  }
}  // namespace curf::terrain::vegetation
