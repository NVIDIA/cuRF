// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The bake loop: PO tiles per bin, SBR per batch of bins, then voxel merging per bin.

#include "bake.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <curf/core/constants.hpp>
#include <curf/core/status.hpp>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <numbers>
#include <utility>

#include "mesh/tiling.hpp"
#include "po/triangle_po.hpp"
#include "po/triangle_po_cuda.hpp"
#include "po/triangle_po_math.hpp"
#include "sbr/sbr.hpp"
#include "trace/cuda_resources.hpp"
#include "trace/tracer.hpp"

#ifndef CURF_BAKE_SCATTERERS_VERSION
#define CURF_BAKE_SCATTERERS_VERSION "unknown"
#endif

namespace curf::bake {
  namespace cs = complex_scene;
  namespace st = scatterer_table;
  using internal::JsonValue;

  namespace {
    constexpr double kDegToRad = std::numbers::pi / 180.0;
    constexpr double kMinFarFieldM = 1e4;
    constexpr double kFarFieldDiagonals = 1000;
    // Bounds on work a bake may plan; exceeding them is reported, not truncated.
    constexpr std::size_t kMaxTiles = std::size_t{1} << 24;
    constexpr std::size_t kMaxCandidates = std::size_t{1} << 22;
    constexpr cs::Vec3 kUp{0.0, 0.0, 1.0};

    double wave_number(double frequency_hz) {
      return 2.0 * std::numbers::pi * frequency_hz / kSpeedOfLight;
    }

    cs::Vec3 look_direction(const st::Aspect& aspect) {
      const double azimuth = aspect.azimuth_deg * kDegToRad;
      const double elevation = aspect.elevation_deg * kDegToRad;
      return {std::cos(elevation) * std::cos(azimuth),
              std::cos(elevation) * std::sin(azimuth),
              std::sin(elevation)};
    }

    bool fail(std::string message, std::string& error) {
      error = std::move(message);
      return false;
    }

    bool check(Status status, const char* what, std::string& error) {
      if (is_ok(status)) return true;
      return fail(std::string(what) + ": " + status.message, error);
    }

    struct DeviceFree {
      void operator()(void* pointer) const noexcept { cudaFree(pointer); }
    };
    template <class T>
    using DeviceArray = std::unique_ptr<T, DeviceFree>;

    template <class T>
    Status allocate(std::size_t count, DeviceArray<T>& array) {
      void* pointer = nullptr;
      const Status status =
          cuda_status(cudaMalloc(&pointer, std::max<std::size_t>(count, 1) * sizeof(T)));
      array.reset(static_cast<T*>(pointer));
      return status;
    }

    // One PO tile of the mesh frame: corners, centroid, unit normal and material.
    struct Tile {
      cs::Vec3 corners[3];
      cs::Vec3 centroid_m;
      cs::Vec3 normal;
      std::uint32_t material;
    };

    std::vector<Tile> make_tiles(const cs::TriangleMesh& tiles) {
      std::vector<Tile> out;
      out.reserve(tiles.triangles.size());
      for (std::size_t i = 0; i < tiles.triangles.size(); ++i) {
        Tile tile{};
        for (int corner = 0; corner < 3; ++corner)
          tile.corners[corner] = tiles.vertices_m[tiles.triangles[i][corner]];
        tile.centroid_m =
            cs::scaled(cs::sum(cs::sum(tile.corners[0], tile.corners[1]), tile.corners[2]),
                       1.0 / 3.0);
        tile.normal = cs::triangle_normal(tiles, i);
        tile.material = tiles.material_ids.empty() ? 0 : tiles.material_ids[i];
        if (cs::norm(tile.normal) > 0) out.push_back(tile);
      }
      return out;
    }

    // Single-bounce contributions of one bin: lit, unshadowed tiles at their centroids.
    bool po_contributions(const std::vector<Tile>& tiles,
                          const std::vector<cs::Material>& materials,
                          cs::Tracer& tracer,
                          double shadow_offset_m,
                          const cs::Vec3& radar_m,
                          double frequency_hz,
                          std::vector<Contribution>& out,
                          std::string& error) {
      std::vector<std::size_t> lit;
      std::vector<cs::Ray> rays;
      for (std::size_t i = 0; i < tiles.size(); ++i) {
        const Tile& tile = tiles[i];
        const cs::Vec3 origin = cs::sum(tile.centroid_m, cs::scaled(tile.normal, shadow_offset_m));
        const cs::Vec3 to_radar = cs::difference(radar_m, origin);
        const double distance_m = cs::norm(to_radar);
        if (!(distance_m > 0) || cs::dot(to_radar, tile.normal) <= 0) continue;
        lit.push_back(i);
        rays.push_back({origin, cs::scaled(to_radar, 1.0 / distance_m), distance_m});
      }
      if (lit.empty()) return true;
      std::vector<std::uint8_t> blocked;
      if (!check(tracer.occluded(rays, blocked), "PO shadow rays", error)) return false;

      std::vector<cs::TrianglePoCase> h_cases, v_cases;
      std::vector<std::size_t> visible;
      for (std::size_t j = 0; j < lit.size(); ++j) {
        if (blocked[j] != 0) continue;
        const Tile& tile = tiles[lit[j]];
        cs::PoRequest request{radar_m, tile.centroid_m, frequency_hz, cs::Polarization::hh, kUp};
        const cs::Material& material = materials[tile.material];
        h_cases.push_back(cs::make_triangle_po_case(tile.corners[0],
                                                    tile.corners[1],
                                                    tile.corners[2],
                                                    material,
                                                    request,
                                                    false));
        request.polarization = cs::Polarization::vv;
        v_cases.push_back(cs::make_triangle_po_case(tile.corners[0],
                                                    tile.corners[1],
                                                    tile.corners[2],
                                                    material,
                                                    request,
                                                    false));
        visible.push_back(lit[j]);
      }
      if (visible.empty()) return true;
      std::vector<std::complex<double>> h, v;
      if (!check(cs::triangle_po_amplitudes_cuda(h_cases, h), "PO amplitudes (H)", error) ||
          !check(cs::triangle_po_amplitudes_cuda(v_cases, v), "PO amplitudes (V)", error))
        return false;
      for (std::size_t j = 0; j < visible.size(); ++j)
        if (h[j] != 0.0 || v[j] != 0.0)
          out.push_back({tiles[visible[j]].centroid_m, h[j], v[j], 1});
      return true;
    }

    // Bounces 2..max of a batch of bins: discover at every bin's radar, then evaluate every
    // candidate at each bin, once per polarization. out[b] receives bin b's paths.
    bool sbr_contributions(cs::SbrSolver& solver,
                           const std::vector<cs::Vec3>& radars_m,
                           const Options& options,
                           const cs::Vec3& unused_point_m,
                           std::vector<std::vector<Contribution>>& out,
                           std::string& error) {
      std::vector<cs::SbrGeometry> anchors;
      anchors.reserve(radars_m.size());
      for (const cs::Vec3& radar : radars_m)
        anchors.push_back({radar, radar, options.frequency_hz, kUp});
      cs::SbrDiscoveryControls discovery;
      discovery.max_bounces = options.max_bounces;
      discovery.launch_nodes = options.launch_nodes;
      cs::SbrDiscoveryReport report;
      const Status found = solver.discover(anchors, discovery, report, kMaxCandidates);
      if (found.code == StatusCode::work_limit)
        return fail(std::string("SBR discovery: ") + found.message +
                        " (lower --bins-per-batch or --launch-nodes)",
                    error);
      if (!check(found, "SBR discovery", error)) return false;
      const std::size_t candidates = solver.candidate_count();
      if (candidates == 0) return true;
      std::vector<cs::FaceSequence> sequences;
      if (!check(solver.candidates(sequences), "SBR candidates", error)) return false;

      const std::size_t rows = radars_m.size();
      std::vector<cs::SbrRow> host_rows;
      host_rows.reserve(rows);
      for (const cs::Vec3& radar : radars_m)
        host_rows.push_back(
            {{radar[0], radar[1], radar[2]}, options.frequency_hz, {kUp[0], kUp[1], kUp[2]}});
      DeviceArray<cs::SbrRow> device_rows;
      DeviceArray<cs::SbrPathCarrier> device_slots;
      if (!check(allocate(rows, device_rows), "SBR row allocation", error) ||
          !check(allocate(rows * candidates, device_slots), "SBR slot allocation", error) ||
          !check(cuda_status(cudaMemcpy(device_rows.get(),
                                        host_rows.data(),
                                        rows * sizeof(cs::SbrRow),
                                        cudaMemcpyHostToDevice)),
                 "SBR row upload",
                 error))
        return false;
      cs::CudaStream stream;
      if (!check(stream.create(), "CUDA stream", error)) return false;

      const curf::Vec3 unused{unused_point_m[0], unused_point_m[1], unused_point_m[2]};
      std::vector<cs::SbrRowSummary> summaries(rows);
      std::vector<cs::SbrPathCarrier> h(rows * candidates), v(rows * candidates);
      for (const cs::Polarization polarization : {cs::Polarization::hh, cs::Polarization::vv}) {
        cs::SbrEvaluationControls controls;
        controls.polarization = polarization;
        if (!check(solver.evaluate(host_rows.empty() ? nullptr : device_rows.get(),
                                   static_cast<int>(rows),
                                   controls,
                                   unused,
                                   device_slots.get(),
                                   candidates,
                                   summaries.data(),
                                   stream.get()),
                   "SBR evaluation",
                   error))
          return false;
        std::vector<cs::SbrPathCarrier>& target = polarization == cs::Polarization::hh ? h : v;
        if (!check(cuda_status(cudaMemcpy(target.data(),
                                          device_slots.get(),
                                          target.size() * sizeof(cs::SbrPathCarrier),
                                          cudaMemcpyDeviceToHost)),
                   "SBR slot download",
                   error))
          return false;
      }

      for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t k = 0; k < candidates; ++k) {
          const cs::SbrPathCarrier& hk = h[row * candidates + k];
          const cs::SbrPathCarrier& vk = v[row * candidates + k];
          const std::complex<double> hh(hk.amplitude.real(), hk.amplitude.imag());
          const std::complex<double> vv(vk.amplitude.real(), vk.amplitude.imag());
          if (hh == 0.0 && vv == 0.0) continue;
          const curf::Vec3& point = hh != 0.0 ? hk.equivalent_m : vk.equivalent_m;
          out[row].push_back(
              {{point.x, point.y, point.z},
               hh,
               vv,
               static_cast<std::uint8_t>(cs::sbr_math::sequence_order(sequences[k]))});
        }
      return true;
    }

    // Half the widest angular extent of any bin, its row height or its azimuth width at the
    // row's centre elevation (rad).
    double widest_half_angle_rad(const st::Grid& grid) {
      const auto rows = static_cast<double>(grid.azimuth_counts.size());
      const double row_height = (grid.elevation_max_deg - grid.elevation_min_deg) / rows;
      double widest = row_height;
      for (std::size_t row = 0; row < grid.azimuth_counts.size(); ++row) {
        const double center =
            grid.elevation_min_deg + (static_cast<double>(row) + 0.5) * row_height;
        const double width = grid.azimuth_span_deg / grid.azimuth_counts[row];
        widest = std::max(widest, width * std::cos(center * kDegToRad));
      }
      return 0.5 * widest * kDegToRad;
    }
  }  // namespace

  VoxelLimits voxel_limits(double frequency_hz, double max_bandwidth_hz, const st::Grid& grid) {
    const double top_hz = frequency_hz + 0.5 * max_bandwidth_hz;
    return {(std::numbers::pi / 4) / (2.0 * wave_number(top_hz) * widest_half_angle_rad(grid)),
            kSpeedOfLight / (8.0 * std::numbers::sqrt3 * max_bandwidth_hz)};
  }

  double default_voxel_size_m(double frequency_hz, double max_bandwidth_hz, const st::Grid& grid) {
    const VoxelLimits limits = voxel_limits(frequency_hz, max_bandwidth_hz, grid);
    return std::min(limits.angular_m, limits.bandwidth_m);
  }

  // Why merging works. Synthesis gives a point carrier with amplitude S at p the propagation
  // phase exp(-j k L), with L = 2 |R - p| the two-way path to the radar R. A bin's coherent
  // return at the bake radar is therefore
  //
  //   E = sum_i S_i exp(-j 2 k |R - p_i|).
  //
  // Moving carrier i from p_i to another point p_c without changing E means giving it
  //
  //   S_i' = S_i exp(-j 2 k (|R - p_i| - |R - p_c|)),
  //
  // and carriers that share p_c then add into one: S_c = sum_i S_i'. This is exact for the
  // radar the bin was baked with (the bin centre) at the bake frequency. At another look
  // direction inside the bin, the range differences |R - p_i| - |R - p_c| change by about
  // |p_i - p_c| times the angle moved, so the merged center is off by a phase of at most about
  // 2 k d dtheta. At another frequency in the radar's band the phase of each member's range
  // difference moves too, by 2 dk (|R - p_i| - |R - p_c|). Keeping the members within one voxel
  // of edge d bounds both errors (voxel_limits, default_voxel_size_m).
  std::vector<Center> merge_bin(const std::vector<Contribution>& contributions,
                                const cs::Vec3& radar_m,
                                double wave_number_rad_per_m,
                                double voxel_m,
                                double prune_floor_db) {
    // 1. Bucket. Each contribution falls in the cube of edge voxel_m that contains it, keyed by
    //    its integer cell (floor of each coordinate / voxel_m). PO tiles and SBR paths share
    //    the buckets: what matters for the phase error is where a carrier is, not how it was
    //    found. std::map keeps the voxels in key order, so the output does not depend on the
    //    order in which the solvers returned contributions.
    using Key = std::array<std::int64_t, 3>;
    std::map<Key, std::vector<const Contribution*>> voxels;
    for (const Contribution& c : contributions) {
      const Key key{static_cast<std::int64_t>(std::floor(c.position_m[0] / voxel_m)),
                    static_cast<std::int64_t>(std::floor(c.position_m[1] / voxel_m)),
                    static_cast<std::int64_t>(std::floor(c.position_m[2] / voxel_m))};
      voxels[key].push_back(&c);
    }

    // One voxel's merged center, in double precision until the table's f32/c64 at the end.
    struct Merged {
      cs::Vec3 position_m;
      std::complex<double> hh, vv;
      std::uint8_t bounce_order;
      double power;  // max(|S_hh|^2, |S_vv|^2), the pruning and sorting key
    };
    std::vector<Merged> merged;
    merged.reserve(voxels.size());
    for (const auto& [key, members] : voxels) {
      // 2. Place. The merged center sits at the members' centroid weighted by power
      //    (|S_hh|^2 + |S_vv|^2), so it lands on the strong scatterers of the voxel rather than
      //    its geometric middle; the stronger a member, the smaller its phase error when the
      //    look direction moves. The strongest member also names the bounce order, which only
      //    labels the center (truth and energy outputs); it does not change the physics.
      double weight = 0, strongest = -1;
      cs::Vec3 centroid{0.0, 0.0, 0.0};
      std::uint8_t bounce_order = 0;
      for (const Contribution* member : members) {
        const double w = std::norm(member->hh) + std::norm(member->vv);
        weight += w;
        centroid = cs::sum(centroid, cs::scaled(member->position_m, w));
        if (w > strongest) {
          strongest = w;
          bounce_order = member->bounce_order;
        }
      }
      // Every member was zero (an unlit path): the voxel returns nothing, so it has no center.
      if (!(weight > 0)) continue;
      centroid = cs::scaled(centroid, 1.0 / weight);
      // The table stores positions as f32. Round the centroid first, so the shift below moves
      // every member to the point the table will hold, and the return stays exact at the bake
      // radar however far the mesh lies from the body origin.
      centroid = {static_cast<double>(static_cast<float>(centroid[0])),
                  static_cast<double>(static_cast<float>(centroid[1])),
                  static_cast<double>(static_cast<float>(centroid[2]))};

      // 3. Shift and sum. Move every member to the centroid with the phase of its two-way range
      //    difference (the identity above), then add. Exact ranges are used, not the plane-wave
      //    form 2 u.(p_i - p_c), so the merge stays exact at the bake radar's finite distance.
      //    H and V use the same geometry, so one shift serves both.
      const double centroid_range = cs::norm(cs::difference(radar_m, centroid));
      std::complex<double> hh = 0, vv = 0;
      for (const Contribution* member : members) {
        const double range = cs::norm(cs::difference(radar_m, member->position_m));
        const std::complex<double> shift =
            std::polar(1.0, -2.0 * wave_number_rad_per_m * (range - centroid_range));
        hh += member->hh * shift;
        vv += member->vv * shift;
      }
      // Members can cancel: a voxel's merged power may be far below its members' total.
      merged.push_back({centroid, hh, vv, bounce_order, std::max(std::norm(hh), std::norm(vv))});
    }

    // 4. Prune. Drop centers that return nothing, and those more than prune_floor_db below the
    //    bin's strongest merged center (the floor is relative per bin, so a weak aspect keeps
    //    its own structure). Pruning after merging means members that cancel inside a voxel
    //    are judged by what they return together, not one by one.
    double peak = 0;
    for (const Merged& m : merged) peak = std::max(peak, m.power);
    const double floor = peak * std::pow(10.0, prune_floor_db / 10.0);
    std::erase_if(merged, [floor](const Merged& m) { return !(m.power > 0) || m.power < floor; });

    // 5. Sort, strongest first and then by position, so equal inputs always give the same
    //    file. The order is the baker's choice; the table format does not require it.
    std::ranges::sort(merged, [](const Merged& a, const Merged& b) {
      if (a.power != b.power) return a.power > b.power;
      return a.position_m < b.position_m;
    });

    // 6. Store in the table's precision. S_hv is 0: the solvers compute co-polarization only
    //    (see the file comment of bake.hpp).
    std::vector<Center> out;
    out.reserve(merged.size());
    for (const Merged& m : merged)
      out.push_back(
          {{static_cast<float>(m.position_m[0]),
            static_cast<float>(m.position_m[1]),
            static_cast<float>(m.position_m[2])},
           {std::complex<float>(m.hh), std::complex<float>(0.0F), std::complex<float>(m.vv)},
           m.bounce_order});
    return out;
  }

  bool bake(const cs::TriangleMesh& mesh,
            const std::vector<cs::Material>& materials,
            const Options& options,
            st::Table& table,
            std::string& error,
            const Progress& progress,
            const Warning& warning) {
    try {
      // The table's own checks cover the frequency, bandwidth and grid.
      table = {};
      st::Metadata& metadata = table.metadata;
      metadata.producer_name = "curf-bake-scatterers";
      metadata.producer_version = CURF_BAKE_SCATTERERS_VERSION;
      metadata.frequency_hz = options.frequency_hz;
      metadata.max_bandwidth_hz = options.max_bandwidth_hz;
      metadata.grid = options.grid;
      table.bin_offsets.assign(metadata.grid.bin_count() + 1, 0);
      if (!st::validate(table, error)) return false;
      if (options.max_bounces < 1 || options.max_bounces > cs::kMaxBounces)
        return fail("max_bounces must be in 1.." + std::to_string(cs::kMaxBounces), error);
      if (!std::isfinite(options.prune_floor_db) || options.prune_floor_db > 0)
        return fail("prune_floor_db must be finite and <= 0", error);
      if (options.bins_per_batch == 0) return fail("bins_per_batch must be at least 1", error);
      if (options.max_bounces >= 2 && (options.launch_nodes < cs::kMinLaunchNodes ||
                                       options.launch_nodes > cs::kMaxLaunchNodes))
        return fail("launch_nodes must be in " + std::to_string(cs::kMinLaunchNodes) + ".." +
                        std::to_string(cs::kMaxLaunchNodes),
                    error);
      if (mesh.triangles.empty()) return fail("the mesh has no triangles", error);
      if (materials.empty()) return fail("the mesh has no materials", error);

      const VoxelLimits limits =
          voxel_limits(options.frequency_hz, options.max_bandwidth_hz, metadata.grid);
      const double voxel_m = options.voxel_size_m > 0
                                 ? options.voxel_size_m
                                 : std::min(limits.angular_m, limits.bandwidth_m);
      if (!std::isfinite(voxel_m) || !(voxel_m > 0))
        return fail("voxel_size_m must be finite and > 0", error);
      // A coarser voxel is the caller's choice: bake it, but say what it costs.
      const bool over_bandwidth = voxel_m > limits.bandwidth_m;
      const bool over_angle = voxel_m > limits.angular_m;
      if (warning && over_bandwidth)
        warning("voxel_size_m " + std::to_string(voxel_m) + " m is above " +
                std::to_string(limits.bandwidth_m) + " m, the limit for max_bandwidth_hz " +
                std::to_string(options.max_bandwidth_hz) +
                ": merged centers may be off by more than pi/4 of phase toward the band edges, "
                "so returns and range profiles at that bandwidth may not be realistic");
      if (warning && over_angle)
        warning("voxel_size_m " + std::to_string(voxel_m) + " m is above " +
                std::to_string(limits.angular_m) +
                " m, the limit for this grid's bin width: merged centers may be off by more than "
                "pi/4 of phase away from bin centres, so fluctuation within a bin may not be "
                "realistic");
      const cs::MeshBounds bounds = cs::mesh_bounds(mesh);
      const cs::Vec3 center_m = bounds.center_m();
      const double far_m = options.far_field_distance_m > 0
                               ? options.far_field_distance_m
                               : std::max(kMinFarFieldM, kFarFieldDiagonals * bounds.diagonal_m());
      if (!(far_m > bounds.diagonal_m()))
        return fail("far_field_distance_m must exceed the mesh's bounding-box diagonal", error);

      cs::Tracer tracer;
      if (!check(tracer.build(mesh), "tracer build", error)) return false;
      cs::TriangleMesh tiled;
      if (!check(cs::tile_mesh(mesh, voxel_m, kMaxTiles, tiled), "PO tiling", error)) return false;
      const std::vector<Tile> tiles = make_tiles(tiled);
      const double shadow_offset_m = cs::shadow_ray_offset_m(mesh);

      cs::SbrSolver solver;
      if (options.max_bounces >= 2 &&
          !check(solver.start(mesh, materials, false, tracer), "SBR setup", error))
        return false;

      const double k = wave_number(options.frequency_hz);
      const std::uint64_t bins = metadata.grid.bin_count();
      for (std::uint64_t first = 0; first < bins; first += options.bins_per_batch) {
        const std::uint64_t count = std::min<std::uint64_t>(options.bins_per_batch, bins - first);
        std::vector<cs::Vec3> radars;
        radars.reserve(count);
        for (std::uint64_t b = 0; b < count; ++b)
          radars.push_back(
              cs::sum(center_m,
                      cs::scaled(look_direction(st::bin_center(metadata.grid, first + b)), far_m)));

        std::vector<std::vector<Contribution>> contributions(count);
        for (std::uint64_t b = 0; b < count; ++b)
          if (!po_contributions(tiles,
                                materials,
                                tracer,
                                shadow_offset_m,
                                radars[b],
                                options.frequency_hz,
                                contributions[b],
                                error))
            return fail("bin " + std::to_string(first + b) + ": " + error, error);
        if (options.max_bounces >= 2 &&
            !sbr_contributions(solver, radars, options, center_m, contributions, error))
          return fail("bins " + std::to_string(first) + ".." + std::to_string(first + count - 1) +
                          ": " + error,
                      error);

        for (std::uint64_t b = 0; b < count; ++b) {
          for (const Center& c :
               merge_bin(contributions[b], radars[b], k, voxel_m, options.prune_floor_db)) {
            table.positions.push_back(c.position_m);
            table.scattering.push_back(c.s);
            table.bounce_order.push_back(c.bounce_order);
          }
          table.bin_offsets[first + b + 1] = table.positions.size();
        }
        if (progress) progress(first + count, bins);
      }

      JsonValue baker = JsonValue::object();
      baker.add("solvers", JsonValue::of_string("complex_scene po + sbr"));
      baker.add("max_bounces", JsonValue::of_u64(static_cast<std::uint64_t>(options.max_bounces)));
      baker.add("voxel_size_m", JsonValue::of_double(voxel_m));
      JsonValue voxel_limit = JsonValue::object();
      voxel_limit.add("angular_m", JsonValue::of_double(limits.angular_m));
      voxel_limit.add("bandwidth_m", JsonValue::of_double(limits.bandwidth_m));
      voxel_limit.add("exceeds_angular", JsonValue::of_bool(over_angle));
      voxel_limit.add("exceeds_bandwidth", JsonValue::of_bool(over_bandwidth));
      baker.add("voxel_limits", std::move(voxel_limit));
      baker.add("max_tile_m", JsonValue::of_double(voxel_m));
      baker.add("prune_floor_db", JsonValue::of_double(options.prune_floor_db));
      baker.add("launch_nodes", JsonValue::of_u64(options.launch_nodes));
      baker.add("bins_per_batch", JsonValue::of_u64(options.bins_per_batch));
      baker.add("far_field_distance_m", JsonValue::of_double(far_m));
      baker.add("radar_origin", JsonValue::of_string("mesh bounding-box centre"));
      baker.add("vertical", JsonValue::of_string("body +z"));
      baker.add("diffuse", JsonValue::of_bool(false));
      baker.add("cross_polarization", JsonValue::of_string("not_modeled"));
      metadata.provenance.add("baker", std::move(baker));
      return st::validate(table, error);
    } catch (const std::bad_alloc&) {
      return fail("out of host memory", error);
    }
  }

}  // namespace curf::bake
