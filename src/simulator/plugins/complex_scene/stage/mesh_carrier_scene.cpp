// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Planning, setup and per-block work of the carriers of a mesh scene: PO tiles and
 *        SBR paths.
 */
#include "stage/mesh_carrier_scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <new>

#include "mesh/tiling.hpp"
#include "po/triangle_po.hpp"
#include "po/triangle_po_cuda.hpp"

namespace curf::complex_scene {
  namespace {
    // The most PO tiles a mesh may split into.
    constexpr std::size_t kMaximumTiles = std::size_t{1} << 24;

    // The most diffuse points per row, and the most halvings of one tile (2^20 points).
    constexpr std::size_t kMaximumDiffusePoints = std::size_t{1} << 28;
    constexpr int kMaximumDiffuseLevels = 20;

    // Host bytes per tile while the mesh is split: its three vertices, triangle and id.
    constexpr std::size_t kTilingBytesPerTile =
        3 * sizeof(Vec3) + sizeof(std::array<std::uint32_t, 3>) + sizeof(std::uint32_t);

  }  // namespace

  MeshCarrierScene::~MeshCarrierScene() {
    if (block_done_.get()) cudaEventSynchronize(block_done_.get());
  }

  Status MeshCarrierScene::split_mesh(const MeshModel& mesh, const SolverSettings& solver) {
    TriangleMesh tiles;
    const Status status = tile_mesh(mesh.mesh(), solver.max_tile_m(), kMaximumTiles, tiles);
    if (status.code == StatusCode::work_limit)
      return failure(StatusCode::work_limit,
                     "complex scene mesh needs more than 2^24 tiles at this max_tile_m");
    if (!is_ok(status)) return status;

    // The reference point of each tile is its own centroid, computed as the PO
    // kernel computes it, so the reference-phase factor is exactly 1.
    templates_.clear();
    tiles_.clear();
    templates_.reserve(tiles.triangles.size());
    tiles_.reserve(tiles.triangles.size());
    for (std::size_t tile = 0; tile < tiles.triangles.size(); ++tile) {
      const std::array<std::uint32_t, 3>& corners = tiles.triangles[tile];
      const Vec3& a_m = tiles.vertices_m[corners[0]];
      const Vec3& b_m = tiles.vertices_m[corners[1]];
      const Vec3& c_m = tiles.vertices_m[corners[2]];
      const Vec3 centroid_m = scaled(sum(sum(a_m, b_m), c_m), 1.0 / 3.0);
      const Material& material = mesh.materials()[tiles.material_ids[tile]];
      templates_.push_back(
          make_triangle_po_case(a_m,
                                b_m,
                                c_m,
                                material,
                                PoRequest{centroid_m, centroid_m, 0.0, solver.polarization()},
                                solver.diffuse().enabled));
      tiles_.push_back(
          {po_detail::sdk_vector(centroid_m), po_detail::sdk_vector(triangle_normal(tiles, tile))});
    }

    Status status_diffuse = plan_diffuse(mesh, solver, tiles);
    if (!is_ok(status_diffuse)) return status_diffuse;

    // The bounding sphere of the centroids: the center of their bounding box, and the
    // largest distance from it; with diffuse points, also every vertex of a tile with
    // points, since the points lie anywhere in their tiles.
    if (tiles_.empty()) return success();
    curf::Vec3 lowest_m = tiles_.front().centroid_m;
    curf::Vec3 highest_m = lowest_m;
    for (const PoTileGeometry& tile : tiles_) {
      lowest_m = {std::min(lowest_m.x, tile.centroid_m.x),
                  std::min(lowest_m.y, tile.centroid_m.y),
                  std::min(lowest_m.z, tile.centroid_m.z)};
      highest_m = {std::max(highest_m.x, tile.centroid_m.x),
                   std::max(highest_m.y, tile.centroid_m.y),
                   std::max(highest_m.z, tile.centroid_m.z)};
    }
    bounding_center_m_ = po_detail::scaled(po_detail::sum(lowest_m, highest_m), 0.5);
    bounding_radius_m_ = 0;
    for (const PoTileGeometry& tile : tiles_)
      bounding_radius_m_ =
          std::max(bounding_radius_m_,
                   po_detail::norm(curf::subtract(tile.centroid_m, bounding_center_m_)));
    for (std::size_t tile = 0; tile < diffuse_tiles_.size(); ++tile) {
      if (diffuse_tiles_[tile].count == 0) continue;
      for (const std::uint32_t corner : tiles.triangles[tile])
        bounding_radius_m_ =
            std::max(bounding_radius_m_,
                     po_detail::norm(curf::subtract(po_detail::sdk_vector(tiles.vertices_m[corner]),
                                                    bounding_center_m_)));
    }
    return success();
  }

  // With the diffuse block: each tile's points (diffuse_tile_count with the tile area, the
  // density and the seed; none for a material with S = 0), their first column, and the
  // device form of every material's diffuse parameters.
  Status MeshCarrierScene::plan_diffuse(const MeshModel& mesh,
                                        const SolverSettings& solver,
                                        const TriangleMesh& tiles) {
    const DiffuseControls& controls = solver.diffuse();
    diffuse_ = controls.enabled;
    diffuse_seed_ = controls.seed;
    diffuse_count_ = 0;
    diffuse_tiles_.clear();
    diffuse_surfaces_.clear();
    if (!diffuse_) return success();

    for (const Material& material : mesh.materials())
      diffuse_surfaces_.push_back(diffuse_surface(material.diffuse));
    diffuse_tiles_.reserve(tiles.triangles.size());
    for (std::size_t tile = 0; tile < tiles.triangles.size(); ++tile) {
      DiffuseTile entry{};
      entry.first = diffuse_count_;
      entry.material = tiles.material_ids[tile];
      entry.levels = -1;
      const double s = mesh.materials()[entry.material].diffuse.scattering_coefficient;
      if (s > 0.0) {
        const std::array<std::uint32_t, 3>& corners = tiles.triangles[tile];
        const Vec3 doubled_area =
            cross(difference(tiles.vertices_m[corners[1]], tiles.vertices_m[corners[0]]),
                  difference(tiles.vertices_m[corners[2]], tiles.vertices_m[corners[0]]));
        const double area_m2 = 0.5 * norm(doubled_area);
        if (area_m2 > 0.0 && !diffuse_tile_count(area_m2,
                                                 controls.density_per_m2,
                                                 controls.seed,
                                                 tile,
                                                 kMaximumDiffuseLevels,
                                                 entry.count,
                                                 entry.levels,
                                                 entry.weight_m2))
          return failure(StatusCode::work_limit,
                         "complex scene diffuse points: a tile needs more than 2^20 points at "
                         "this density_per_m2 and max_tile_m");
      }
      diffuse_count_ += entry.count;
      if (diffuse_count_ > kMaximumDiffusePoints)
        return failure(StatusCode::work_limit,
                       "complex scene diffuse points: the mesh needs more than 2^28 points per row "
                       "at this density_per_m2");
      diffuse_tiles_.push_back(entry);
    }
    return success();
  }

  void MeshCarrierScene::plan_allocations(const MeshModel& mesh, const SolverSettings& solver) {
    const std::size_t tile_count = tiles_.size();
    const std::size_t entry_bytes = sizeof(TrianglePoCase) + sizeof(c128) +
                                    (shadowing_ ? sizeof(Ray) + sizeof(std::uint8_t) : 0);
    const std::size_t pose_bytes = std::size_t{kMaximumRows} * sizeof(MeshRowPose);

    const std::size_t diffuse_bytes = diffuse_tiles_.size() * sizeof(DiffuseTile) +
                                      diffuse_surfaces_.size() * sizeof(DiffuseSurface);

    allocations_.clear();
    allocations_.push_back(
        {Device::cuda,
         tile_count * (sizeof(TrianglePoCase) + sizeof(PoTileGeometry)) + diffuse_bytes,
         0,
         0});
    allocations_.push_back({Device::cuda, pose_bytes, 0, 0});
    allocations_.push_back({Device::cuda, chunk_entries_ * entry_bytes, 0, 0});
    // A placeholder of zero bytes until discovery sets it from Tracer::estimate_build_bytes;
    // the planner charges only the post-discovery rows.
    tracer_row_ = allocations_.size();
    if (uses_tracer_) allocations_.push_back({Device::cuda, 0, 0, 0});
    allocations_.push_back({Device::host_pinned, pose_bytes, 0, 0});
    allocations_.push_back(
        {Device::host,
         tile_count * (sizeof(PoTileGeometry) + sizeof(TrianglePoCase) + kTilingBytesPerTile) +
             diffuse_bytes,
         0,
         0});
    if (use_ == MeshCarrierUse::alone && solver.method() == SolverMethod::sbr)
      SbrPathSlots::add_allocations(solver, mesh.mesh(), allocations_);
  }

  Status MeshCarrierScene::plan(const MeshModel& mesh,
                                const SolverSettings& solver,
                                MeshCarrierUse use) noexcept {
    try {
      Status status = split_mesh(mesh, solver);
      if (!is_ok(status)) return status;
      pose_scratch_ = PoseScratch(kMaximumRows);
      use_ = use;
      instance_id_ = mesh.mesh_id();
      shadowing_ = solver.shadowing();
      // A scene member is shadowed by the scene's tracer.
      uses_tracer_ =
          use == MeshCarrierUse::alone && (shadowing_ || solver.method() == SolverMethod::sbr);
      shadow_offset_m_ = shadowing_ || uses_tracer_ ? shadow_ray_offset_m(mesh.mesh()) : 0.0;
      // Chunking changes no value: every entry is evaluated on its own.
      const std::size_t entries = std::size_t{kMaximumRows} * tiles_.size();
      chunk_entries_ = std::max<std::size_t>(1, std::min(entries, solver.max_chunk_entries()));
      plan_allocations(mesh, solver);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene mesh carrier planning failed");
    }
  }

  Status MeshCarrierScene::estimate_tracer(const MeshModel& mesh) noexcept {
    if (!uses_tracer_) return success();
    std::size_t bytes = 0;
    const Status status = Tracer::estimate_build_bytes(mesh.mesh(), bytes);
    if (is_ok(status)) allocations_[tracer_row_].fixed_bytes = bytes;
    return status;
  }

  // The uploads run on a private stream that is synchronized before prepare
  // returns, so the first block's kernels on any stream see the data.
  Status MeshCarrierScene::upload_tiles() {
    cudaStream_t stream = nullptr;
    Status status = cuda_status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (!is_ok(status)) return status;
    status = queue_upload(templates_, device_templates_, stream);
    if (is_ok(status)) status = queue_upload(tiles_, device_tiles_, stream);
    if (is_ok(status) && diffuse_)
      status = queue_upload(diffuse_tiles_, device_diffuse_tiles_, stream);
    if (is_ok(status) && diffuse_)
      status = queue_upload(diffuse_surfaces_, device_diffuse_surfaces_, stream);
    const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
    cudaStreamDestroy(stream);
    return is_ok(status) ? synchronized : status;
  }

  Status MeshCarrierScene::allocate_scratch() {
    Status status = device_cases_.reserve(chunk_entries_ * sizeof(TrianglePoCase));
    if (is_ok(status)) status = device_amplitudes_.reserve(chunk_entries_ * sizeof(c128));
    if (is_ok(status) && shadowing_) status = device_rays_.reserve(chunk_entries_ * sizeof(Ray));
    if (is_ok(status) && shadowing_)
      status = device_blocked_.reserve(chunk_entries_ * sizeof(std::uint8_t));
    if (is_ok(status))
      status = device_poses_.reserve(std::size_t{kMaximumRows} * sizeof(MeshRowPose));
    if (!is_ok(status)) return status;

    status = allocate_pinned(std::size_t{kMaximumRows} * sizeof(MeshRowPose), host_poses_);
    if (is_ok(status)) status = upload_done_.create();
    if (is_ok(status)) status = block_done_.create();
    return status;
  }

  Status MeshCarrierScene::prepare(const MeshModel& mesh,
                                   const SolverSettings& solver,
                                   std::int32_t maximum_rows,
                                   const std::vector<SbrGeometry>& anchors,
                                   double anchor_coverage_rad) noexcept {
    try {
      // One GAS in the mesh frame for the whole run: the motion is rigid. The tiles
      // lie on the source triangles, so the source mesh shadows them, and SBR traces
      // the source mesh too.
      Status status = success();
      if (uses_tracer_) {
        status = tracer_.build(mesh.mesh());
        if (!is_ok(status)) return status;
      }

      status = upload_tiles();
      if (is_ok(status)) status = allocate_scratch();
      if (!is_ok(status)) return status;
      templates_ = {};
      first_column_ = 0;

      // An unused path slot sits on tile 0's centroid, inside the checked sphere; the
      // mesh origin only when there are no tiles.
      if (solver.method() == SolverMethod::sbr) {
        const curf::Vec3 unused_slot_m =
            tiles_.empty() ? curf::Vec3{0.0, 0.0, 0.0} : tiles_.front().centroid_m;
        status = path_slots_.prepare(mesh,
                                     solver,
                                     tracer_,
                                     anchors,
                                     anchor_coverage_rad,
                                     maximum_rows,
                                     unused_slot_m);
      }
      row_stride_ = carrier_count();
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene mesh carrier allocation failed");
    }
  }

  Status MeshCarrierScene::prepare_member(std::size_t first_column,
                                          std::size_t row_stride,
                                          std::uint32_t mesh,
                                          ShadowOcclusion& occlusion) noexcept {
    if (use_ != MeshCarrierUse::scene_member)
      return invalid("complex scene mesh carriers were not planned as a scene member");
    try {
      Status status = upload_tiles();
      if (is_ok(status)) status = allocate_scratch();
      if (!is_ok(status)) return status;
      templates_ = {};
      first_column_ = first_column;
      row_stride_ = row_stride;
      scene_mesh_ = mesh;
      occlusion_ = &occlusion;
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene mesh carrier allocation failed");
    }
  }

  std::int32_t MeshCarrierScene::row_capacity() const noexcept {
    return path_slots_.slot_count() > 0 ? std::min(kMaximumRows, path_slots_.row_capacity())
                                        : kMaximumRows;
  }

  ScenePoint MeshCarrierScene::bounding_center(int tx_row) const noexcept {
    return mesh_point_in_scene(poses()[tx_row], bounding_center_m_);
  }

  Status MeshCarrierScene::compute_paths(int row_count) noexcept {
    return path_slots_.compute(poses(), row_count, block_done_.get());
  }

  Status MeshCarrierScene::compute_poses(const MeshModel& mesh, const PulseBlock& pulse) noexcept {
    Status status = cuda_status(cudaEventSynchronize(upload_done_.get()));
    if (!is_ok(status)) return status;

    const auto* tx_times_s = static_cast<const double*>(pulse.tx.TxTime.data);
    const auto* tx_positions_m = static_cast<const double*>(pulse.tx.TxPos.data);
    const auto* carrier_hz = static_cast<const double*>(pulse.tx.carrier_hz.data);
    status = mesh.row_poses(pulse.header.epoch,
                            tx_times_s,
                            static_cast<std::size_t>(pulse.header.tx_count),
                            poses(),
                            pose_scratch_);
    if (!is_ok(status)) return status;
    for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
      MeshRowPose& row_pose = poses()[tx_row];
      double offset_m[3];
      for (int j = 0; j < 3; ++j)
        offset_m[j] = tx_positions_m[3 * tx_row + j] - row_pose.origin_m[j];
      double radar_local_m[3];
      for (int i = 0; i < 3; ++i)
        radar_local_m[i] = row_pose.rotation[0][i] * offset_m[0] +
                           row_pose.rotation[1][i] * offset_m[1] +
                           row_pose.rotation[2][i] * offset_m[2];
      row_pose.radar_local_m = {radar_local_m[0], radar_local_m[1], radar_local_m[2]};
      row_pose.carrier_hz = carrier_hz[tx_row];

      if (!std::isfinite(row_pose.carrier_hz) || !(row_pose.carrier_hz > 0))
        return invalid("complex scene mesh carriers need a finite positive carrier frequency");
      for (int j = 0; j < 3; ++j)
        if (!std::isfinite(row_pose.origin_m[j]) || !std::isfinite(radar_local_m[j]))
          return invalid("complex scene mesh pose or radar position is not finite");
    }
    return success();
  }

  // Queue the chunks of [TX row, tile] entries: cases and shadow rays, the
  // occlusion test, the PO amplitudes, and the carrier rows.
  Status MeshCarrierScene::enqueue_chunks(const CarrierArrays& arrays,
                                          std::size_t row_count,
                                          const ScenePoint& reference_anchor_m,
                                          cudaStream_t stream) {
    const std::size_t entry_count = row_count * tiles_.size();
    for (std::size_t first = 0; first < entry_count; first += chunk_entries_) {
      PoTileChunk chunk{};
      chunk.templates = static_cast<const TrianglePoCase*>(device_templates_.data());
      chunk.tiles = static_cast<const PoTileGeometry*>(device_tiles_.data());
      chunk.poses = static_cast<const MeshRowPose*>(device_poses_.data());
      chunk.tile_count = tiles_.size();
      chunk.first_column = first_column_;
      chunk.carrier_count = row_stride_;
      chunk.first_entry = first;
      chunk.entry_count = std::min(chunk_entries_, entry_count - first);
      chunk.shadow_offset_m = shadow_offset_m_;
      chunk.cases = static_cast<TrianglePoCase*>(device_cases_.data());
      chunk.shadow_rays = shadowing_ ? static_cast<Ray*>(device_rays_.data()) : nullptr;
      chunk.blocked = shadowing_ ? static_cast<std::uint8_t*>(device_blocked_.data()) : nullptr;
      chunk.amplitudes = static_cast<c128*>(device_amplitudes_.data());

      Status status = launch_po_tile_requests(chunk, stream);
      if (is_ok(status) && shadowing_) status = occlude(chunk, stream);
      if (is_ok(status))
        status =
            launch_triangle_po_amplitudes(chunk.cases, chunk.entry_count, chunk.amplitudes, stream);
      if (is_ok(status))
        status = write_po_tile_rows(arrays, chunk, reference_anchor_m, instance_id_, stream);
      if (is_ok(status) && diffuse_count_ > 0)
        status = write_diffuse_rows(
            arrays,
            chunk,
            DiffuseRows{static_cast<const DiffuseTile*>(device_diffuse_tiles_.data()),
                        static_cast<const DiffuseSurface*>(device_diffuse_surfaces_.data()),
                        diffuse_seed_},
            reference_anchor_m,
            instance_id_,
            stream);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  Status MeshCarrierScene::occlude(const PoTileChunk& chunk, cudaStream_t stream) {
    if (use_ == MeshCarrierUse::scene_member)
      return occlusion_->occlude(chunk, scene_mesh_, stream);
    return tracer_.occluded_device(chunk.shadow_rays, chunk.entry_count, chunk.blocked, stream);
  }

  Status MeshCarrierScene::write(const CarrierArrays& arrays,
                                 std::size_t row_count,
                                 const ScenePoint& reference_anchor_m,
                                 cudaStream_t stream) noexcept {
    if (row_count == 0 || carrier_count() == 0) return success();
    Status status = cuda_status(cudaStreamWaitEvent(stream, block_done_.get(), 0));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_poses_.data(),
                                           host_poses_.get(),
                                           row_count * sizeof(MeshRowPose),
                                           cudaMemcpyHostToDevice,
                                           stream));
    // The next block's host work waits only for this upload. The SBR paths are already
    // on the device: compute_paths waited for their evaluation.
    if (is_ok(status)) status = cuda_status(cudaEventRecord(upload_done_.get(), stream));
    if (!is_ok(status)) return status;

    status = enqueue_chunks(arrays, row_count, reference_anchor_m, stream);
    if (is_ok(status))
      status = path_slots_.enqueue(arrays,
                                   row_count,
                                   static_cast<const MeshRowPose*>(device_poses_.data()),
                                   tiles_.size() + diffuse_count_,
                                   row_stride_,
                                   reference_anchor_m,
                                   instance_id_,
                                   stream);
    // Recorded even after a failure, so the next block waits for whatever was queued.
    const Status recorded = cuda_status(cudaEventRecord(block_done_.get(), stream));
    return is_ok(status) ? recorded : status;
  }

}  // namespace curf::complex_scene
