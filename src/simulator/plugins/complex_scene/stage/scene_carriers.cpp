// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Planning, setup and per-block work of a scene's carriers: the meshes' PO tiles,
 *        their shadowing by every mesh, and the SBR paths over the scene.
 */
#include "stage/scene_carriers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>

#include "stage/carrier_checks.hpp"
#include "stage/sbr_path_slots.hpp"
#include "stage/stage_support.hpp"

namespace curf::complex_scene {
  namespace {

    // A row may lie this much farther (rad) from its nearest anchor than the coverage the
    // anchors were placed with, as for sbr (stage/sbr_path_slots.cpp).
    constexpr double kAnchorToleranceMargin = 1.0e-3;

    Vec3 unit_from(const Vec3& from_m, const Vec3& to_m) {
      const Vec3 span_m = difference(to_m, from_m);
      return scaled(span_m, 1.0 / norm(span_m));
    }

    double angle_rad(const Vec3& first, const Vec3& second) {
      return std::atan2(norm(cross(first, second)), dot(first, second));
    }

    // Q^T (point - o): a scene point in the mesh frame of a pose.
    Vec3 in_mesh_frame(const MeshRowPose& pose, const std::array<double, 3>& point_m) {
      double offset_m[3];
      for (int j = 0; j < 3; ++j) offset_m[j] = point_m[j] - pose.origin_m[j];
      Vec3 local_m{};
      for (int i = 0; i < 3; ++i)
        local_m[i] = pose.rotation[0][i] * offset_m[0] + pose.rotation[1][i] * offset_m[1] +
                     pose.rotation[2][i] * offset_m[2];
      return local_m;
    }

    InstancePose instance_pose(const MeshRowPose& pose, const ScenePoint& origin_m) {
      InstancePose placed{};
      std::memcpy(placed.rotation, pose.rotation, sizeof(placed.rotation));
      placed.origin_m[0] = pose.origin_m[0] - origin_m.x_m;
      placed.origin_m[1] = pose.origin_m[1] - origin_m.y_m;
      placed.origin_m[2] = pose.origin_m[2] - origin_m.z_m;
      return placed;
    }

    ScenePose scene_pose(const MeshRowPose& pose, const ScenePoint& origin_m) {
      ScenePose placed{};
      std::memcpy(placed.rotation, pose.rotation, sizeof(placed.rotation));
      placed.origin_m = {pose.origin_m[0] - origin_m.x_m,
                         pose.origin_m[1] - origin_m.y_m,
                         pose.origin_m[2] - origin_m.z_m};
      placed.body_origin_m = {pose.body_origin_m[0] - origin_m.x_m,
                              pose.body_origin_m[1] - origin_m.y_m,
                              pose.body_origin_m[2] - origin_m.z_m};
      placed.velocity_m_s = {pose.velocity_m_s[0], pose.velocity_m_s[1], pose.velocity_m_s[2]};
      placed.angular_velocity = {pose.angular_velocity[0],
                                 pose.angular_velocity[1],
                                 pose.angular_velocity[2]};
      return placed;
    }

    // A surface patch's grid for the tracer, placed in a frame whose origin is origin_m
    // (scene). Its face_base stays 0: evaluation frames are only queried for occlusion, which
    // reports no face, and discovery sets the face_base of its own frame.
    SurfaceGrid surface_grid(const SurfacePatchRow& patch, const ScenePoint& origin_m) {
      return {patch.vertices_m,
              patch.nx,
              patch.ny,
              {patch.origin_m.x - origin_m.x_m,
               patch.origin_m.y - origin_m.y_m,
               patch.origin_m.z - origin_m.z_m},
              0};
    }

    curf::Vec3 relative_to(const ScenePoint& point_m, const ScenePoint& origin_m) {
      return {point_m.x_m - origin_m.x_m, point_m.y_m - origin_m.y_m, point_m.z_m - origin_m.z_m};
    }

  }  // namespace

  SceneCarriers::~SceneCarriers() {
    if (block_done_.get()) cudaEventSynchronize(block_done_.get());
  }

  void SceneCarriers::plan_allocations(const SolverSettings& solver) {
    allocations_.clear();
    std::size_t vertex_count = 0;
    std::size_t triangle_count = 0;
    std::size_t chunk_entries = 0;
    for (std::size_t mesh = 0; mesh < members_.size(); ++mesh) {
      const std::span<const AllocationScale> rows = members_[mesh]->allocations();
      allocations_.insert(allocations_.end(), rows.begin(), rows.end());
      vertex_count += meshes_[mesh]->mesh().vertices_m.size();
      triangle_count += meshes_[mesh]->mesh().triangles.size();
      chunk_entries = std::max(chunk_entries, members_[mesh]->chunk_entries());
    }
    // A placeholder of zero bytes until discovery sets it from the tracer's estimate.
    tracer_row_ = allocations_.size();
    allocations_.push_back({Device::cuda, 0, 0, 0});

    const std::size_t meshes = members_.size();
    const int bounces = solver.discovery_controls().max_bounces;
    const std::size_t fixed_evaluation_bytes =
        SceneSbrSolver::evaluation_bytes(0, slot_count_, bounces, evaluation_);
    const std::size_t row_evaluation_bytes =
        SceneSbrSolver::evaluation_bytes(1, slot_count_, bounces, evaluation_) -
        fixed_evaluation_bytes;
    const std::size_t row_bytes =
        sizeof(SbrRow) + sizeof(SceneRowExtent) + meshes * sizeof(ScenePose);
    // Per TX row: its path slots and velocities, its radar, frame and poses, and its
    // evaluation scratch.
    allocations_.push_back({Device::cuda,
                            0,
                            0,
                            slot_count_ * (sizeof(SbrPathCarrier) + sizeof(curf::Vec3)) +
                                row_bytes + row_evaluation_bytes});
    allocations_.push_back(
        {Device::cuda,
         SceneSbrSolver::device_bytes(vertex_count, triangle_count, slot_count_) +
             slot_count_ * (sizeof(std::uint8_t) + sizeof(std::int64_t)) + fixed_evaluation_bytes +
             chunk_entries * sizeof(std::uint32_t),
         0,
         0});
    // Discovery runs once at prepare; its transient peak is declared for the whole run.
    allocations_.push_back(
        {Device::cuda, SbrSolver::discovery_bytes(solver.discovery_controls(), slot_count_), 0, 0});
    allocations_.push_back({Device::host_pinned, 0, 0, row_bytes});
    allocations_.push_back({Device::host, 0, 0, meshes * sizeof(InstancePose)});
    // The surface's rows: placeholders of zero bytes until plan_surface sets them from
    // the patch plan.
    if (surface_.present()) {
      surface_row_ = allocations_.size();
      allocations_.push_back({Device::cuda, 0, 0, 0});
      surface_host_row_ = allocations_.size();
      allocations_.push_back({Device::host, 0, 0, 0});
    }
  }

  Status SceneCarriers::plan(const std::vector<const MeshModel*>& meshes,
                             const SolverSettings& solver) noexcept {
    try {
      meshes_ = meshes;
      members_.clear();
      spheres_.clear();
      member_columns_ = 0;
      for (const MeshModel* mesh : meshes) {
        members_.push_back(std::make_unique<MeshCarrierScene>());
        const Status status = members_.back()->plan(*mesh, solver, MeshCarrierUse::scene_member);
        if (!is_ok(status)) return status;
        member_columns_ += members_.back()->tile_count() + members_.back()->diffuse_count();
        const MeshBounds bounds = mesh_bounds(mesh->mesh());
        spheres_.push_back(
            {bounds.center_m(), 0.5 * bounds.diagonal_m(), mesh_look_center(mesh->mesh())});
      }
      frame_centers_.assign(meshes.size(), ScenePoint{});
      row_poses_.assign(meshes.size(), MeshRowPose{});
      unused_mesh_ = 0;
      while (unused_mesh_ + 1 < members_.size() && members_[unused_mesh_]->tile_count() == 0)
        ++unused_mesh_;
      slot_count_ = solver.max_paths_per_row();
      max_bounces_ = solver.discovery_controls().max_bounces;
      evaluation_ = solver.evaluation_controls();
      if (surface_.present()) evaluation_.blockage_levels = SurfacePatches::kBlockageLevels;
      plan_allocations(solver);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene scene planning failed");
    }
  }

  Status SceneCarriers::estimate_tracer() noexcept {
    try {
      std::vector<const TriangleMesh*> geometry;
      geometry.reserve(meshes_.size());
      for (const MeshModel* mesh : meshes_) geometry.push_back(&mesh->mesh());
      std::size_t bytes = 0;
      const Status status = SceneTracer::estimate_build_bytes(geometry, kMaximumRows, bytes);
      if (is_ok(status)) allocations_[tracer_row_].fixed_bytes = bytes;
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene scene planning failed");
    }
  }

  Status SceneCarriers::prepare_surface(const RunContext& run,
                                        const CollectionLooks& looks) noexcept {
    if (!surface_.present()) return success();
    // One set of materials serves the run: its transmissions share one carrier.
    for (const double carrier_hz : looks.carriers_hz)
      if (carrier_hz != looks.carriers_hz.front())
        return invalid(
            "complex scene scene_sbr with a surface needs one carrier frequency for the run");
    const Status status = stream_.get() ? success() : stream_.create();
    return is_ok(status) ? surface_.prepare(run, looks.carriers_hz.front(), stream_.get()) : status;
  }

  Status SceneCarriers::plan_surface(const CollectionLooks& looks,
                                     const std::vector<std::int64_t>& anchors) noexcept {
    if (!surface_.present()) return success();
    std::size_t mesh_triangles = 0;
    for (const MeshModel* mesh : meshes_) mesh_triangles += mesh->mesh().triangles.size();
    const Status status = surface_.plan(looks,
                                        anchors,
                                        meshes_,
                                        static_cast<std::int32_t>(mesh_triangles),
                                        stream_.get());
    if (!is_ok(status)) return status;
    // Per TX row its patches; for the run discovery's largest anchor and the materials.
    allocations_[surface_row_] = {
        Device::cuda,
        surface_.discovery_device_bytes() + surface_.material_device_bytes(),
        0,
        surface_.row_device_bytes()};
    allocations_[surface_host_row_] = {
        Device::host,
        surface_.discovery_host_bytes() + surface_.material_host_bytes(),
        0,
        0};
    return success();
  }

  Status SceneCarriers::fit_surface_rows(bool rows_planned) noexcept {
    if (!surface_.present()) return success();
    std::size_t free_bytes = 0, total_bytes = 0;
    const Status status = cuda_status(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (!is_ok(status)) return status;
    const std::size_t available_bytes =
        free_bytes -
        std::min(free_bytes, surface_.discovery_device_bytes() + surface_.material_device_bytes());
    const std::size_t rows_fit =
        available_bytes / std::max<std::size_t>(surface_.row_device_bytes(), 1);
    if (rows_fit >= std::size_t(maximum_rows_)) return success();
    if (rows_planned || rows_fit == 0)
      return failure(StatusCode::work_limit,
                     "complex scene scene_sbr: the surface patches of a block's TX rows need "
                     "more device memory than is free; raise surface_patch.spacing_m, lower "
                     "surface_patch.max_extent_m or plan fewer pulses per block");
    maximum_rows_ = static_cast<std::int32_t>(rows_fit);
    return success();
  }

  void SceneCarriers::row_frame(const MeshRowPose* poses, ScenePoint& origin_m, double& radius_m) {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    double lowest_m[3] = {kInfinity, kInfinity, kInfinity};
    double highest_m[3] = {-kInfinity, -kInfinity, -kInfinity};
    std::vector<ScenePoint>& centers_m = frame_centers_;
    for (std::size_t mesh = 0; mesh < spheres_.size(); ++mesh) {
      const Vec3& local_m = spheres_[mesh].center_m;
      centers_m[mesh] = mesh_point_in_scene(poses[mesh], {local_m[0], local_m[1], local_m[2]});
      const double center_m[3] = {centers_m[mesh].x_m, centers_m[mesh].y_m, centers_m[mesh].z_m};
      for (int j = 0; j < 3; ++j) {
        lowest_m[j] = std::min(lowest_m[j], center_m[j] - spheres_[mesh].radius_m);
        highest_m[j] = std::max(highest_m[j], center_m[j] + spheres_[mesh].radius_m);
      }
    }
    origin_m = {0.5 * (lowest_m[0] + highest_m[0]),
                0.5 * (lowest_m[1] + highest_m[1]),
                0.5 * (lowest_m[2] + highest_m[2])};
    radius_m = 0.0;
    for (std::size_t mesh = 0; mesh < spheres_.size(); ++mesh)
      radius_m = std::max(radius_m,
                          std::hypot(centers_m[mesh].x_m - origin_m.x_m,
                                     centers_m[mesh].y_m - origin_m.y_m,
                                     centers_m[mesh].z_m - origin_m.z_m) +
                              spheres_[mesh].radius_m);
  }

  Status SceneCarriers::prepare_anchors(const SolverSettings& solver,
                                        const CollectionLooks& looks,
                                        const std::vector<std::int64_t>& anchors,
                                        double anchor_coverage_rad) {
    const std::size_t anchor_count = anchors.size();
    const std::size_t mesh_count = meshes_.size();
    std::vector<double> times_s;
    times_s.reserve(anchor_count);
    for (const std::int64_t index : anchors) times_s.push_back(looks.times_s[std::size_t(index)]);
    // [anchor][mesh]: each mesh posed at each anchor's transmission.
    std::vector<MeshRowPose> poses(anchor_count * mesh_count);
    std::vector<MeshRowPose> mesh_poses(anchor_count);
    PoseScratch scratch(anchor_count);
    for (std::size_t mesh = 0; mesh < mesh_count; ++mesh) {
      const Status status = meshes_[mesh]->row_poses(looks.epoch,
                                                     times_s.data(),
                                                     anchor_count,
                                                     mesh_poses.data(),
                                                     scratch);
      if (!is_ok(status)) return status;
      for (std::size_t anchor = 0; anchor < anchor_count; ++anchor)
        poses[anchor * mesh_count + mesh] = mesh_poses[anchor];
    }

    std::vector<SceneAnchor> scene_anchors(anchor_count);
    std::vector<ScenePoint> anchor_origins_m(anchor_count);
    anchor_directions_.assign(anchor_count, std::vector<Vec3>(mesh_count));
    for (std::size_t anchor = 0; anchor < anchor_count; ++anchor) {
      const auto look = static_cast<std::size_t>(anchors[anchor]);
      const std::array<double, 3>& platform_m = looks.platform_m[look];
      ScenePoint& origin_m = anchor_origins_m[anchor];
      double radius_m = 0.0;
      row_frame(&poses[anchor * mesh_count], origin_m, radius_m);
      const Vec3 radar_m = {platform_m[0] - origin_m.x_m,
                            platform_m[1] - origin_m.y_m,
                            platform_m[2] - origin_m.z_m};
      const double carrier_hz = looks.carriers_hz[look];
      if (!(carrier_hz > 0.0) || !std::isfinite(carrier_hz))
        return invalid("complex scene SBR discovery anchor is not finite");
      scene_anchors[anchor].geometry = {radar_m, radar_m, carrier_hz, {0.0, 0.0, 1.0}};
      for (std::size_t mesh = 0; mesh < mesh_count; ++mesh) {
        const MeshRowPose& pose = poses[anchor * mesh_count + mesh];
        scene_anchors[anchor].poses.push_back(instance_pose(pose, origin_m));
        anchor_directions_[anchor][mesh] =
            unit_from(spheres_[mesh].look_center_m, in_mesh_frame(pose, platform_m));
      }
    }
    anchor_tolerance_rad_ = anchor_coverage_rad + kAnchorToleranceMargin;

    // Each anchor's surface patches at its own time, in its frame, with a host copy of their
    // vertices for the discovery's posed scene.
    const AnchorSurfaceSource anchor_surface = [&](std::size_t anchor,
                                                   std::vector<AnchorSurfacePatch>& patches) {
      patches.clear();
      if (!surface_.present()) return success();
      const auto look = static_cast<std::size_t>(anchors[anchor]);
      Status status =
          surface_.compute({SurfaceRequest{anchor, looks.times_s[look]}}, stream_.get());
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream_.get()));
      for (std::size_t slot = 0; slot < surface_.patches(anchor).size() && is_ok(status); ++slot) {
        const SurfacePatchRow& row = surface_.rows()[slot];
        AnchorSurfacePatch patch{};
        patch.grid = surface_grid(row, anchor_origins_m[anchor]);
        patch.vertices_m.resize((row.nx + 1ull) * (row.ny + 1ull));
        patch.i0 = row.i0;
        patch.j0 = row.j0;
        status = cuda_status(cudaMemcpy(patch.vertices_m.data(),
                                        row.vertices_m,
                                        patch.vertices_m.size() * sizeof(Vec3),
                                        cudaMemcpyDeviceToHost));
        patches.push_back(std::move(patch));
      }
      return status;
    };
    // With a surface, each row evaluates its anchor window; mesh-only scenes keep the
    // run-wide union, as sbr does.
    const Status status = solver_.discover(scene_anchors,
                                           anchor_surface,
                                           solver.discovery_controls(),
                                           report_,
                                           slot_count_,
                                           surface_.present());
    if (status.code == StatusCode::work_limit ||
        (is_ok(status) && solver_.slot_count() > slot_count_))
      return failure(StatusCode::work_limit, kCandidateOverflowMessage);
    return status;
  }

  Status SceneCarriers::prepare_labels(const std::vector<FaceSequence>& candidates) {
    std::vector<std::uint8_t> orders(slot_count_, 0);
    std::vector<std::int64_t> ids(slot_count_, meshes_[unused_mesh_]->mesh_id());
    for (std::size_t slot = 0; slot < candidates.size(); ++slot) {
      const int order = sbr_math::sequence_order(candidates[slot]);
      orders[slot] = static_cast<std::uint8_t>(order);
      // The mesh of the last face that is not the surface (every candidate has one).
      for (int face = order - 1; face >= 0; --face) {
        const std::uint32_t mesh = solver_.face_mesh(candidates[slot].faces[face]);
        if (mesh == SceneSbrSolver::kSurfaceMesh) continue;
        ids[slot] = meshes_[mesh]->mesh_id();
        break;
      }
    }
    Status status = device_slot_orders_.reserve(slot_count_);
    if (is_ok(status)) status = device_slot_ids_.reserve(slot_count_ * sizeof(std::int64_t));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_slot_orders_.data(),
                                           orders.data(),
                                           slot_count_,
                                           cudaMemcpyHostToDevice,
                                           stream_.get()));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_slot_ids_.data(),
                                           ids.data(),
                                           slot_count_ * sizeof(std::int64_t),
                                           cudaMemcpyHostToDevice,
                                           stream_.get()));
    // The blocks read the labels on the caller's stream.
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream_.get()));
    return status;
  }

  Status SceneCarriers::allocate_rows() {
    const auto rows = std::size_t(maximum_rows_);
    const std::size_t meshes = meshes_.size();
    const std::size_t paths = rows * std::max<std::size_t>(solver_.slot_count(), 1);
    std::size_t chunk_entries = 0;
    for (const std::unique_ptr<MeshCarrierScene>& member : members_)
      chunk_entries = std::max(chunk_entries, member->chunk_entries());
    Status status = device_rows_.reserve(rows * sizeof(SbrRow));
    if (is_ok(status)) status = device_poses_.reserve(rows * meshes * sizeof(ScenePose));
    if (is_ok(status)) status = device_extents_.reserve(rows * sizeof(SceneRowExtent));
    if (is_ok(status)) status = device_paths_.reserve(paths * sizeof(SbrPathCarrier));
    if (is_ok(status)) status = device_velocities_.reserve(paths * sizeof(curf::Vec3));
    if (is_ok(status)) status = device_ray_frames_.reserve(chunk_entries * sizeof(std::uint32_t));
    if (is_ok(status)) status = allocate_pinned(rows * sizeof(SbrRow), host_rows_);
    if (is_ok(status)) status = allocate_pinned(rows * meshes * sizeof(ScenePose), host_poses_);
    if (is_ok(status)) status = allocate_pinned(rows * sizeof(SceneRowExtent), host_extents_);
    const std::size_t surface_slots =
        std::max<std::size_t>(rows * surface_.patches_per_anchor(), 1);
    if (is_ok(status))
      status = device_surface_rows_.reserve(surface_slots * sizeof(SurfacePatchRow));
    if (is_ok(status))
      status = allocate_pinned(surface_slots * sizeof(SurfacePatchRow), host_surface_rows_);
    surface_requests_.assign(rows, SurfaceRequest{0, 0.0});
    if (is_ok(status)) status = rows_ready_.create();
    if (is_ok(status)) status = block_done_.create();
    instance_poses_.assign(rows * meshes, InstancePose{});
    path_speed_bounds_.assign(rows, 0.0);
    summaries_.assign(rows, SbrRowSummary{0, 0.0, 0.0});
    return status;
  }

  Status SceneCarriers::prepare(const SolverSettings& solver,
                                std::int32_t maximum_rows,
                                bool rows_planned,
                                const CollectionLooks& looks,
                                const std::vector<std::int64_t>& anchors,
                                double anchor_coverage_rad) noexcept {
    try {
      maximum_rows_ = std::min(maximum_rows, kMaximumRows);
      looks_ = looks;
      look_of_transmission_.clear();
      for (std::size_t look = 0; look < looks.transmission_ids.size(); ++look)
        look_of_transmission_.emplace(looks.transmission_ids[look],
                                      static_cast<std::int64_t>(look));
      std::vector<const TriangleMesh*> geometry;
      std::vector<SceneMesh> scene_meshes;
      for (const MeshModel* mesh : meshes_) {
        geometry.push_back(&mesh->mesh());
        scene_meshes.push_back({&mesh->mesh(), &mesh->materials()});
      }
      // A surface was prepared and planned before (prepare_surface created the stream then).
      Status status = stream_.get() ? success() : stream_.create();
      if (is_ok(status)) status = fit_surface_rows(rows_planned);
      if (is_ok(status)) status = surface_.reserve(maximum_rows_, stream_.get());
      if (is_ok(status)) status = surface_.prepare_materials(stream_.get());
      if (is_ok(status))
        status = tracer_.build(geometry,
                               static_cast<std::uint32_t>(maximum_rows_),
                               surface_.patches_per_anchor());
      std::size_t first_column = 0;
      for (std::size_t mesh = 0; mesh < members_.size() && is_ok(status); ++mesh) {
        status = members_[mesh]->prepare_member(first_column,
                                                carrier_count(),
                                                static_cast<std::uint32_t>(mesh),
                                                *this);
        first_column += members_[mesh]->tile_count() + members_[mesh]->diffuse_count();
      }
      const SceneSurface scene_surface{surface_.surface(),
                                       surface_.lattice(),
                                       surface_.patch_offset_m(),
                                       surface_.material_table(),
                                       surface_.cell_materials(),
                                       surface_.film_view()};
      if (is_ok(status))
        status = solver_.start(scene_meshes, solver.diffuse().enabled, scene_surface, tracer_);
      if (is_ok(status)) status = prepare_anchors(solver, looks, anchors, anchor_coverage_rad);
      std::vector<FaceSequence> representatives;
      if (is_ok(status)) status = solver_.slot_representatives(representatives);
      if (is_ok(status)) status = prepare_labels(representatives);
      if (is_ok(status)) status = allocate_rows();
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene scene allocation failed");
    }
  }

  ScenePoint SceneCarriers::row_origin(int tx_row) const noexcept {
    const curf::Vec3& origin_m =
        static_cast<const SceneRowExtent*>(host_extents_.get())[tx_row].origin_m;
    return {origin_m.x, origin_m.y, origin_m.z};
  }

  Status SceneCarriers::check_anchor_span(int tx_row) const {
    double nearest_rad = INFINITY;
    for (const std::vector<Vec3>& anchor : anchor_directions_) {
      double farthest_rad = 0.0;
      for (std::size_t mesh = 0; mesh < members_.size(); ++mesh) {
        const curf::Vec3& radar_m = members_[mesh]->row_pose(tx_row).radar_local_m;
        const Vec3 direction =
            unit_from(spheres_[mesh].look_center_m, Vec3{radar_m.x, radar_m.y, radar_m.z});
        farthest_rad = std::max(farthest_rad, angle_rad(direction, anchor[mesh]));
      }
      nearest_rad = std::min(nearest_rad, farthest_rad);
    }
    if (!(nearest_rad <= anchor_tolerance_rad_))
      return invalid(
          "complex scene SBR row lies outside the discovery anchors' look span; bind the "
          "timeline and platform that schedule the pulses");
    return success();
  }

  Status SceneCarriers::compute_poses(const PulseBlock& pulse) noexcept {
    try {
      // The pinned rows are rewritten once the previous block's uploads have read them.
      Status status = cuda_status(cudaEventSynchronize(rows_ready_.get()));
      for (std::size_t mesh = 0; mesh < members_.size() && is_ok(status); ++mesh)
        status = members_[mesh]->compute_poses(*meshes_[mesh], pulse);
      if (!is_ok(status)) return status;

      const std::size_t mesh_count = members_.size();
      const auto* tx_positions_m = static_cast<const double*>(pulse.tx.TxPos.data);
      auto* rows = static_cast<SbrRow*>(host_rows_.get());
      auto* poses = static_cast<ScenePose*>(host_poses_.get());
      auto* extents = static_cast<SceneRowExtent*>(host_extents_.get());
      std::vector<MeshRowPose>& row_poses = row_poses_;
      for (int tx_row = 0; tx_row < pulse.header.tx_count; ++tx_row) {
        status = check_anchor_span(tx_row);
        if (!is_ok(status)) return status;
        for (std::size_t mesh = 0; mesh < mesh_count; ++mesh)
          row_poses[mesh] = members_[mesh]->row_pose(tx_row);
        ScenePoint origin_m{};
        double radius_m = 0.0;
        row_frame(row_poses.data(), origin_m, radius_m);
        if (surface_.present()) {
          // The row's surface: its transmission's anchor and time; the legs reach over its
          // patches.
          const auto found = look_of_transmission_.find(
              static_cast<const std::int64_t*>(pulse.tx.transmission_id.data)[tx_row]);
          if (found == look_of_transmission_.end())
            return invalid(
                "complex scene scene_sbr: a pulse's transmission is not in the timeline");
          const std::size_t anchor = surface_.anchor_of(found->second);
          surface_requests_[std::size_t(tx_row)] = {anchor,
                                                    looks_.times_s[std::size_t(found->second)]};
          for (const PatchLattice& patch : surface_.patches(anchor)) {
            const curf::Vec3 center_m = SurfacePatches::patch_origin_m(patch);
            const double half_diagonal_m =
                0.5 * std::hypot(double(patch.nx), double(patch.ny)) * patch.spacing_m;
            radius_m = std::max(radius_m,
                                std::hypot(center_m.x - origin_m.x_m,
                                           center_m.y - origin_m.y_m,
                                           center_m.z - origin_m.z_m) +
                                    half_diagonal_m);
          }
        }

        double speed_bound_m_s = 0.0;
        for (std::size_t mesh = 0; mesh < mesh_count; ++mesh) {
          const MeshRowPose& pose = row_poses[mesh];
          const std::size_t entry = std::size_t(tx_row) * mesh_count + mesh;
          poses[entry] = scene_pose(pose, origin_m);
          instance_poses_[entry] = instance_pose(pose, origin_m);
          const Vec3& local_m = spheres_[mesh].center_m;
          const ScenePoint center_m =
              mesh_point_in_scene(pose, {local_m[0], local_m[1], local_m[2]});
          speed_bound_m_s = std::max(
              speed_bound_m_s,
              rigid_speed_bound_m_s(pose, body_lever_m(pose, center_m) + spheres_[mesh].radius_m));
        }
        // |dL/dt| / 2 is at most the sum of the bounce points' speeds.
        path_speed_bounds_[std::size_t(tx_row)] = max_bounces_ * speed_bound_m_s;

        // An unused slot sits on a tile 0 centroid (a mesh origin when no mesh has tiles).
        const MeshRowPose& unused_pose = row_poses[unused_mesh_];
        const std::vector<PoTileGeometry>& tiles = members_[unused_mesh_]->tiles();
        const ScenePoint unused_m =
            tiles.empty() ? ScenePoint{unused_pose.origin_m[0],
                                       unused_pose.origin_m[1],
                                       unused_pose.origin_m[2]}
                          : mesh_point_in_scene(unused_pose, tiles.front().centroid_m);
        extents[tx_row] = {{origin_m.x_m, origin_m.y_m, origin_m.z_m},
                           4.0 * radius_m + solver_.leg_offset_m(),
                           relative_to(unused_m, origin_m)};
        const double* tx_m = tx_positions_m + 3 * std::ptrdiff_t{tx_row};
        rows[tx_row] = {{tx_m[0] - origin_m.x_m, tx_m[1] - origin_m.y_m, tx_m[2] - origin_m.z_m},
                        row_poses[0].carrier_hz,
                        {0.0, 0.0, 1.0}};
      }
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene scene pose allocation failed");
    }
  }

  Status SceneCarriers::compute_paths(int row_count) noexcept {
    if (row_count <= 0) return success();
    const auto rows = std::size_t(row_count);
    const std::size_t mesh_count = members_.size();
    cudaStream_t stream = stream_.get();
    // The previous block's writes read the rows, frames and paths rewritten here.
    Status status = cuda_status(cudaStreamWaitEvent(stream, block_done_.get(), 0));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_rows_.data(),
                                           host_rows_.get(),
                                           rows * sizeof(SbrRow),
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_poses_.data(),
                                           host_poses_.get(),
                                           rows * mesh_count * sizeof(ScenePose),
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_extents_.data(),
                                           host_extents_.get(),
                                           rows * sizeof(SceneRowExtent),
                                           cudaMemcpyHostToDevice,
                                           stream));
    std::vector<FrameSurface> surfaces;
    const std::uint32_t surface_slots = surface_.patches_per_anchor();
    if (is_ok(status) && surface_.present()) {
      status = surface_.compute(std::vector<SurfaceRequest>(surface_requests_.begin(),
                                                            surface_requests_.begin() + row_count),
                                stream);
      auto* surface_rows = static_cast<SurfacePatchRow*>(host_surface_rows_.get());
      const auto* extents = static_cast<const SceneRowExtent*>(host_extents_.get());
      for (std::size_t row = 0; row < rows && is_ok(status); ++row) {
        const ScenePoint origin_m{extents[row].origin_m.x,
                                  extents[row].origin_m.y,
                                  extents[row].origin_m.z};
        for (std::uint32_t slot = 0; slot < surface_slots; ++slot) {
          SurfacePatchRow patch = surface_.rows()[row * surface_slots + slot];
          if (patch.nx != 0) {
            surfaces.push_back({static_cast<std::uint32_t>(row), surface_grid(patch, origin_m)});
            patch.origin_m = {patch.origin_m.x - origin_m.x_m,
                              patch.origin_m.y - origin_m.y_m,
                              patch.origin_m.z - origin_m.z_m};
          }
          surface_rows[row * surface_slots + slot] = patch;
        }
      }
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(device_surface_rows_.data(),
                                             host_surface_rows_.get(),
                                             rows * surface_slots * sizeof(SurfacePatchRow),
                                             cudaMemcpyHostToDevice,
                                             stream));
    }
    if (is_ok(status))
      status = tracer_.set_frames(instance_poses_.data(),
                                  static_cast<std::uint32_t>(row_count),
                                  surfaces,
                                  stream);
    // Recorded after a failure too, so the next block waits for whatever was queued.
    const Status recorded = cuda_status(cudaEventRecord(rows_ready_.get(), stream));
    status = is_ok(status) ? recorded : status;
    if (!is_ok(status)) return status;
    // Consecutive rows of one anchor window evaluate together (one window without a
    // surface).
    const std::size_t stride = solver_.slot_count();
    for (std::size_t first = 0; first < rows && is_ok(status);) {
      std::size_t end = first + 1;
      while (surface_.present() && end < rows &&
             surface_requests_[end].anchor == surface_requests_[first].anchor)
        ++end;
      if (!surface_.present()) end = rows;
      if (surface_.present()) status = solver_.use_window(surface_requests_[first].anchor);
      if (is_ok(status))
        status = solver_.evaluate(
            static_cast<const SbrRow*>(device_rows_.data()) + first,
            static_cast<const ScenePose*>(device_poses_.data()) + first * mesh_count,
            static_cast<const SceneRowExtent*>(device_extents_.data()) + first,
            static_cast<const SurfacePatchRow*>(device_surface_rows_.data()) +
                first * surface_slots,
            surface_slots,
            static_cast<int>(end - first),
            evaluation_,
            static_cast<SbrPathCarrier*>(device_paths_.data()) + first * stride,
            static_cast<curf::Vec3*>(device_velocities_.data()) + first * stride,
            stride,
            summaries_.data() + first,
            static_cast<std::uint32_t>(first),
            stream);
      first = end;
    }
    return status;
  }

  Status SceneCarriers::occlude(const PoTileChunk& chunk,
                                std::uint32_t mesh,
                                cudaStream_t stream) noexcept {
    auto* frames = static_cast<std::uint32_t*>(device_ray_frames_.data());
    Status status = pose_shadow_rays(chunk,
                                     static_cast<const ScenePose*>(device_poses_.data()),
                                     mesh,
                                     static_cast<std::uint32_t>(members_.size()),
                                     frames,
                                     stream);
    if (is_ok(status))
      status = tracer_.occluded_in_frames(chunk.shadow_rays,
                                          frames,
                                          chunk.entry_count,
                                          chunk.blocked,
                                          stream);
    return status;
  }

  Status SceneCarriers::write(const CarrierArrays& arrays,
                              std::size_t row_count,
                              const ScenePoint& reference_anchor_m,
                              cudaStream_t stream) noexcept {
    if (row_count == 0 || carrier_count() == 0) return success();
    Status status = cuda_status(cudaStreamWaitEvent(stream, rows_ready_.get(), 0));
    for (std::size_t mesh = 0; mesh < members_.size() && is_ok(status); ++mesh)
      status = members_[mesh]->write(arrays, row_count, reference_anchor_m, stream);
    if (is_ok(status)) {
      ScenePathRows rows{};
      rows.paths = static_cast<const SbrPathCarrier*>(device_paths_.data());
      rows.velocities = static_cast<const curf::Vec3*>(device_velocities_.data());
      rows.extents = static_cast<const SceneRowExtent*>(device_extents_.data());
      rows.bounce_orders = static_cast<const std::uint8_t*>(device_slot_orders_.data());
      rows.instance_ids = static_cast<const std::int64_t*>(device_slot_ids_.data());
      rows.row_count = row_count;
      rows.candidate_count = solver_.slot_count();
      rows.slot_count = slot_count_;
      rows.first_column = member_columns_;
      rows.carrier_count = carrier_count();
      status = write_scene_path_rows(arrays, rows, reference_anchor_m, stream);
    }
    // Recorded even after a failure, so the next block waits for whatever was queued.
    const Status recorded = cuda_status(cudaEventRecord(block_done_.get(), stream));
    return is_ok(status) ? recorded : status;
  }

}  // namespace curf::complex_scene
