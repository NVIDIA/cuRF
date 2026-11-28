// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The clutter's meshes with the complex-scene mesh occlusion (mesh_shadows.hpp).
 */
#include "mechanism/mesh_shadows.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <curf/simulation/complex_scene/mesh_occlusion.hpp>
#include <limits>
#include <new>

namespace curf::terrain {
  namespace {
    namespace cs = curf::complex_scene;

    // The segments of at most this many carrier-rows are traced at once.
    constexpr std::int64_t kSegmentChunk = std::int64_t{1} << 21;
    // The bounding spheres are grown by this margin (m).
    constexpr double kSphereMargin_m = 1e-3;

    // Logs "curf.terrain.clutter: mesh id <id>: <detail>" (detail may hold one %lld).
    Status refuse(const IRigidMesh& mesh,
                  const char* detail,
                  long long count,
                  const char* message) noexcept {
      char text[192];
      std::snprintf(text, sizeof(text), detail, count);
      char line[256];
      std::snprintf(line,
                    sizeof(line),
                    "curf.terrain.clutter: mesh id %lld: %s",
                    static_cast<long long>(mesh.mesh_label()),
                    text);
      curf::log(LogLevel::error, line);
      return invalid(message);
    }

    // One tile's candidate segments over a block's rows, written by the segment kernel.
    class TileSegments final : public cs::SegmentSource {
     public:
      TileSegments(const clutter::CarrierConstants& constants,
                   const clutter::MeshSegments& segments) noexcept
          : constants_(constants), segments_(segments) {}
      Status fill(std::int64_t first,
                  std::int64_t count,
                  cs::SegmentRay* rays,
                  std::uint32_t* frames,
                  cudaStream_t stream) const noexcept override {
        return clutter::launch_mesh_segments(constants_,
                                             segments_,
                                             first,
                                             count,
                                             rays,
                                             frames,
                                             stream);
      }

     private:
      const clutter::CarrierConstants& constants_;
      clutter::MeshSegments segments_;
    };

    template <class T>
    Status upload(T*& device, const std::vector<T>& host, cudaStream_t stream) noexcept {
      void* storage = nullptr;
      const std::size_t bytes = sizeof(T) * std::max<std::size_t>(host.size(), 1);
      Status status = cuda_status(cudaMalloc(&storage, bytes));
      if (!is_ok(status)) return status;
      device = static_cast<T*>(storage);
      if (host.empty()) return success();
      return cuda_status(cudaMemcpyAsync(device,
                                         host.data(),
                                         sizeof(T) * host.size(),
                                         cudaMemcpyHostToDevice,
                                         stream));
    }
  }  // namespace

  struct MeshShadows::State {
    std::vector<const IRigidMesh*> meshes;
    std::vector<std::uint8_t> meshed;  // per object
    cs::MeshOcclusion occlusion;
    bool traced = false;  // shadow on: the occlusion is prepared
    std::int32_t* candidates = nullptr;
    std::int64_t candidate_count = 0;
    std::vector<std::int64_t> offsets;  // [tiles + 1]
    double anchor_m[3] = {0.0, 0.0, 0.0};

    void release_device() noexcept {
      if (candidates != nullptr) cudaFree(candidates);
      candidates = nullptr;
      candidate_count = 0;
      offsets.clear();
      occlusion.reset();
      traced = false;
    }
  };

  MeshShadows::MeshShadows() noexcept = default;
  MeshShadows::~MeshShadows() { release(); }

  bool MeshShadows::present() const noexcept {
    return state_ != nullptr && !state_->meshes.empty();
  }

  const std::vector<std::uint8_t>& MeshShadows::meshed_objects() const noexcept {
    static const std::vector<std::uint8_t> kNone;
    return state_ ? state_->meshed : kNone;
  }

  void MeshShadows::release() noexcept {
    if (state_) state_->release_device();
  }

  Status MeshShadows::bind(const ModelBindings& bindings,
                           std::uint32_t slot,
                           const ITerrainLayers* terrain,
                           const std::vector<const ITerrainObject*>& objects) noexcept {
    state_.reset();
    const std::size_t bound = bindings.size(slot);
    if (bound == 0) return success();
    // No silent fallback to the footprint boxes.
    if (!cs::MeshOcclusion::available())
      return failure(StatusCode::not_supported,
                     "terrain clutter meshes need the complex-scene tracer, which this build lacks "
                     "(no OptiX)");
    try {
      auto state = std::make_unique<State>();
      state->meshed.assign(objects.size(), 0);
      for (std::size_t index = 0; index < bound; ++index) {
        const auto* mesh = dynamic_cast<const IRigidMesh*>(bindings.at(slot, index));
        if (mesh == nullptr)
          return invalid("terrain clutter meshes must be curf.complex_scene.mesh models");
        const cs::MeshCheck check = cs::MeshOcclusion::check_mesh(*mesh);
        if (check.defect == cs::MeshDefect::no_triangles)
          return refuse(*mesh,
                        "no triangles",
                        0,
                        "terrain clutter meshes must be meshes with triangles, not target lists");
        if (check.defect == cs::MeshDefect::open_edges)
          return refuse(*mesh,
                        "%lld open edges (used by one face only)",
                        static_cast<long long>(check.count),
                        "terrain clutter meshes must be closed: a mesh has open edges, so it is "
                        "not closed");
        const auto* placement = dynamic_cast<const ITerrainObject*>(mesh->mesh_kinematics());
        if (placement == nullptr)
          return refuse(*mesh,
                        "its kinematics is not a terrain placement",
                        0,
                        "terrain clutter meshes must be placed by curf.terrain.placement "
                        "models");
        if (placement->object_terrain() != terrain)
          return refuse(*mesh,
                        "its placement stands on another terrain",
                        0,
                        "terrain clutter mesh placements must stand on the clutter's terrain "
                        "surface");
        const auto found = std::find(objects.begin(), objects.end(), placement);
        if (found == objects.end())
          return refuse(*mesh,
                        "its placement is not bound in objects",
                        0,
                        "terrain clutter mesh placements must also be bound in the clutter's "
                        "objects");
        state->meshed[static_cast<std::size_t>(found - objects.begin())] = 1;
        state->meshes.push_back(mesh);
      }
      state_ = std::move(state);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "terrain clutter mesh binding allocation failed");
    }
  }

  Status MeshShadows::prepare(const MeshShadowSetup& setup, cudaStream_t stream) noexcept {
    if (!present()) return success();
    State& state = *state_;
    state.release_device();
    std::int64_t triangles = 0;
    for (const IRigidMesh* mesh : state.meshes) triangles += mesh->mesh_triangle_count();
    double megabytes = 0.0;
    std::int64_t max_segments = 0;

    if (setup.shadow) {
      try {
        // The static poses at time 0 of the collection epoch; the anchor is their mean origin.
        const double time_s = 0.0;
        std::vector<clutter::MeshSphere> spheres(state.meshes.size());
        for (double& axis : state.anchor_m) axis = 0.0;
        for (std::size_t m = 0; m < state.meshes.size(); ++m) {
          const IRigidMesh& mesh = *state.meshes[m];
          RigidPose pose{};
          const Status posed = mesh.mesh_poses(setup.epoch, &time_s, 1, &pose);
          if (!is_ok(posed)) return posed;
          for (int axis = 0; axis < 3; ++axis)
            state.anchor_m[axis] += pose.origin_m[axis] / static_cast<double>(state.meshes.size());
          // The bounding sphere on the device: the posed vertices' box center, the farthest
          // vertex (the mesh's host geometry is copied to the device, then released).
          const std::int64_t count = mesh.mesh_vertex_count();
          const std::size_t bytes =
              3 * sizeof(double) * static_cast<std::size_t>(std::max<std::int64_t>(count, 0));
          void* device_storage = nullptr;
          Status status = cuda_status(cudaMalloc(&device_storage, std::max<std::size_t>(bytes, 1)));
          auto* device_vertices = static_cast<double*>(device_storage);
          if (is_ok(status) && bytes > 0)
            status = cuda_status(cudaMemcpyAsync(device_vertices,
                                                 mesh.mesh_vertices_m(),
                                                 bytes,
                                                 cudaMemcpyHostToDevice,
                                                 stream));
          if (is_ok(status))
            status = clutter::mesh_sphere(device_vertices,
                                          count,
                                          pose.rotation,
                                          pose.origin_m,
                                          kSphereMargin_m,
                                          spheres[m],
                                          stream);
          if (device_vertices != nullptr) cudaFree(device_vertices);
          if (!is_ok(status)) return status;
          const clutter::MeshSphere& sphere = spheres[m];
          if (!std::isfinite(sphere.radius_m) || !std::isfinite(sphere.center_m[0]) ||
              !std::isfinite(sphere.center_m[1]) || !std::isfinite(sphere.center_m[2]))
            return refuse(mesh,
                          "posed vertices are not finite",
                          0,
                          "terrain clutter meshes must be posed at finite positions");
        }

        // The disk prefilter, with the carriers' own visibility heights [low, high] (device):
        // a segment rises at least at tan psi_min = min over the TX of (T_z - high) / (the
        // TX's largest horizontal distance to the region) from any visibility point to any
        // planned visibility TX, so it reaches the sphere's top within (top - low) /
        // tan psi_min horizontally. No prefilter (an infinite disk) when a TX is not above
        // every visibility point and every sphere top.
        const std::vector<double>* tx = setup.visibility_tx;
        double low_m = 0.0, high_m = 0.0;
        Status status = clutter::visibility_heights(setup.constants,
                                                    setup.carrier_count,
                                                    low_m,
                                                    high_m,
                                                    stream);
        if (!is_ok(status)) return status;
        double highest_top_m = -std::numeric_limits<double>::infinity();
        for (const clutter::MeshSphere& sphere : spheres)
          highest_top_m = std::max(highest_top_m, sphere.center_m[2] + sphere.radius_m);
        double tan_min = INFINITY;
        if (tx != nullptr && std::isfinite(low_m) && std::isfinite(high_m))
          for (std::size_t t = 0; 3 * t < tx->size(); ++t) {
            const double* p = tx->data() + 3 * t;
            double range_m = 0.0;
            for (const auto& corner : setup.region_corners_m)
              range_m = std::max(range_m, std::hypot(p[0] - corner[0], p[1] - corner[1]));
            const double rise = p[2] - high_m;
            const bool bounded = rise > 0.0 && range_m > 0.0 && p[2] > highest_top_m;
            tan_min = std::min(tan_min, bounded ? rise / range_m : 0.0);
          }
        else
          tan_min = 0.0;
        for (clutter::MeshSphere& sphere : spheres) {
          const double top_m = sphere.center_m[2] + sphere.radius_m;
          const double drop_m = std::max(0.0, top_m - low_m);
          sphere.disk_m = tan_min > 0.0 && std::isfinite(tan_min)
                              ? sphere.radius_m + drop_m / tan_min
                              : INFINITY;
        }

        clutter::MeshSphere* device_spheres = nullptr;
        double* device_tx = nullptr;
        status = upload(device_spheres, spheres, stream);
        if (is_ok(status) && tx != nullptr) status = upload(device_tx, *tx, stream);
        if (is_ok(status))
          status = clutter::build_mesh_candidates(
              setup.constants,
              setup.carrier_count,
              device_spheres,
              static_cast<std::int32_t>(spheres.size()),
              device_tx,
              tx != nullptr ? static_cast<std::int32_t>(tx->size() / 3) : 0,
              state.candidates,
              state.candidate_count,
              stream);
        if (device_spheres != nullptr) cudaFree(device_spheres);
        if (device_tx != nullptr) cudaFree(device_tx);
        if (is_ok(status))
          status = clutter::tile_candidate_offsets(state.candidates,
                                                   state.candidate_count,
                                                   setup.tile,
                                                   setup.tiles,
                                                   state.offsets,
                                                   stream);
        if (!is_ok(status)) return status;

        // max_block_rows x the largest tile's candidates.
        std::int64_t largest = 0;
        for (std::size_t t = 0; t + 1 < state.offsets.size(); ++t)
          largest = std::max(largest, state.offsets[t + 1] - state.offsets[t]);
        max_segments = setup.max_rows * largest;
        std::size_t free_before = 0, free_after = 0, total = 0;
        status = cuda_status(cudaMemGetInfo(&free_before, &total));
        cs::OcclusionSettings settings;
        for (int axis = 0; axis < 3; ++axis) settings.anchor_m[axis] = state.anchor_m[axis];
        settings.max_frames = 1;
        settings.max_segments = std::max<std::int64_t>(1, max_segments);
        settings.chunk_segments = kSegmentChunk;
        settings.count_classes = false;
        if (is_ok(status)) status = state.occlusion.prepare(state.meshes, settings);
        if (is_ok(status)) status = state.occlusion.pose_frames(setup.epoch, &time_s, 1, stream);
        if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
        if (is_ok(status)) status = cuda_status(cudaMemGetInfo(&free_after, &total));
        if (!is_ok(status)) return status;
        // The helper's device bytes (blocked, segment scratch, the tracer's structures and
        // context), measured as the device's free-memory drop over its prepare (not a
        // formula).
        megabytes = free_before > free_after
                        ? static_cast<double>(free_before - free_after) / 1048576.0
                        : 0.0;
        state.traced = true;
      } catch (const std::bad_alloc&) {
        return failure(StatusCode::out_of_memory, "terrain clutter mesh preparation failed");
      }
    }

    // No memory rows (the clutter has no IStagePlanning); the bytes go to the log.
    char message[256];
    std::snprintf(message,
                  sizeof(message),
                  "curf.terrain.clutter: mesh shadows: %zu meshes, %lld triangles, %lld "
                  "candidates, %lld segments per occlude, %.3f MiB device memory drop",
                  state.meshes.size(),
                  static_cast<long long>(triangles),
                  static_cast<long long>(state.candidate_count),
                  static_cast<long long>(max_segments),
                  megabytes);
    curf::log(LogLevel::info, message);
    return success();
  }

  Status MeshShadows::occlude_tile(std::int64_t index,
                                   const clutter::CarrierConstants& constants,
                                   const clutter::RowState* row_states,
                                   std::int32_t rows,
                                   clutter::MeshTile& out,
                                   cudaStream_t stream) noexcept {
    out = {};
    if (!present() || !state_->traced) return success();
    State& state = *state_;
    if (index < 0 || static_cast<std::size_t>(index) + 1 >= state.offsets.size())
      return failure(StatusCode::internal, "terrain clutter mesh tile out of range");
    const auto tile = static_cast<std::size_t>(index);
    const std::int64_t first = state.offsets[tile];
    const auto count = static_cast<std::int32_t>(state.offsets[tile + 1] - first);
    out = {state.candidates, first, count, state.occlusion.blocked()};
    if (count == 0 || rows <= 0) return success();
    clutter::MeshSegments segments{};
    segments.row_states = row_states;
    segments.rows = rows;
    segments.candidates = state.candidates;
    segments.first = first;
    segments.count = count;
    for (int axis = 0; axis < 3; ++axis) segments.anchor_m[axis] = state.anchor_m[axis];
    return state.occlusion.occlude(TileSegments(constants, segments),
                                   static_cast<std::int64_t>(rows) * count,
                                   stream);
  }
}  // namespace curf::terrain
