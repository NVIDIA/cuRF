// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Mesh occlusion with the scene tracer (mesh_occlusion.hpp).
 */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <curf/simulation/complex_scene/mesh_occlusion.hpp>
#include <curf_internal/device_buffer.hpp>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

#include "trace/mesh_crossings.hpp"
#include "trace/mesh_frame_check.hpp"
#include "trace/mesh_parts.hpp"
#include "trace/scene_tracer.hpp"

namespace curf::complex_scene {
  namespace {
    static_assert(std::is_standard_layout_v<SegmentRay> && sizeof(SegmentRay) == sizeof(Ray));
    static_assert(offsetof(SegmentRay, origin_m) == offsetof(Ray, origin_m));
    static_assert(offsetof(SegmentRay, direction) == offsetof(Ray, direction));
    static_assert(offsetof(SegmentRay, max_distance_m) == offsetof(Ray, max_distance_m));
    static_assert(std::is_standard_layout_v<SegmentHit> && sizeof(SegmentHit) == sizeof(Hit));
    static_assert(offsetof(SegmentHit, distance_m) == offsetof(Hit, distance_m));
    static_assert(offsetof(SegmentHit, triangle) == offsetof(Hit, triangle));

    struct FreeHost {
      void operator()(double* data) const noexcept { cudaFreeHost(data); }
    };
    using PinnedRotations = std::unique_ptr<double, FreeHost>;

    template <typename T>
    Status upload(internal::DeviceBuffer& buffer,
                  const std::vector<T>& values,
                  cudaStream_t stream) {
      Status status = buffer.reserve(std::max<std::size_t>(values.size(), 1) * sizeof(T));
      if (is_ok(status) && !values.empty())
        status = cuda_status(cudaMemcpyAsync(buffer.data(),
                                             values.data(),
                                             values.size() * sizeof(T),
                                             cudaMemcpyHostToDevice,
                                             stream));
      return status;
    }
  }  // namespace

  struct MeshOcclusion::State {
    std::vector<const IRigidMesh*> meshes;
    SceneTracer tracer;
    OcclusionSettings settings;
    std::vector<std::vector<RigidPose>> poses;  // [mesh][frame]
    std::vector<InstancePose> frame_poses;      // [frame][mesh], in frame coordinates
    internal::DeviceBuffer blocked, rays, frames;
    // count_classes only: the part tables, the frames' rotations (staged in pinned host
    // memory), the rays' crossing state and the counts.
    internal::DeviceBuffer part_of, touching, neighbors, normals, mesh_of, rotations;
    PinnedRotations staged;
    internal::DeviceBuffer hits, states, odd_counts, odd_parts, counts;
    internal::DeviceBuffer frame_errors;  // check_frames only: one counter
    std::int64_t posed = 0;               // frames of the last pose_frames
    bool stage_pending = false;  // the rotations copy and the counts clear wait for an occlude
    bool counted = false;        // the occlude calls since the last pose_frames queued counts
    bool unread = false;         // counts queued that class_counts has not read

    Status prepare_classes(std::size_t chunk);
    Status prepare_frame_check();
  };

  // The frame-error counter, cleared, at prepare.
  Status MeshOcclusion::State::prepare_frame_check() {
    Status status = frame_errors.reserve(sizeof(unsigned long long));
    if (!is_ok(status)) return status;
    cudaStream_t stream = nullptr;
    status = cuda_status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (!is_ok(status)) return status;
    status =
        cuda_status(cudaMemsetAsync(frame_errors.data(), 0, sizeof(unsigned long long), stream));
    const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
    const Status destroyed = cuda_status(cudaStreamDestroy(stream));
    if (is_ok(status)) status = synchronized;
    if (is_ok(status)) status = destroyed;
    return status;
  }

  // The masked and shadowed split's tables and buffers, at prepare.
  Status MeshOcclusion::State::prepare_classes(std::size_t chunk) {
    MeshPartTables tables;
    for (std::size_t mesh = 0; mesh < meshes.size(); ++mesh) {
      const IRigidMesh& source = *meshes[mesh];
      // The tracer numbers triangles the same way: mesh by mesh, in order.
      if (tracer.face_offset(mesh) != tables.part_of.size())
        return failure(StatusCode::internal, "mesh occlusion: triangle numbering differs");
      append_mesh_parts(source.mesh_vertices_m(),
                        source.mesh_vertex_count(),
                        source.mesh_triangles(),
                        source.mesh_triangle_count(),
                        static_cast<std::uint32_t>(mesh),
                        tables);
    }
    const std::size_t rotation_count = 9 * frame_poses.size();
    void* pinned = nullptr;
    Status status = cuda_status(cudaMallocHost(&pinned, rotation_count * sizeof(double)));
    if (!is_ok(status)) return status;
    staged.reset(static_cast<double*>(pinned));
    // A private stream for the uploads, waited for here.
    cudaStream_t stream = nullptr;
    status = cuda_status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (!is_ok(status)) return status;
    status = upload(part_of, tables.part_of, stream);
    if (is_ok(status)) status = upload(touching, tables.touching, stream);
    if (is_ok(status)) status = upload(neighbors, tables.neighbors, stream);
    if (is_ok(status)) status = upload(normals, tables.normals, stream);
    if (is_ok(status)) status = upload(mesh_of, tables.mesh_of, stream);
    if (is_ok(status)) status = rotations.reserve(rotation_count * sizeof(double));
    if (is_ok(status)) status = hits.reserve(chunk * sizeof(SegmentHit));
    if (is_ok(status)) status = states.reserve(chunk);
    if (is_ok(status)) status = odd_counts.reserve(chunk);
    if (is_ok(status)) status = odd_parts.reserve(chunk * kOddPartSlots * sizeof(std::uint32_t));
    if (is_ok(status)) status = counts.reserve(3 * sizeof(unsigned long long));
    if (is_ok(status))
      status =
          cuda_status(cudaMemsetAsync(counts.data(), 0, 3 * sizeof(unsigned long long), stream));
    const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
    const Status destroyed = cuda_status(cudaStreamDestroy(stream));
    if (is_ok(status)) status = synchronized;
    if (is_ok(status)) status = destroyed;
    return status;
  }

  bool MeshOcclusion::available() noexcept { return true; }

  MeshOcclusion::MeshOcclusion() noexcept = default;
  MeshOcclusion::~MeshOcclusion() = default;

  bool MeshOcclusion::prepared() const noexcept { return state_ != nullptr; }

  std::size_t MeshOcclusion::mesh_count() const noexcept {
    return state_ ? state_->meshes.size() : 0;
  }

  const std::uint8_t* MeshOcclusion::blocked() const noexcept {
    return state_ ? static_cast<const std::uint8_t*>(state_->blocked.data()) : nullptr;
  }

  void MeshOcclusion::reset() noexcept { state_.reset(); }

  Status MeshOcclusion::prepare(std::span<const IRigidMesh* const> meshes,
                                const OcclusionSettings& settings) noexcept {
    if (state_ != nullptr) return invalid("mesh occlusion: already prepared (reset first)");
    if (meshes.empty()) return invalid("mesh occlusion: no meshes");
    if (meshes.size() > std::numeric_limits<std::uint32_t>::max())
      return invalid("mesh occlusion: too many meshes");
    for (const IRigidMesh* mesh : meshes) {
      if (mesh == nullptr) return invalid("mesh occlusion: a mesh is null");
      if (check_mesh(*mesh).defect != MeshDefect::none)
        return invalid("mesh occlusion: a mesh has no triangles or is not closed");
    }
    for (const double value : settings.anchor_m)
      if (!std::isfinite(value)) return invalid("mesh occlusion: the anchor is not finite");
    if (settings.max_frames < 1 || settings.max_segments < 1 || settings.chunk_segments < 1)
      return invalid("mesh occlusion: max_frames, max_segments and chunk_segments must be >= 1");
    if (settings.max_frames > std::numeric_limits<std::uint32_t>::max())
      return invalid("mesh occlusion: max_frames exceeds the tracer's frame count");
    // Every frame holds one instance per mesh, numbered in 32 bits.
    if (static_cast<std::uint64_t>(settings.max_frames) * meshes.size() >
        std::numeric_limits<std::uint32_t>::max())
      return invalid("mesh occlusion: max_frames x meshes exceeds the tracer's instance count");
    try {
      auto state = std::make_unique<State>();
      state->meshes.assign(meshes.begin(), meshes.end());
      state->settings = settings;
      std::vector<TriangleMesh> copies(meshes.size());
      std::vector<const TriangleMesh*> geometry;
      for (std::size_t index = 0; index < meshes.size(); ++index) {
        const IRigidMesh& source = *meshes[index];
        TriangleMesh& copy = copies[index];
        const double* vertices = source.mesh_vertices_m();
        const std::uint32_t* triangles = source.mesh_triangles();
        copy.vertices_m.resize(static_cast<std::size_t>(source.mesh_vertex_count()));
        for (std::size_t vertex = 0; vertex < copy.vertices_m.size(); ++vertex)
          copy.vertices_m[vertex] = {vertices[3 * vertex],
                                     vertices[3 * vertex + 1],
                                     vertices[3 * vertex + 2]};
        copy.triangles.resize(static_cast<std::size_t>(source.mesh_triangle_count()));
        for (std::size_t triangle = 0; triangle < copy.triangles.size(); ++triangle)
          copy.triangles[triangle] = {triangles[3 * triangle],
                                      triangles[3 * triangle + 1],
                                      triangles[3 * triangle + 2]};
        geometry.push_back(&copy);
      }
      Status status =
          state->tracer.build(geometry, static_cast<std::uint32_t>(settings.max_frames), 0);
      if (!is_ok(status)) return status;

      const auto frames = static_cast<std::size_t>(settings.max_frames);
      state->poses = std::vector<std::vector<RigidPose>>(meshes.size());
      for (std::vector<RigidPose>& poses : state->poses) poses.resize(frames);
      state->frame_poses = std::vector<InstancePose>(frames * meshes.size());

      const auto segments = static_cast<std::size_t>(settings.max_segments);
      const std::size_t chunk =
          std::min(segments, static_cast<std::size_t>(settings.chunk_segments));
      status = state->blocked.reserve(segments);
      if (is_ok(status)) status = state->rays.reserve(chunk * sizeof(SegmentRay));
      if (is_ok(status)) status = state->frames.reserve(chunk * sizeof(std::uint32_t));
      if (is_ok(status) && settings.count_classes) status = state->prepare_classes(chunk);
      if (is_ok(status) && settings.check_frames) status = state->prepare_frame_check();
      if (!is_ok(status)) return status;
      state_ = std::move(state);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "mesh occlusion: host allocation failed");
    }
  }

  Status MeshOcclusion::pose_frames(Epoch epoch,
                                    const double* times_s,
                                    std::int64_t frames,
                                    cudaStream_t stream) noexcept {
    if (state_ == nullptr) return invalid("mesh occlusion: pose_frames before prepare");
    State& state = *state_;
    if (frames < 0) return invalid("mesh occlusion: negative frame count");
    if (frames > 0 && times_s == nullptr) return invalid("mesh occlusion: no pose times");
    // The rotations of the last counted frames may still be read from the pinned stage until
    // class_counts has waited for them.
    if (state.settings.count_classes && state.unread)
      return invalid("mesh occlusion: read class_counts before the next pose_frames");
    if (frames > state.settings.max_frames)
      return failure(StatusCode::work_limit, "mesh occlusion: more frames than max_frames");
    if (state.settings.check_frames) {
      const Status cleared = cuda_status(
          cudaMemsetAsync(state.frame_errors.data(), 0, sizeof(unsigned long long), stream));
      if (!is_ok(cleared)) return cleared;
    }
    state.posed = 0;
    state.stage_pending = false;
    state.counted = false;
    if (frames == 0) return success();
    const auto count = static_cast<std::size_t>(frames);
    const std::size_t mesh_count = state.meshes.size();

    // Each mesh at each frame's time, in frame coordinates (the scene minus the anchor).
    for (std::size_t mesh = 0; mesh < mesh_count; ++mesh) {
      const Status status =
          state.meshes[mesh]->mesh_poses(epoch, times_s, frames, state.poses[mesh].data());
      if (!is_ok(status)) return status;
      for (std::size_t frame = 0; frame < count; ++frame) {
        const RigidPose& pose = state.poses[mesh][frame];
        InstancePose& placed = state.frame_poses[frame * mesh_count + mesh];
        for (int i = 0; i < 3; ++i) {
          placed.origin_m[i] = pose.origin_m[i] - state.settings.anchor_m[i];
          for (int j = 0; j < 3; ++j) placed.rotation[i][j] = pose.rotation[i][j];
        }
      }
    }
    const Status status = state.tracer.set_frames(state.frame_poses.data(),
                                                  static_cast<std::uint32_t>(count),
                                                  {},
                                                  stream);
    if (!is_ok(status)) return status;
    state.posed = frames;
    state.stage_pending = state.settings.count_classes;
    return success();
  }

  Status MeshOcclusion::occlude(const SegmentSource& source,
                                std::int64_t count,
                                cudaStream_t stream) noexcept {
    if (state_ == nullptr || state_->posed == 0)
      return invalid("mesh occlusion: occlude before pose_frames");
    State& state = *state_;
    if (count < 0) return invalid("mesh occlusion: negative segment count");
    if (count > state.settings.max_segments)
      return failure(StatusCode::work_limit, "mesh occlusion: more segments than max_segments");
    const std::int64_t chunk = state.settings.chunk_segments;
    auto* rays = static_cast<SegmentRay*>(state.rays.data());
    auto* frames = static_cast<std::uint32_t*>(state.frames.data());
    auto* blocked = static_cast<std::uint8_t*>(state.blocked.data());

    // Blocked: the segment meets a mesh. With check_frames, the fill's frame indices are counted
    // against the posed frames first.
    auto* frame_errors = static_cast<unsigned long long*>(state.frame_errors.data());
    Status status = success();
    for (std::int64_t first = 0; is_ok(status) && first < count; first += chunk) {
      const std::int64_t part = std::min(chunk, count - first);
      status = source.fill(first, part, rays, frames, stream);
      if (is_ok(status) && state.settings.check_frames)
        status = launch_count_frame_errors(part,
                                           frames,
                                           static_cast<std::uint32_t>(state.posed),
                                           frame_errors,
                                           stream);
      if (is_ok(status))
        status = state.tracer.occluded_in_frames(reinterpret_cast<const Ray*>(rays),
                                                 frames,
                                                 static_cast<std::size_t>(part),
                                                 blocked + first,
                                                 stream);
    }
    if (!state.settings.count_classes) return status;
    if (!is_ok(status)) {
      state.counted = false;
      return status;
    }

    // With classes: the parts crossed along the same segments, for masked against shadowed.
    // The first call after pose_frames copies the frames' rotations through the pinned stage,
    // which the previous copy has left (class_counts waited for it), and clears the counts.
    const std::size_t mesh_count = state.meshes.size();
    if (state.stage_pending) {
      state.stage_pending = false;
      const std::size_t frame_count = static_cast<std::size_t>(state.posed) * mesh_count;
      double* staged = state.staged.get();
      for (std::size_t frame = 0; frame < frame_count; ++frame)
        for (std::size_t i = 0; i < 3; ++i)
          for (std::size_t j = 0; j < 3; ++j)
            staged[9 * frame + 3 * i + j] = state.frame_poses[frame].rotation[i][j];
      state.unread = true;
      status = cuda_status(cudaMemcpyAsync(state.rotations.data(),
                                           staged,
                                           9 * frame_count * sizeof(double),
                                           cudaMemcpyHostToDevice,
                                           stream));
      if (is_ok(status))
        status = cuda_status(
            cudaMemsetAsync(state.counts.data(), 0, 3 * sizeof(unsigned long long), stream));
    }
    const PartTables tables{static_cast<const std::uint32_t*>(state.part_of.data()),
                            static_cast<const std::uint8_t*>(state.touching.data()),
                            static_cast<const std::int32_t*>(state.neighbors.data()),
                            static_cast<const double*>(state.normals.data()),
                            static_cast<const std::uint32_t*>(state.mesh_of.data()),
                            static_cast<const double*>(state.rotations.data()),
                            static_cast<std::uint32_t>(mesh_count)};
    auto* hits = static_cast<SegmentHit*>(state.hits.data());
    auto* states = static_cast<std::uint8_t*>(state.states.data());
    auto* odd_counts = static_cast<std::uint8_t*>(state.odd_counts.data());
    auto* odd_parts = static_cast<std::uint32_t*>(state.odd_parts.data());
    auto* counts = static_cast<unsigned long long*>(state.counts.data());
    for (std::int64_t first = 0; is_ok(status) && first < count; first += chunk) {
      const std::int64_t part = std::min(chunk, count - first);
      status = source.fill(first, part, rays, frames, stream);
      if (is_ok(status)) status = launch_reset_crossings(part, states, odd_counts, stream);
      for (int round = 0; is_ok(status) && round < kCrossingRounds; ++round) {
        status = state.tracer.trace_in_frames(reinterpret_cast<const Ray*>(rays),
                                              frames,
                                              static_cast<std::size_t>(part),
                                              reinterpret_cast<Hit*>(hits),
                                              stream);
        if (is_ok(status))
          status = launch_advance_crossings(part,
                                            hits,
                                            frames,
                                            tables,
                                            rays,
                                            states,
                                            odd_counts,
                                            odd_parts,
                                            stream);
      }
      if (is_ok(status))
        status = launch_tally_classes(part, blocked + first, states, odd_counts, counts, stream);
    }
    state.unread = true;
    state.counted = is_ok(status);
    return status;
  }

  Status MeshOcclusion::class_counts(cudaStream_t stream,
                                     std::uint64_t& masked,
                                     std::uint64_t& shadowed,
                                     std::uint64_t& undetermined) noexcept {
    masked = shadowed = undetermined = 0;
    if (state_ == nullptr || !state_->settings.count_classes) return success();
    State& state = *state_;
    if (!state.counted && !state.unread) return success();
    unsigned long long host[3] = {0, 0, 0};
    Status status = cuda_status(
        cudaMemcpyAsync(host, state.counts.data(), sizeof(host), cudaMemcpyDeviceToHost, stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    if (!is_ok(status)) return status;
    state.unread = false;
    if (state.counted) {
      masked = host[0];
      shadowed = host[1];
      undetermined = host[2];
    }
    return status;
  }

  Status MeshOcclusion::frame_errors(cudaStream_t stream, std::uint64_t& count) noexcept {
    count = 0;
    if (state_ == nullptr || !state_->settings.check_frames) return success();
    unsigned long long host = 0;
    Status status = cuda_status(cudaMemcpyAsync(&host,
                                                state_->frame_errors.data(),
                                                sizeof(host),
                                                cudaMemcpyDeviceToHost,
                                                stream));
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    if (is_ok(status)) count = host;
    return status;
  }
}  // namespace curf::complex_scene
