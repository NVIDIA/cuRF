// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Occlusion of segments by closed rigid meshes posed per frame, with the complex-scene
 * tracer: the one public header of cuRF::complex_scene_trace, for
 * consumers in other plugins (sea clutter's hulls). It names only standard, CUDA runtime, core
 * and contracts types. Without OptiX the library is a stub that reports not_supported.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>
#include <curf/simulation/interfaces.hpp>
#include <memory>
#include <span>

namespace curf::complex_scene {
  /**
   * The interface id under which curf.complex_scene.mesh registers; consumers' mesh slots
   * name it and read the model as IRigidMesh.
   */
  inline constexpr const char* kRigidMeshInterface = "IComplexSceneMesh";

  /**
   * A segment as a ray in frame coordinates (the scene frame minus the anchor, m): from
   * origin_m along the unit direction to max_distance_m. Preconditions, not checked on the
   * device: finite origin, |direction| within 1e-6 of 1, finite max_distance_m > 0. A segment of
   * zero length is written as a ray of kEmptySegment_m along +z; it meets nothing. Same layout
   * as the tracer's Ray.
   */
  struct SegmentRay {
    double origin_m[3];
    double direction[3];
    double max_distance_m;
  };
  /** Length in meters of the ray that stands for a zero-length segment. */
  inline constexpr double kEmptySegment_m = 1e-12;

  /** Why check_mesh refuses a mesh: no vertices or triangles, or open edges. */
  enum class MeshDefect : std::uint8_t { none, no_triangles, open_edges };
  /** Result of check_mesh. count: the open-edge count for open_edges, else 0. */
  struct MeshCheck {
    MeshDefect defect = MeshDefect::none;
    std::int64_t count = 0;
  };

  /**
   * The consumer's segments of one occlude call. fill writes segments [first, first + count)
   * into rays[0, count) and their frame indices (< the frames last posed) into frames[0, count),
   * queued on stream, into MeshOcclusion's scratch. occlude calls it once per chunk in order,
   * and with count_classes a second time per chunk in a second pass, so it must write the same
   * values every time. No allocation, host copy or synchronization.
   */
  class SegmentSource {
   public:
    /** Queue the writes of segments [first, first + count) on stream; see the class. */
    virtual Status fill(std::int64_t first,
                        std::int64_t count,
                        SegmentRay* rays,
                        std::uint32_t* frames,
                        cudaStream_t stream) const noexcept = 0;

   protected:
    ~SegmentSource() = default;
  };

  /** Frame anchor, capacities and optional counters fixed by MeshOcclusion::prepare. */
  struct OcclusionSettings {
    double anchor_m[3] = {0.0, 0.0, 0.0};                 ///< frames: scene frame minus this
    std::int64_t max_frames = 1;                          ///< per pose_frames, >= 1
    std::int64_t max_segments = 1;                        ///< per occlude, >= 1
    std::int64_t chunk_segments = std::int64_t{1} << 21;  ///< traced at once, >= 1
    bool count_classes = false;                           ///< masked/shadowed split
    bool check_frames = false;  ///< count fill frame indices >= the posed count
  };

  /**
   * Occlusion of segments by closed rigid meshes, posed per frame. A segment is blocked when it
   * meets a mesh of its frame (a hit at 0 < t <= max_distance_m). A point inside a closed mesh
   * always meets it on the way out. With count_classes, the crossings along each segment are
   * counted per connected closed part: an odd part holds the start (masked), none means
   * shadowed, and a crossing that cannot be counted reliably makes it undetermined.
   * Not thread-safe; one stream at a time.
   */
  class MeshOcclusion {
   public:
    /** False in the stub built without OptiX, where every query returns not_supported. */
    static bool available() noexcept;
    /**
     * Host-only closedness check, in every build: no_triangles without vertices or
     * triangles, open_edges with the mesh's open-edge count, else none.
     */
    static MeshCheck check_mesh(const IRigidMesh& mesh) noexcept;

    /** An unprepared object; no CUDA work. */
    MeshOcclusion() noexcept;
    /** Frees everything, as reset() does; the queued work must have finished. */
    ~MeshOcclusion();
    MeshOcclusion(const MeshOcclusion&) = delete;
    MeshOcclusion& operator=(const MeshOcclusion&) = delete;

    /**
     * Once, on the current CUDA device. Copies the meshes (in order; triangle ids continue
     * mesh by mesh), builds the tracer for max_frames frames, and allocates every buffer:
     * blocked [max_segments], segment scratch [min(max_segments, chunk_segments)] and, with
     * count_classes, the part tables, the pinned rotation stage and the crossing scratch.
     * Synchronous; nothing is allocated after it. The meshes outlive this object.
     * invalid_argument: an empty span, a null mesh, a mesh check_mesh refuses, a nonfinite
     * anchor or a count < 1, max_frames x meshes above 2^32 - 1 (the tracer's instance
     * count), or a second prepare without reset. out_of_memory, or the tracer's status.
     * not_supported in the stub.
     */
    Status prepare(std::span<const IRigidMesh* const> meshes,
                   const OcclusionSettings& settings) noexcept;
    /** True after a successful prepare and before reset. */
    bool prepared() const noexcept;
    /** Number of prepared meshes; 0 before prepare. */
    std::size_t mesh_count() const noexcept;

    /**
     * Frame f holds mesh m at mesh_poses(epoch, times_s)[f]: one host call per mesh, the
     * origin minus anchor_m in double, the rotation copied. The frames replace the previous
     * ones for the queries queued after this call; queue it after the queries that read
     * the old frames. Queues the structure builds on stream; waits only for the previous
     * pose upload. With count_classes, clears the counts and stages the rotations. With
     * check_frames, queues the clearing of the frame errors (every frame count, 0 included).
     * frames = 0 queues no structure build and empties the counts. invalid_argument before
     * prepare, for frames < 0,
     * for null times with frames > 0, or (count_classes) when the last counts were not read.
     * work_limit for frames > max_frames. A mesh_poses failure passes through.
     */
    Status pose_frames(Epoch epoch,
                       const double* times_s,
                       std::int64_t frames,
                       cudaStream_t stream) noexcept;

    /**
     * Queues on stream, chunk by chunk, source.fill and then the occlusion query:
     * blocked()[i] = 1 for a blocked segment i, else 0, for i in [0, count). With
     * count_classes, a second pass over the same chunks adds their classes to the counts.
     * invalid_argument before a pose_frames with frames > 0, or for count < 0. work_limit for
     * count > max_segments. A fill or tracer failure stops the call and passes through. With
     * check_frames, each chunk's frame indices are checked after its fill (one more kernel).
     */
    Status occlude(const SegmentSource& source, std::int64_t count, cudaStream_t stream) noexcept;

    /**
     * Device [max_segments]: the last occlude's results once its stream work completes; null
     * before prepare. Owned by this object until reset.
     */
    const std::uint8_t* blocked() const noexcept;

    /**
     * With count_classes: masked, shadowed and undetermined segments among the blocked ones,
     * since the last pose_frames, accumulated over occlude calls (blocked = their sum). Zeros
     * without count_classes or without such a call. Waits for stream.
     */
    Status class_counts(cudaStream_t stream,
                        std::uint64_t& masked,
                        std::uint64_t& shadowed,
                        std::uint64_t& undetermined) noexcept;

    /**
     * With check_frames: the segments whose fill frame index is not below the frame count of
     * the last pose_frames, since that call, accumulated over occlude calls (their results are
     * unspecified). 0 without check_frames or before prepare. Waits for stream.
     */
    Status frame_errors(cudaStream_t stream, std::uint64_t& count) noexcept;

    /** Frees everything and returns to the unprepared state; queued work must have finished. */
    void reset() noexcept;

   private:
    struct State;
    std::unique_ptr<State> state_;
  };
}  // namespace curf::complex_scene
