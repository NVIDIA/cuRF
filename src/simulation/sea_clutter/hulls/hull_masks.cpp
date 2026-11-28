// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The clutter's hulls with the complex-scene mesh occlusion (hull_masks.hpp).
 */
#include "hulls/hull_masks.hpp"

#include <cstdio>
#include <curf/core/diagnostics.hpp>
#include <new>
#include <vector>

#include "hulls/hull_kernels.hpp"

namespace curf::sea_clutter {
  namespace {
    namespace cs = curf::complex_scene;

    // The segment rays of at most this many patch-rows are traced at once.
    constexpr std::int64_t kRayChunk = std::int64_t{1} << 21;

    // Logs "sea clutter hull mesh id <id>: <detail>" (detail may hold one %lld for count).
    Status refuse(const IRigidMesh& hull,
                  const char* detail,
                  long long count,
                  const char* message) noexcept {
      char text[192];
      std::snprintf(text, sizeof(text), detail, count);
      char line[256];
      std::snprintf(line,
                    sizeof(line),
                    "sea clutter hull mesh id %lld: %s",
                    static_cast<long long>(hull.mesh_label()),
                    text);
      curf::log(LogLevel::error, line);
      return invalid(message);
    }

    // A block's patch-row segments, written by the segment-ray kernel.
    class HullSegments final : public cs::SegmentSource {
     public:
      explicit HullSegments(const SegmentInputs& inputs) noexcept : inputs_(inputs) {}
      Status fill(std::int64_t first,
                  std::int64_t count,
                  cs::SegmentRay* rays,
                  std::uint32_t* frames,
                  cudaStream_t stream) const noexcept override {
        return launch_segment_rays(inputs_, first, count, rays, frames, stream);
      }

     private:
      SegmentInputs inputs_;
    };
  }  // namespace

  struct HullMasks::State {
    std::vector<const IRigidMesh*> hulls;
    cs::MeshOcclusion occlusion;
    std::int64_t max_rows = 0;
    std::int64_t patches = 0;
    double anchor_m[3] = {0.0, 0.0, 0.0};
  };

  HullMasks::HullMasks() noexcept = default;
  HullMasks::~HullMasks() = default;

  bool HullMasks::present() const noexcept { return state_ != nullptr && !state_->hulls.empty(); }

  std::size_t HullMasks::count() const noexcept { return state_ ? state_->hulls.size() : 0; }

  const std::uint8_t* HullMasks::hidden() const noexcept {
    return state_ ? state_->occlusion.blocked() : nullptr;
  }

  Status HullMasks::bind(const ModelBindings& bindings, std::uint32_t slot) noexcept {
    const std::size_t bound = bindings.size(slot);
    if (bound == 0) return success();
    if (!cs::MeshOcclusion::available())
      return failure(StatusCode::not_supported,
                     "sea clutter hulls need the complex-scene tracer, which this build lacks "
                     "(no OptiX)");
    try {
      state_ = std::make_unique<State>();
      for (std::size_t index = 0; index < bound; ++index) {
        const auto* hull = dynamic_cast<const IRigidMesh*>(bindings.at(slot, index));
        if (hull == nullptr)
          return invalid("sea clutter hulls must be curf.complex_scene.mesh models");
        const cs::MeshCheck check = cs::MeshOcclusion::check_mesh(*hull);
        if (check.defect == cs::MeshDefect::no_triangles)
          return refuse(*hull,
                        "no triangles",
                        0,
                        "sea clutter hulls must be meshes with triangles, not target lists");
        if (check.defect == cs::MeshDefect::open_edges)
          return refuse(*hull,
                        "%lld open edges (used by one face only)",
                        static_cast<long long>(check.count),
                        "sea clutter hulls must be closed: a hull mesh has open edges, so it is "
                        "not closed");
        state_->hulls.push_back(hull);
      }
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "sea clutter hull binding allocation failed");
    }
  }

  Status HullMasks::prepare(const IEnvironmentModel* sea,
                            std::int64_t max_rows,
                            std::int64_t patches,
                            const double (&anchor_m)[3],
                            bool count_classes) noexcept {
    if (!present()) return success();
    State& state = *state_;
    // One sea. A hull moved by a sea (seakeeping) must move on the clutter's; a layer
    // over a sea (a wake) counts as its root sea.
    const IEnvironmentModel* root_sea = root_environment(sea);
    for (const IRigidMesh* hull : state.hulls) {
      const auto* source = dynamic_cast<const IEnvironmentSource*>(hull->mesh_kinematics());
      if (source != nullptr && source->environment() != nullptr &&
          (root_sea == nullptr || root_environment(source->environment()) != root_sea))
        return refuse(*hull,
                      "its kinematics move it on another sea",
                      0,
                      "sea clutter: a hull's seakeeping sea differs from the clutter's sea; bind "
                      "one sea to both");
    }
    // One frame per TX row of a block, one segment per patch-row.
    cs::OcclusionSettings settings;
    for (int axis = 0; axis < 3; ++axis) settings.anchor_m[axis] = anchor_m[axis];
    settings.max_frames = max_rows;
    settings.max_segments = max_rows * patches;
    settings.chunk_segments = kRayChunk;
    settings.count_classes = count_classes;
    const Status status = state.occlusion.prepare(state.hulls, settings);
    if (!is_ok(status)) return status;
    state.max_rows = max_rows;
    state.patches = patches;
    for (int axis = 0; axis < 3; ++axis) state.anchor_m[axis] = anchor_m[axis];
    return success();
  }

  void HullMasks::reset() noexcept { state_.reset(); }

  Status HullMasks::classify(const HullBlock& block, cudaStream_t stream) noexcept {
    if (!present()) return success();
    State& state = *state_;
    // A block without rows only empties the counts.
    if (block.rows <= 0) return state.occlusion.pose_frames(block.epoch, nullptr, 0, stream);
    if (block.rows > state.max_rows)
      return failure(StatusCode::work_limit, "sea clutter block has more TX rows than its hulls");

    // Each hull at each row's TX time (host), one frame per row.
    Status status = state.occlusion.pose_frames(block.epoch, block.tx_time_s, block.rows, stream);
    if (!is_ok(status)) return status;

    // Hidden: the segment meets a hull.
    SegmentInputs inputs{};
    inputs.grid = block.grid;
    for (int axis = 0; axis < 3; ++axis) inputs.anchor_m[axis] = state.anchor_m[axis];
    inputs.fields = block.fields;
    inputs.block_anchor = block.block_anchor;
    inputs.tx_position = block.tx_position;
    inputs.columns = block.columns;
    return state.occlusion.occlude(HullSegments(inputs), block.rows * state.patches, stream);
  }

  Status HullMasks::class_counts(cudaStream_t stream,
                                 std::uint64_t& masked,
                                 std::uint64_t& shadowed,
                                 std::uint64_t& undetermined) noexcept {
    masked = shadowed = undetermined = 0;
    if (!present()) return success();
    return state_->occlusion.class_counts(stream, masked, shadowed, undetermined);
  }
}  // namespace curf::sea_clutter
