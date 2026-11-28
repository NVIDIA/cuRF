// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Mesh occlusion where the complex-scene tracer is not built (no OptiX): the mesh check
 * works, every device call reports not_supported (mesh_occlusion.hpp).
 */
#include <curf/simulation/complex_scene/mesh_occlusion.hpp>

namespace curf::complex_scene {
  namespace {
    Status unavailable() noexcept {
      return failure(StatusCode::not_supported,
                     "mesh occlusion needs the complex-scene tracer, which this build lacks (no "
                     "OptiX)");
    }
  }  // namespace

  struct MeshOcclusion::State {};

  bool MeshOcclusion::available() noexcept { return false; }

  MeshOcclusion::MeshOcclusion() noexcept = default;
  MeshOcclusion::~MeshOcclusion() = default;

  // The members keep the signatures of the OptiX build, which uses the instance state.
  // NOLINTBEGIN(readability-convert-member-functions-to-static)
  bool MeshOcclusion::prepared() const noexcept { return false; }
  std::size_t MeshOcclusion::mesh_count() const noexcept { return 0; }
  const std::uint8_t* MeshOcclusion::blocked() const noexcept { return nullptr; }
  void MeshOcclusion::reset() noexcept {}

  Status MeshOcclusion::prepare(std::span<const IRigidMesh* const> /*meshes*/,
                                const OcclusionSettings& /*settings*/) noexcept {
    return unavailable();
  }

  Status MeshOcclusion::pose_frames(Epoch /*epoch*/,
                                    const double* /*times_s*/,
                                    std::int64_t /*frames*/,
                                    cudaStream_t /*stream*/) noexcept {
    return unavailable();
  }

  Status MeshOcclusion::occlude(const SegmentSource& /*source*/,
                                std::int64_t /*count*/,
                                cudaStream_t /*stream*/) noexcept {
    return unavailable();
  }

  Status MeshOcclusion::class_counts(cudaStream_t /*stream*/,
                                     std::uint64_t& masked,
                                     std::uint64_t& shadowed,
                                     std::uint64_t& undetermined) noexcept {
    masked = shadowed = undetermined = 0;
    return success();
  }

  Status MeshOcclusion::frame_errors(cudaStream_t /*stream*/, std::uint64_t& count) noexcept {
    count = 0;
    return success();
  }
  // NOLINTEND(readability-convert-member-functions-to-static)
}  // namespace curf::complex_scene
