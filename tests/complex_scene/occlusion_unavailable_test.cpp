// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The mesh occlusion stub, linked against
// curf_complex_scene_occlusion_unavailable in the OptiX build: available() is false, the mesh
// check works, and every device call reports not_supported naming OptiX. Registered as
// complex_scene.occlusion.unavailable.

#include <cstring>

#include "occlusion_support.hpp"

int main() {
  using namespace occlusion_test;
  using curf::StatusCode;
  Checks check("unavailable");
  check.expect(!cs::MeshOcclusion::available(), "available() is true");

  TestMesh b = box(), t = tetra();
  const TestMesh o = open_box(), bare_mesh = bare(), none = empty();
  const auto same = [](const cs::MeshCheck& a, cs::MeshDefect defect, std::int64_t count) {
    return a.defect == defect && a.count == count;
  };
  check.expect(same(cs::MeshOcclusion::check_mesh(b), cs::MeshDefect::none, 0), "box");
  check.expect(same(cs::MeshOcclusion::check_mesh(t), cs::MeshDefect::none, 0), "tetra");
  check.expect(same(cs::MeshOcclusion::check_mesh(o), cs::MeshDefect::open_edges, 3), "open");
  check.expect(same(cs::MeshOcclusion::check_mesh(bare_mesh), cs::MeshDefect::no_triangles, 0),
               "bare");
  check.expect(same(cs::MeshOcclusion::check_mesh(none), cs::MeshDefect::no_triangles, 0),
               "no vertices");

  const auto names_optix = [](curf::Status status) {
    return status.message != nullptr && std::strstr(status.message, "OptiX") != nullptr;
  };
  pose_box(b);
  pose_tetra(t);
  const std::vector<const curf::IRigidMesh*> meshes{&b, &t};
  cs::MeshOcclusion occlusion;
  const curf::Status prepared = occlusion.prepare(meshes, cs::OcclusionSettings{});
  check.status(prepared, StatusCode::not_supported, "prepare");
  check.expect(names_optix(prepared), "prepare: message names OptiX");
  check.expect(!occlusion.prepared() && occlusion.mesh_count() == 0, "prepared()");
  const curf::Status posed = occlusion.pose_frames({kEpochNs}, kTimes, 2, nullptr);
  check.status(posed, StatusCode::not_supported, "pose_frames");
  check.expect(names_optix(posed), "pose_frames: message names OptiX");

  // The source is never called, so it needs no device data.
  class NoSegments final : public cs::SegmentSource {
   public:
    curf::Status fill(std::int64_t,
                      std::int64_t,
                      cs::SegmentRay*,
                      std::uint32_t*,
                      cudaStream_t) const noexcept override {
      return curf::failure(StatusCode::internal, "unexpected fill");
    }
  };
  const curf::Status occluded = occlusion.occlude(NoSegments{}, 1, nullptr);
  check.status(occluded, StatusCode::not_supported, "occlude");
  check.expect(names_optix(occluded), "occlude: message names OptiX");
  check.expect(occlusion.blocked() == nullptr, "blocked()");

  std::uint64_t masked = 1, shadowed = 1, undetermined = 1;
  check.ok(occlusion.class_counts(nullptr, masked, shadowed, undetermined), "class_counts");
  check.expect(masked == 0 && shadowed == 0 && undetermined == 0, "class_counts: zeros");
  occlusion.reset();
  occlusion.reset();
  check.expect(!occlusion.prepared(), "reset");
  return check.finish();
}
