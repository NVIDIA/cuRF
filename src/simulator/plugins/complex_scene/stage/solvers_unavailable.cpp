// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Stand-ins for the solver side of the plug-in in builds without the OptiX headers.
 *
 * Only curf.complex_scene.table scatters there: the mesh model, the table mechanism and their
 * carrier writer need no ray tracing (cuRF::complex_scene_mesh). The po, sbr and points
 * mechanisms share the Mechanism class with table (stage/mechanism.cpp) and are refused when
 * created, so nothing here runs; these definitions let that class link. The scene mechanism
 * is registered with the same schema and slots and also refuses at creation, so a pipeline
 * that names any solver type fails while it is built, with a message that says why.
 */
#include <curf/simulator/runtime/factory.hpp>

#include "stage/mechanism.hpp"
#include "stage/mesh_carrier_scene.hpp"
#include "stage/sbr_anchors.hpp"
#include "stage/schemas.hpp"

namespace curf::complex_scene {
  namespace {
    Status unavailable() noexcept {
      return unsupported(
          "complex scene PO, SBR and scene solvers need an SDK built with the OptiX headers");
    }

    constexpr const char* kSceneType = "curf.complex_scene.scene_sbr";
    constexpr ModelSlotInfo kSceneSlots[] = {{"meshes", kMeshInterface, 1, 0, 0, false, true},
                                             {"surface", "IEnvironmentModel", 1, 0, 0, true, false},
                                             {"timeline", "ITimeline", 1, 0, 0},
                                             {"platform", "IKinematics", 1, 0, 0}};

    Status create_scene(void* /*state*/, const Params& /*params*/, IModel*& out) noexcept {
      out = nullptr;
      return unsupported(solvers_unavailable(kSceneType));
    }
  }  // namespace

  // The tracer and the SBR solver hold only their (empty) state.
  struct Tracer::State {};
  Tracer::Tracer() = default;
  Tracer::~Tracer() = default;
  Status Tracer::trace_in_frames(const Ray* /*rays*/,
                                 const std::uint32_t* /*frames*/,
                                 std::size_t /*ray_count*/,
                                 Hit* /*hits*/,
                                 cudaStream_t /*stream*/) {
    return unavailable();
  }
  Status Tracer::occluded_in_frames(const Ray* /*rays*/,
                                    const std::uint32_t* /*frames*/,
                                    std::size_t /*ray_count*/,
                                    std::uint8_t* /*blocked*/,
                                    cudaStream_t /*stream*/) {
    return unavailable();
  }
  Status Tracer::occluded_sets_in_frames(const Ray* /*rays*/,
                                         const std::uint32_t* /*frames*/,
                                         std::size_t /*cell_count*/,
                                         unsigned /*rays_per_set*/,
                                         unsigned /*sets_per_cell*/,
                                         std::uint8_t* /*blocked*/,
                                         cudaStream_t /*stream*/) {
    return unavailable();
  }

  struct SbrSolver::State {};
  SbrSolver::SbrSolver() = default;
  SbrSolver::~SbrSolver() = default;

  // These define members of the real class (stage/mesh_carrier_scene.hpp), so they cannot be
  // static even though the stand-ins read no state.
  // NOLINTBEGIN(readability-convert-member-functions-to-static)
  MeshCarrierScene::~MeshCarrierScene() = default;

  Status MeshCarrierScene::plan(const MeshModel& /*mesh*/,
                                const SolverSettings& /*solver*/,
                                MeshCarrierUse /*use*/) noexcept {
    return unavailable();
  }

  Status MeshCarrierScene::estimate_tracer(const MeshModel& /*mesh*/) noexcept {
    return unavailable();
  }

  Status MeshCarrierScene::prepare(const MeshModel& /*mesh*/,
                                   const SolverSettings& /*solver*/,
                                   std::int32_t /*maximum_rows*/,
                                   const std::vector<SbrGeometry>& /*anchors*/,
                                   double /*anchor_coverage_rad*/) noexcept {
    return unavailable();
  }

  std::int32_t MeshCarrierScene::row_capacity() const noexcept { return 0; }

  ScenePoint MeshCarrierScene::bounding_center(int /*tx_row*/) const noexcept { return {}; }

  Status MeshCarrierScene::compute_poses(const MeshModel& /*mesh*/,
                                         const PulseBlock& /*pulse*/) noexcept {
    return unavailable();
  }

  Status MeshCarrierScene::compute_paths(int /*row_count*/) noexcept { return unavailable(); }

  Status MeshCarrierScene::write(const CarrierArrays& /*arrays*/,
                                 std::size_t /*row_count*/,
                                 const ScenePoint& /*reference_anchor_m*/,
                                 cudaStream_t /*stream*/) noexcept {
    return unavailable();
  }

  // NOLINTEND(readability-convert-member-functions-to-static)

  Status sbr_discovery_anchors(const ITimeline& /*timeline*/,
                               const IKinematics& /*platform*/,
                               const MeshModel& /*mesh*/,
                               std::int64_t /*anchor_count*/,
                               double /*coverage_rad*/,
                               std::vector<SbrGeometry>& /*anchors*/,
                               std::vector<std::int64_t>& /*indices*/,
                               double& /*coverage_out*/) noexcept {
    return unavailable();
  }

  Status write_equivalent_point_rows(const CarrierArrays& /*arrays*/,
                                     const EquivalentPointBatch& /*batch*/,
                                     const ScenePoint& /*reference_anchor_m*/,
                                     std::int32_t /*tx_row*/,
                                     std::size_t /*carrier_count*/,
                                     cudaStream_t /*stream*/) noexcept {
    return unavailable();
  }

  Status register_scene_mechanism(Registry& registry) noexcept {
    return registry.add_model(
        {{kSceneType, "IScatteringMechanism", 1, 1, 0, ReusePolicy::gpu_complete},
         &scene_sbr_schema(),
         {nullptr, &create_scene, delete_model},
         {},
         kSceneSlots,
         4});
  }
}  // namespace curf::complex_scene
