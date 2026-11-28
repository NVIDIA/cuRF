// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The hulls of curf.sea_clutter.ocean: the mesh models bound through
 * the optional repeated slot `hulls`, traced with the complex-scene mesh occlusion
 * (<curf/simulation/complex_scene/mesh_occlusion.hpp>), and per patch and TX row whether the
 * patch is hidden. A patch-row is hidden when the segment from its test point (its displaced
 * surface point at the TX time, where its specular carrier sits) to the row's TX position meets a
 * hull posed at the TX time. A point inside a closed hull always meets one on the way out, so this
 * one occlusion test covers masking and shadowing. With class counts on (diagnostics), the
 * crossings along the same segment are counted per connected closed part: a part crossed
 * an odd number of times holds the point (masked), none means shadowed, and a crossing that
 * cannot be counted reliably makes the patch-row undetermined. hidden = masked + shadowed +
 * undetermined.
 *
 * Without OptiX the mesh occlusion is a stub, and binding a hull is refused.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/contracts/data.hpp>
#include <curf/core/status.hpp>
#include <curf/simulation/complex_scene/mesh_occlusion.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulation/model_bindings.hpp>
#include <memory>

#include "mechanism/patch_kernels.hpp"

namespace curf::sea_clutter {
  // The interface id of curf.complex_scene.mesh, the only model the `hulls` slot binds. The
  // geometry and poses are read through the contract mixin IRigidMesh.
  inline constexpr const char* kHullInterface = complex_scene::kRigidMeshInterface;

  // One block of TX rows as the hulls see it.
  struct HullBlock {
    Epoch epoch;
    const double* tx_time_s;  // host [rows]: seconds after epoch
    std::int32_t rows;
    PatchGrid grid;              // relative to the mechanism's anchor
    const float* fields;         // device [rows][patches][columns]: the rows' sea samples
    const double* block_anchor;  // device [3]
    const double* tx_position;   // device [rows][3], relative to block_anchor
    std::int32_t columns;  // the sample's columns per point (kColumnCount and the optional ones)
  };

  class HullMasks {
   public:
    HullMasks() noexcept;
    ~HullMasks();
    HullMasks(const HullMasks&) = delete;
    HullMasks& operator=(const HullMasks&) = delete;

    // The models bound to `slot`: each an IRigidMesh with a mesh source whose mesh is closed.
    // Refusals name the hull's mesh id.
    Status bind(const ModelBindings& bindings, std::uint32_t slot) noexcept;
    bool present() const noexcept;
    std::size_t count() const noexcept;

    // Refuses a hull whose kinematics move it on a sea other than `sea` (IEnvironmentSource):
    // the two root seas (root_environment, so a layer such as a wake counts as its base
    // sea) must be the same model. Builds the tracer (one frame per TX row of a block) and
    // the per-block buffers for max_rows rows of `patches` patches; frames are the scene
    // frame minus anchor_m. count_classes adds the crossing counts for the masked and
    // shadowed split.
    Status prepare(const IEnvironmentModel* sea,
                   std::int64_t max_rows,
                   std::int64_t patches,
                   const double (&anchor_m)[3],
                   bool count_classes) noexcept;

    // Poses the hulls at the rows' TX times (host, one IRigidMesh::mesh_poses call per hull),
    // then queues on stream: hidden()[row * patches + patch] = 1 for a hidden patch-row, else 0.
    Status classify(const HullBlock& block, cudaStream_t stream) noexcept;
    const std::uint8_t* hidden() const noexcept;

    // With count_classes: the last classified block's masked, shadowed and undetermined
    // patch-rows (hidden = their sum); zeros when that block had no rows. Waits for stream.
    Status class_counts(cudaStream_t stream,
                        std::uint64_t& masked,
                        std::uint64_t& shadowed,
                        std::uint64_t& undetermined) noexcept;

    // Frees the tracer and every buffer (after a failed prepare).
    void reset() noexcept;

   private:
    struct State;
    std::unique_ptr<State> state_;
  };
}  // namespace curf::sea_clutter
