// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Registration of the complex-scene scattering mechanisms.
 *
 * curf.complex_scene.points, .po, .sbr and .scene_sbr implement
 * IScatteringMechanism for curf.simulation.stage.scatter, which applies the antennas and
 * propagation to their carriers. points, po and sbr bind a curf.complex_scene.mesh
 * model as `scene`; scene_sbr binds several as `meshes`. sbr and scene_sbr also bind
 * `timeline` and `platform`.
 */
#pragma once

#include <curf/simulator/runtime/registry.hpp>
#include <string_view>

namespace curf::complex_scene {
#if defined(CURF_COMPLEX_SCENE_SOLVERS) && CURF_COMPLEX_SCENE_SOLVERS
  // This build has the PO, SBR and scene solvers (the OptiX headers were found).
  inline constexpr bool kSolversBuilt = true;
#else
  // Built without the OptiX headers: only curf.complex_scene.table scatters, and creating any
  // other mechanism type fails with the message below.
  inline constexpr bool kSolversBuilt = false;
#endif

  // The creation failure of a solver mechanism in a build without the OptiX headers.
  constexpr const char* solvers_unavailable(std::string_view type_name) noexcept {
    if (type_name == "curf.complex_scene.po")
      return "curf.complex_scene.po needs an SDK built with the OptiX headers; without them only "
             "curf.complex_scene.table (scatterer tables) runs";
    if (type_name == "curf.complex_scene.sbr")
      return "curf.complex_scene.sbr needs an SDK built with the OptiX headers; without them only "
             "curf.complex_scene.table (scatterer tables) runs";
    if (type_name == "curf.complex_scene.scene_sbr")
      return "curf.complex_scene.scene_sbr needs an SDK built with the OptiX headers; without "
             "them only curf.complex_scene.table (scatterer tables) runs";
    return "curf.complex_scene.points needs an SDK built with the OptiX headers; without them "
           "only curf.complex_scene.table (scatterer tables) runs";
  }

  // curf.complex_scene.points, .po, .sbr and .table (stage/mechanism.cpp).
  Status register_mechanisms(Registry& registry) noexcept;

  // curf.complex_scene.scene_sbr (stage/scene_mechanism.cpp).
  Status register_scene_mechanism(Registry& registry) noexcept;
}  // namespace curf::complex_scene
