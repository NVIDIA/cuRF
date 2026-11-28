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

namespace curf::complex_scene {
  // curf.complex_scene.points, .po and .sbr (stage/mechanism.cpp).
  Status register_mechanisms(Registry& registry) noexcept;

  // curf.complex_scene.scene_sbr (stage/scene_mechanism.cpp).
  Status register_scene_mechanism(Registry& registry) noexcept;
}  // namespace curf::complex_scene
