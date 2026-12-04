// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Parameter schemas of the complex-scene mesh model and mechanisms.
 *
 * The composer validates and normalizes each configuration against these
 * schemas before a factory runs; the factories then check values.
 */
#pragma once

#include <curf/simulator/runtime/registry.hpp>

namespace curf::complex_scene {
  // curf.complex_scene.mesh: epoch_gps_ns and either a point-target list with
  // the keys of curf.simulation.scene.points targets, or a mesh source and its pose.
  const ParamSchema& mesh_schema() noexcept;

  // curf.complex_scene.points takes no parameters.
  const ParamSchema& points_schema() noexcept;

  // curf.complex_scene.po: the PO controls.
  const ParamSchema& po_schema() noexcept;

  // curf.complex_scene.sbr: the PO controls and the SBR controls.
  const ParamSchema& sbr_schema() noexcept;

  // curf.complex_scene.table: the polarization.
  const ParamSchema& table_schema() noexcept;

  // curf.complex_scene.scene_sbr: sbr's controls, anchor_max_s and diagnostics.
  const ParamSchema& scene_sbr_schema() noexcept;
}  // namespace curf::complex_scene
