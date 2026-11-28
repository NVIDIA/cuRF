// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The test surfaces of test_surfaces.py: test.surface.plane and
 *        test.surface.reflective_plane.
 */
#pragma once

#include <curf/simulator/runtime/registry.hpp>

namespace ship_sea_test {

  // test.surface.plane: an IEnvironmentModel whose elevation is the plane
  // z = height_m + a x + b y (gradient [a, b]), evaluated in FP64 at the absolute point and
  // rounded once to f32, NaN outside the closed rectangle area_m (when given). fields is a
  // subset of elevation, orbital_velocity and displacement (default [elevation]; the last two
  // are zero). spectral_moments returns not_supported, or zeros with moments: zero. With
  // require_anchor_z every row of a call whose anchor z is another value is NaN. The
  // model validates nothing beyond its schema and the tensors it writes, so scene_sbr's own
  // checks are exercised.
  curf::Status register_plane_surface(curf::Registry& registry) noexcept;

  // test.surface.reflective_plane: the same, plus ISurfaceReflectivity: materials is a list of
  // closed x intervals {x_m: [lo, hi], permittivity: [re, im], rms_height_m}; a point takes the
  // first interval that holds its x, and an all-NaN row where none does or outside area_m.
  // Each reflectivity() call logs one info line "test.surface.reflective_plane reflectivity:
  // <N> points".
  curf::Status register_reflective_plane(curf::Registry& registry) noexcept;

}  // namespace ship_sea_test
