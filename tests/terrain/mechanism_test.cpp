// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GPU checks of curf.terrain.clutter (docs/explanation/simulation/physics/terrain.md).
// The mechanism and the surface come from the built plug-in's registry; every scene is a crafted
// layer directory with a closed-form answer. Expected values come from the FP64 references
// (sigma0_reference.hpp, mechanism_reference.hpp), never from the plug-in.
// The checks are grouped by behavior under test: carrier layout and configuration
// (mechanism_layout_test.cpp), power and its statistics (mechanism_power_test.cpp), shadows,
// layover and the trunk-ground bounce (mechanism_geometry_test.cpp), and culling, tiling,
// determinism and graph capture (mechanism_execution_test.cpp); mechanism_checks.hpp holds
// their shared helpers and declarations.
// Usage: curf_terrain_mechanism_test <check> <plug-in path>.

#include <array>

#include "mechanism_checks.hpp"

int main(int argc, char** argv) {
  using namespace terrain_test::mechanism_checks;
  const std::array<NamedCheck, 19> checks{{{"layout", layout},
                                           {"patch_spacing", patch_spacing},
                                           {"ground_power", ground_power},
                                           {"canopy_transmissivity", canopy_transmissivity},
                                           {"canopy_gain", canopy_gain},
                                           {"closed_canopy", closed_canopy},
                                           {"tree_shadow", tree_shadow},
                                           {"ridge_shadow", ridge_shadow},
                                           {"layover", layover},
                                           {"trunk_ground", trunk_ground},
                                           {"vegetation_doppler", vegetation_doppler},
                                           {"motion_reference", motion_reference},
                                           {"static_speckle", static_speckle},
                                           {"visibility_knots", visibility_knots},
                                           {"culling", culling},
                                           {"tiles", tiles},
                                           {"determinism", determinism},
                                           {"graph_capture", graph_capture},
                                           {"error_paths", error_paths}}};
  return terrain_test::dispatch(argc, argv, checks, true);
}
