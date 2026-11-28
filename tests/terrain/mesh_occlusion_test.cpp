// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of the terrain plugging into scene_sbr and of mesh shadows in the terrain clutter.
// The checks are grouped by behavior under test: the terrain as ISurfaceReflectivity and
// IEnvironmentSource (mesh_occlusion_surface_test.cpp), the scene_sbr compositions
// (mesh_occlusion_sbr_test.cpp), mesh shadows in the clutter (mesh_occlusion_shadow_test.cpp),
// and the meshes slot's refusals and capture (mesh_occlusion_slot_test.cpp);
// mesh_occlusion_checks.hpp holds their shared helpers and declarations.
// The compositions are composed in process from the built simulation, terrain and
// complex-scene plug-ins (as terrain.objects.scene). GPU 0 of the caller's mask only.
//
// Usage: curf_terrain_mesh_occlusion_test <check> <terrain plug-in> <simulation plug-in>
//                                 <complex-scene plug-in or none> [digest file]

#include <array>
#include <string>

#include "mesh_occlusion_checks.hpp"

int main(int argc, char** argv) {
  using namespace terrain_test::mesh_occlusion_checks;
  if (argc >= 5) {
    ob::simulation_plugin_path = argv[3];
    ob::complex_scene_plugin_path = argv[4];
  }
  if (argc >= 6) digest_path = argv[5];
  if (argc >= 5) {
    const auto quoted = [](const char* text) { return "'" + std::string(text) + "'"; };
    self_arguments = quoted(argv[0]) + " determinism_child " + quoted(argv[2]) + " " +
                     quoted(argv[3]) + " " + quoted(argv[4]);
  }
  const std::array<NamedCheck, 15> checks{{
      {"reflectivity", reflectivity},
      {"placement_source", placement_source},
      {"other_terrain", other_terrain},
      {"ridge", ridge},
      {"materials_chain", materials_chain},
      {"shadow_box", shadow_box_mesh},
      {"shadow_raised", shadow_raised},
      {"shadow_trunk", shadow_trunk},
      {"shadow_clearing", shadow_clearing},
      {"shadow_off", shadow_off},
      {"determinism", determinism},
      {"determinism_child", determinism_child},
      {"knots", knots},
      {"mesh_refusals", mesh_refusals},
      {"capture", capture},
  }};
  return terrain_test::dispatch(argc, argv, checks, true);
}
