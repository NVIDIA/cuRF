// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Dispatch of the N-bounce SBR checks: the right-dihedral and square-trihedral closed
 * forms, the HH/VV signs of even and odd bounce counts, image-source path geometry, a
 * and a vector-Fresnel reference.
 *
 * Every check traces with OptiX. The first argument names the check; ctest registers each as
 * complex_scene.sbr.<check>. The checks live in sbr_closed_form_test.cpp, sbr_path_test.cpp
 * and sbr_robustness_test.cpp; sbr_checks.hpp holds what they share.
 */

#include <functional>
#include <iostream>
#include <map>
#include <string>

#include "sbr_checks.hpp"

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"diffuse_specular_scale", sbr_checks::diffuse_specular_scale},
      {"dihedral_bisector", sbr_checks::dihedral_bisector},
      {"dihedral_rotation", sbr_checks::dihedral_rotation},
      {"dihedral_hh_vv_sign", sbr_checks::dihedral_hh_vv_sign},
      {"trihedral_boresight", sbr_checks::trihedral_boresight},
      {"trihedral_max_bounces", sbr_checks::trihedral_max_bounces},
      {"corner_path_lengths", sbr_checks::corner_path_lengths},
      {"corner_fresnel_phase", sbr_checks::corner_fresnel_phase},
      {"dielectric_plate_exit_face", sbr_checks::dielectric_plate_exit_face},
      {"oblique_face_matches_po", sbr_checks::oblique_face_matches_po},
      {"dielectric_dihedral", sbr_checks::dielectric_dihedral},
      {"tessellation_invariance", sbr_checks::tessellation_invariance},
      {"rotation_invariance", sbr_checks::rotation_invariance},
      {"partial_occlusion", sbr_checks::partial_occlusion},
      {"wedge_triple_paths", sbr_checks::wedge_triple_paths},
      {"up_direction_sign", sbr_checks::up_direction_sign},
      {"row_up_directions", sbr_checks::row_up_directions},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_complex_scene_sbr_test <check>\n";
    return 2;
  }
  return found->second();
}
