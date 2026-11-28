# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# scene_sbr's sea faces under the wake: the roughness ratio and sigma_h(E) of
# surface/sea_film.hpp, the face surface and the foam mix in the SBR reflection. Included at the
# end of tests/complex_scene/CMakeLists.txt:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/sea_face.cmake)
# Like the other complex_scene.* GPU tests these hold RESOURCE_LOCK curf_gpu.

_complex_scene_test_executable(curf_complex_scene_sea_face_test sea_face_test.cu)
target_include_directories(curf_complex_scene_sea_face_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../sea_clutter" "${CMAKE_CURRENT_SOURCE_DIR}/../wake")
set_target_properties(curf_complex_scene_sea_face_test PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
foreach(check IN ITEMS roughness_ratio sigma_h_design interpolation face_surface foam_reflection)
  add_test(NAME complex_scene.sea_face.${check}
    COMMAND curf_complex_scene_sea_face_test ${check})
  set_tests_properties(complex_scene.sea_face.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS "complex_scene;complex_scene_sea_face")
endforeach()
