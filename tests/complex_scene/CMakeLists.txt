# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Solver unit tests of the complex-scene plug-in: mesh ingest, OptiX tracing,
# single-bounce PO and N-bounce SBR, checked against closed-form physics, the PO integral by
# quadrature and analytic intersection.

# The plug-in is not built without the OptiX headers; then none of these tests is registered.
if(NOT TARGET cuRF::complex_scene_core)
  message(STATUS "Tests: cuRF::complex_scene_core is not built (no OptiX headers); "
    "the complex_scene.* tests are not registered")
  return()
endif()

set(_complex_scene_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(_complex_scene_materials
  "${_complex_scene_repo_root}/tests/data/complex_scene/materials.json")

function(_complex_scene_test_executable target)
  add_executable(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE cuRF::complex_scene_core)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  set_target_properties(${target} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
endfunction()

_complex_scene_test_executable(curf_complex_scene_mesh_test mesh_test.cpp)
_complex_scene_test_executable(curf_complex_scene_anchor_coverage_test anchor_coverage_test.cpp)
# Farthest-point anchor selection on the GPU against the host loop.
add_test(NAME complex_scene.sbr.anchor_coverage COMMAND curf_complex_scene_anchor_coverage_test)
set_tests_properties(complex_scene.sbr.anchor_coverage PROPERTIES
  TIMEOUT 300 LABELS complex_scene RESOURCE_LOCK curf_gpu)
_complex_scene_test_executable(curf_complex_scene_trace_test trace_test.cpp)
_complex_scene_test_executable(curf_complex_scene_po_test po_test.cpp po_cuda_binding.cpp
  reference/po_host_reference.cpp)

# Host mesh checks.
foreach(check IN ITEMS
    obj_round_trip
    obj_hand_written
    materials_itu_p2040
    procedural_plate
    procedural_box
    procedural_dihedral
    procedural_trihedral
    procedural_sphere
    sphere_area_convergence
    obj_negative_indices
    obj_crlf
    obj_inline_comments
    obj_default_material
    obj_out_of_range
    obj_degenerate_face
    open_edge_count
    materials_diffuse_fields
    material_map_diffuse_override)
  add_test(NAME complex_scene.mesh.${check}
    COMMAND curf_complex_scene_mesh_test ${check} ${_complex_scene_materials}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(complex_scene.mesh.${check} PROPERTIES TIMEOUT 120 LABELS complex_scene)
endforeach()

# OptiX tracing on the GPU.
foreach(check IN ITEMS
    first_hit_plate
    first_hit_box
    first_hit_dihedral
    first_hit_trihedral
    first_hit_sphere
    occlusion
    near_surface_origins
    max_distance_and_barycentrics
    rebuild
    device_stream
    occluded_sets
    far_posed
    ray_validation)
  add_test(NAME complex_scene.trace.${check} COMMAND curf_complex_scene_trace_test ${check})
  set_tests_properties(complex_scene.trace.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 300 LABELS complex_scene)
endforeach()

# Host PO checks.
foreach(check IN ITEMS
    plate_normal_incidence
    plate_pattern_angle
    plate_pattern_frequency
    phase_convention
    triangle_quadrature
    fresnel_oblique
    fresnel_normal_incidence
    fresnel_brewster
    phase_off_axis)
  add_test(NAME complex_scene.po.${check}
    COMMAND curf_complex_scene_po_test ${check})
  set_tests_properties(complex_scene.po.${check} PROPERTIES TIMEOUT 300 LABELS complex_scene)
endforeach()

# PO checks that shadow with OptiX or run the CUDA path, on the GPU.
foreach(check IN ITEMS
    mesh_plate_normal_incidence
    sphere_convergence
    cuda_matches_host
    mesh_occlusion
    material_lookup
    cuda_batch_edges
    diffuse_specular_scale
    polarization_basis_rotation)
  add_test(NAME complex_scene.po.${check} COMMAND curf_complex_scene_po_test ${check})
  set_tests_properties(complex_scene.po.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 300 LABELS complex_scene)
endforeach()

# N-bounce SBR on the GPU; every check traces with OptiX.
_complex_scene_test_executable(curf_complex_scene_sbr_test sbr_test.cpp
  sbr_closed_form_test.cpp
  sbr_path_test.cpp
  sbr_robustness_test.cpp
  reference/sbr_host_reference.cpp)
foreach(check IN ITEMS
    dihedral_bisector
    dihedral_rotation
    dihedral_hh_vv_sign
    trihedral_boresight
    trihedral_max_bounces
    corner_path_lengths
    corner_fresnel_phase
    dielectric_plate_exit_face
    oblique_face_matches_po
    dielectric_dihedral
    tessellation_invariance
    rotation_invariance
    partial_occlusion
    wedge_triple_paths
    up_direction_sign
    row_up_directions
    diffuse_specular_scale)
  add_test(NAME complex_scene.sbr.${check}
    COMMAND curf_complex_scene_sbr_test ${check})
  set_tests_properties(complex_scene.sbr.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS complex_scene)
endforeach()

# Candidates discovered once at anchors and evaluated on the GPU at every pulse,
# checked against the host evaluation (reference/sbr_host_reference.*).
# sbr_walk_binding.cu runs the evaluation's warp walk (sbr/walk.cuh) for kept_cells_by_depth,
# built as the solver core is.
_complex_scene_test_executable(curf_complex_scene_sbr_discovery_test sbr_discovery_test.cpp
  sbr_walk_binding.cu reference/sbr_host_reference.cpp)
get_target_property(_complex_scene_cuda_architectures curf_complex_scene_core CUDA_ARCHITECTURES)
set_target_properties(curf_complex_scene_sbr_discovery_test PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${_complex_scene_cuda_architectures}" CUDA_RUNTIME_LIBRARY Shared)
foreach(check IN ITEMS
    thin_strip_sweep
    reference_agreement
    candidate_set
    kept_cells_by_depth
    pass_split_identity)
  add_test(NAME complex_scene.sbr_discovery.${check} COMMAND curf_complex_scene_sbr_discovery_test ${check})
  set_tests_properties(complex_scene.sbr_discovery.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS complex_scene)
endforeach()

# scene_sbr's generic surface. plan_bits and material_lookup are host checks; row_vertices and
# static_reference run the surface kernels (surface/surface_sampling.cu, a plug-in source, built
# here with the solver core's arithmetic flags) and surface_test_binding.cu's transcribed
# sea-patch vertex kernel.
_complex_scene_test_executable(curf_complex_scene_surface_test surface_test.cpp
  surface_test_binding.cu "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/surface/surface_sampling.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/surface/surface_materials.cu")
set_target_properties(curf_complex_scene_surface_test PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${_complex_scene_cuda_architectures}" CUDA_RUNTIME_LIBRARY Shared)
# static_plan and union_clamp are host checks of surface/surface_plan.hpp; plane_fit, horizon
# and material_dedupe run the surface kernels (surface_sampling.cu, surface_materials.cu).
foreach(check IN ITEMS plan_bits material_lookup static_plan union_clamp)
  add_test(NAME complex_scene.surface.${check}
    COMMAND curf_complex_scene_surface_test ${check})
  set_tests_properties(complex_scene.surface.${check} PROPERTIES TIMEOUT 120 LABELS complex_scene)
endforeach()
foreach(check IN ITEMS row_vertices static_reference plane_fit horizon material_dedupe)
  add_test(NAME complex_scene.surface.${check}
    COMMAND curf_complex_scene_surface_test ${check})
  set_tests_properties(complex_scene.surface.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 300 LABELS complex_scene)
endforeach()

# The diffuse law and tile points (po/diffuse_math.hpp) against hemisphere
# quadrature and an independent host reference of Sionna RT's formulas
# (reference/diffuse_reference.*). device_reference runs the CUDA path through
# diffuse_cuda_binding.cu, built as the solver core is.
_complex_scene_test_executable(curf_complex_scene_diffuse_test diffuse_test.cpp
  diffuse_cuda_binding.cu reference/diffuse_reference.cpp)
set_target_properties(curf_complex_scene_diffuse_test PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${_complex_scene_cuda_architectures}" CUDA_RUNTIME_LIBRARY Shared)
foreach(check IN ITEMS
    pattern_normalization
    lobe_normalization
    device_reference
    lambertian_closed_form
    energy_split
    energy_bound
    samples_inside
    stratification
    tile_counts)
  add_test(NAME complex_scene.diffuse.${check}
    COMMAND curf_complex_scene_diffuse_test ${check} ${_complex_scene_materials})
  set_tests_properties(complex_scene.diffuse.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS complex_scene)
endforeach()

# The mesh occlusion of the tracer library through its public header only. The executable links
# the tracer library, the contracts and cudart, with no complex_scene include directory
# (occlusion_header_test.cpp fails the build if the header needs a plugin-internal file).
# mesh_checks is host only; the stub check links the occlusion stub, which the OptiX build also
# builds. frame_check covers the opt-in frame check and the frames x meshes refusal.
add_executable(curf_complex_scene_occlusion_test occlusion_test.cpp occlusion_header_test.cpp)
target_link_libraries(curf_complex_scene_occlusion_test PRIVATE
  cuRF::complex_scene_trace cuRF::contracts CUDA::cudart)
set_target_properties(curf_complex_scene_occlusion_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
add_executable(curf_complex_scene_occlusion_unavailable_test occlusion_unavailable_test.cpp)
target_link_libraries(curf_complex_scene_occlusion_unavailable_test PRIVATE
  curf_complex_scene_occlusion_unavailable cuRF::contracts CUDA::cudart)
set_target_properties(curf_complex_scene_occlusion_unavailable_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
foreach(check IN ITEMS
    known_segments
    frames_and_anchor
    random_reference
    chunking
    determinism
    error_paths
    frame_check)
  add_test(NAME complex_scene.occlusion.${check}
    COMMAND curf_complex_scene_occlusion_test ${check})
  set_tests_properties(complex_scene.occlusion.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 300 LABELS complex_scene)
endforeach()
add_test(NAME complex_scene.occlusion.mesh_checks
  COMMAND curf_complex_scene_occlusion_test mesh_checks)
set_tests_properties(complex_scene.occlusion.mesh_checks PROPERTIES TIMEOUT 120 LABELS complex_scene)
add_test(NAME complex_scene.occlusion.unavailable
  COMMAND curf_complex_scene_occlusion_unavailable_test)
set_tests_properties(complex_scene.occlusion.unavailable PROPERTIES
  TIMEOUT 120 LABELS complex_scene)
include(${CMAKE_CURRENT_SOURCE_DIR}/sea_face.cmake)
