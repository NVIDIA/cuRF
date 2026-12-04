# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Tests of the terrain plug-in (docs/explanation/simulation/physics/terrain.md, docs/reference/simulation/plugins/terrain.md).
# First the host references (no plug-in, no GPU), then curf.terrain.surface made by the built
# plug-in's registered factory: plug-in introspection, the contract and sampling, the layer
# format and determinism, the generator statistics and the elevation statistics (range,
# spectral amplitudes and shape, slopes and style metrics). Test sources include only SDK
# headers, the shared FP64 host FFT (<curf_internal/fft.hpp>) and their own files; outputs go
# under this build directory (terrain_test_output/<check>) and are removed when a check passes.

function(_terrain_test_executable target)
  add_executable(${target} ${ARGN})
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  # host_numerics.hpp wraps the shared FP64 host FFT.
  target_link_libraries(${target} PRIVATE cuRF::internal)
  set_target_properties(${target} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
endfunction()

# Host references: FFT, special functions, layer files, the FP64 sampling reference, point
# patterns, correlogram, distance transform and cover, and a random-phase negative control of the
# elevation amplitude statistic. terrain.elevation.* checks the plug-in against the stored
# elevation reference values (elevation_reference.hpp).
_terrain_test_executable(curf_terrain_reference_test reference_test.cpp)
target_link_libraries(curf_terrain_reference_test PRIVATE cuRF::common)
foreach(check IN ITEMS
    fft_matches_dft
    special_functions
    layer_files
    sampling_reference
    point_patterns
    correlogram
    distance_and_cover
    elevation_random_phase)
  add_test(NAME terrain.reference.${check}
    COMMAND curf_terrain_reference_test ${check}
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(terrain.reference.${check} PROPERTIES TIMEOUT 300 LABELS terrain)
endforeach()

# The FP64 sigma0 reference on the host, then the GPU sigma0 tables of
# src/simulator/plugins/terrain/physics (target curf_terrain_physics) against it. The reference reads
# the frozen files in references/ and reuses the sea-clutter water closed forms
# (tests/sea_clutter/published_references.hpp).
set(_terrain_references_dir "${CMAKE_CURRENT_SOURCE_DIR}/references")
_terrain_test_executable(curf_terrain_physics_reference_test physics_reference_test.cpp)
target_include_directories(curf_terrain_physics_reference_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_definitions(curf_terrain_physics_reference_test PRIVATE
  "CURF_TERRAIN_REFERENCES_DIR=\"${_terrain_references_dir}\"")
target_link_libraries(curf_terrain_physics_reference_test PRIVATE cuRF::common)
foreach(check IN ITEMS
    dielectric
    fresnel_o92
    water_reference
    study_reproduction
    canopy_terms_reference
    grid_resolution
    class_means_reference
    closed_canopy_reference)
  add_test(NAME terrain.physics_reference.${check}
    COMMAND curf_terrain_physics_reference_test ${check})
  set_tests_properties(terrain.physics_reference.${check} PROPERTIES TIMEOUT 600 LABELS terrain)
endforeach()

_terrain_test_executable(curf_terrain_physics_test physics_test.cu)
target_include_directories(curf_terrain_physics_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_definitions(curf_terrain_physics_test PRIVATE
  "CURF_TERRAIN_REFERENCES_DIR=\"${_terrain_references_dir}\"")
target_link_libraries(curf_terrain_physics_test PRIVATE curf_terrain_physics cuRF::common CUDA::cudart)
set_target_properties(curf_terrain_physics_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
foreach(check IN ITEMS
    download_layout
    match_reference
    class_means
    closed_canopy
    coherent_reflectivity
    refusals
    determinism
    capture)
  add_test(NAME terrain.physics.${check} COMMAND curf_terrain_physics_test ${check})
  set_tests_properties(terrain.physics.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS terrain)
endforeach()

# The FP64 references of the mechanism checks (crown chords, ridge clearance, the trunk-ground
# dihedral, Billingsley, the visibility-interval and patch-spacing rules, the layered canopy).
# No plug-in, no GPU.
_terrain_test_executable(curf_terrain_mechanism_reference_test mechanism_reference_test.cpp)
target_link_libraries(curf_terrain_mechanism_reference_test PRIVATE cuRF::common)
foreach(check IN ITEMS
    crown_chord
    ridge
    dihedral_po
    billingsley
    visibility_interval
    patch_spacing
    slab_expectation)
  add_test(NAME terrain.mechanism_reference.${check}
    COMMAND curf_terrain_mechanism_reference_test ${check})
  set_tests_properties(terrain.mechanism_reference.${check} PROPERTIES TIMEOUT 600 LABELS terrain)
endforeach()

# Everything below needs the plug-in (src/simulator/plugins/terrain) and curf-run.

# Plug-in introspection: curf-run lists curf.terrain.surface and describes its schema with
# every key the tests use.
set(_terrain_surface_schema_keys
  "seed,georeference,latitude_deg,longitude_deg,height_m,crs,origin_m,extent_m,spacing_m,preset,terrain,style,elevation_range_m,roughness,rolloff_length_m,land_cover,fractions,bare_soil,grass,crop,shrub,forest_broadleaf,forest_conifer,water,road,parcel_size_m,road_width_m,forest_clumping,terrain_preference,isolated_trees_per_km2,stand_spacing,height_correlation_m,hedgerows,enabled,gap_fraction,riparian,river,soil,moisture_mean,valley_wetness,rms_height_m,correlation_length_m,templates,variations,layers_import,layers_export")
foreach(action IN ITEMS list describe)
  add_test(NAME terrain.plugin.${action}
    COMMAND ${CMAKE_COMMAND}
      "-DACTION=${action}"
      "-DRUNNER=$<TARGET_FILE:curf_run>"
      "-DPLUGIN=$<TARGET_FILE:curf_terrain_plugin>"
      "-DMODEL=curf.terrain.surface"
      "-DKEYS=${_terrain_surface_schema_keys}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/../support/check_describe.cmake")
  set_tests_properties(terrain.plugin.${action} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 60 LABELS terrain)
endforeach()

function(_terrain_model_test target source)
  _terrain_test_executable(${target} ${source} ${ARGN})
  target_link_libraries(${target} PRIVATE cuRF::contracts cuRF::runtime CUDA::cudart)
  add_dependencies(${target} curf_terrain_plugin)
endfunction()

# GPU checks, each its own ctest; argv: <check> <plug-in path>.
function(_terrain_gpu_checks target prefix timeout)
  foreach(check IN LISTS ARGN)
    add_test(NAME terrain.${prefix}.${check}
      COMMAND ${target} ${check} "$<TARGET_FILE:curf_terrain_plugin>"
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(terrain.${prefix}.${check} PROPERTIES
      RESOURCE_LOCK curf_gpu TIMEOUT ${timeout} LABELS terrain)
  endforeach()
endfunction()

# Contract and sampling.
_terrain_model_test(curf_terrain_model_test model_test.cpp)
_terrain_gpu_checks(curf_terrain_model_test model 600
  factory
  schema_refusals
  node_values
  sample_matches_reference
  grid_matches_reference
  multi_field_columns
  static_in_time
  invalid_device_inputs
  capacity_errors
  spectral_moments_not_supported
  capture)

# Layer format and determinism.
_terrain_model_test(curf_terrain_layers_test layers_test.cpp)
_terrain_gpu_checks(curf_terrain_layers_test layers 600
  manifest
  round_trip
  partial_import
  import_analytic_plane
  import_refusals
  determinism
  seed_independence)

# Generator statistics (land cover, soil, vegetation, crown variation): 4 to 8 seeds of
# 1024^2-cell scenes per check.
_terrain_model_test(curf_terrain_generator_test generator_test.cpp)
_terrain_gpu_checks(curf_terrain_generator_test generator 1800
  land_cover
  valley_wetness
  instances
  canopy
  poisson_disk
  height_correlation
  clustering
  crown_variation
  canopy_gain
  crown_scale)

# Elevation statistics per style preset (range, spectral amplitudes and shape, slopes and style
# metrics): 16 seeds of the 2 km scene at 1 m per check.
_terrain_model_test(curf_terrain_elevation_test elevation_test.cpp)
_terrain_gpu_checks(curf_terrain_elevation_test elevation 2400
  flat
  rolling
  hilly)

# Mechanism checks: curf.terrain.clutter and curf.terrain.surface made by the built
# plug-in's registry, on crafted layer directories imported by the surface. The FP64 sigma0
# reference (sigma0_reference.hpp) supplies the expected sigma0 values.
_terrain_model_test(curf_terrain_mechanism_test
  mechanism_test.cpp
  mechanism_layout_test.cpp
  mechanism_power_test.cpp
  mechanism_geometry_test.cpp
  mechanism_execution_test.cpp)
target_include_directories(curf_terrain_mechanism_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_definitions(curf_terrain_mechanism_test PRIVATE
  "CURF_TERRAIN_REFERENCES_DIR=\"${_terrain_references_dir}\"")
_terrain_gpu_checks(curf_terrain_mechanism_test mechanism 1800
  layout
  patch_spacing
  error_paths
  ground_power
  canopy_transmissivity
  canopy_gain
  layover
  tree_shadow
  ridge_shadow
  trunk_ground
  static_speckle
  culling
  tiles
  determinism
  graph_capture
  closed_canopy
  vegetation_doppler
  motion_reference
  visibility_knots)

# SAR scenarios accept the terrain mechanism and still refuse curf.land_clutter.clutter; scalar
# antennas are refused with diagonal carriers. Uses the installed SDK (physics install fixture).
set(_terrain_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _terrain_repository_root)
add_test(NAME terrain.scenario.sar
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}" "-DROOT=${_terrain_repository_root}"
    "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/terrain_test_output/scenario_sar"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/check_sar_scenario.cmake")
set_tests_properties(terrain.scenario.sar PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS terrain)

# curf.terrain.placement and static objects in the terrain clutter.
# Host self-checks of the FP64 references (placement_reference.hpp); no plug-in, no GPU.
_terrain_test_executable(curf_terrain_placement_reference_test placement_reference_test.cpp)
target_link_libraries(curf_terrain_placement_reference_test PRIVATE cuRF::common)
foreach(check IN ITEMS quaternion_convention conform_closed_form exact_minimum lattice box_geometry)
  add_test(NAME terrain.placement_reference.${check}
    COMMAND curf_terrain_placement_reference_test ${check})
  set_tests_properties(terrain.placement_reference.${check} PROPERTIES TIMEOUT 300 LABELS terrain)
endforeach()

# Placement poses on crafted analytic terrains and a generated terrain (placement_test.cpp).
_terrain_model_test(curf_terrain_placement_test placement_test.cpp)
_terrain_gpu_checks(curf_terrain_placement_test placement 600
  factory
  schema_refusals
  bind_refusals
  upright_plane
  conform_plane
  upright_step
  upright_pit
  conform_bowl
  generated_terrain
  static_in_time
  pose_views
  footprint_outside)

# Objects in the clutter's `objects` slot on crafted scenes through the mechanism harness
# (mechanism_support.hpp), and the end-to-end scene composed from the simulation, terrain and
# complex-scene plug-ins with the meshes in meshes/ (data/ is git-ignored) (objects_test.cpp).
# argv: <check> <terrain plug-in> <simulation plug-in> <complex-scene plug-in or none>.
_terrain_model_test(curf_terrain_objects_test objects_test.cpp)
target_include_directories(curf_terrain_objects_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_definitions(curf_terrain_objects_test PRIVATE
  "CURF_TERRAIN_TEST_MESHES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/meshes\"")
add_dependencies(curf_terrain_objects_test curf_simulation_plugin)
set(_terrain_complex_scene_plugin none)
# The plug-in is built without OptiX too, but meshes on objects need its tracer and solvers.
if(TARGET cuRF::complex_scene_core)
  set(_terrain_complex_scene_plugin "$<TARGET_FILE:curf_complex_scene_plugin>")
  add_dependencies(curf_terrain_objects_test curf_complex_scene_plugin)
endif()
foreach(check IN ITEMS objects_slot objects_refusals clearing shadow_length scene)
  add_test(NAME terrain.objects.${check}
    COMMAND curf_terrain_objects_test ${check} "$<TARGET_FILE:curf_terrain_plugin>"
      "$<TARGET_FILE:curf_simulation_plugin>" "${_terrain_complex_scene_plugin}"
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(terrain.objects.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 1200 LABELS terrain)
endforeach()

# The terrain clutter benchmark terrain_clutter_bench, not a timing gate, on the mechanism
# harness (mechanism_support.hpp) with its device digest kernel
# (clutter_bench_digest.cu). The smoke test runs the bench's built-in case (a 64 m region on a
# 128 m flat preset, 4 blocks of 2 rows, 1 pass): exit 0, the JSON fields and two digest passes
# bitwise equal. argv: <plug-in> --case-dir <dir> [options].
_terrain_test_executable(curf_terrain_clutter_bench clutter_bench.cpp clutter_bench_digest.cu)
target_link_libraries(curf_terrain_clutter_bench PRIVATE cuRF::contracts cuRF::runtime CUDA::cudart)
set_target_properties(curf_terrain_clutter_bench PROPERTIES
  OUTPUT_NAME terrain_clutter_bench CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
add_dependencies(curf_terrain_clutter_bench curf_terrain_plugin)
add_test(NAME terrain.bench.smoke
  COMMAND curf_terrain_clutter_bench "$<TARGET_FILE:curf_terrain_plugin>" --smoke
    --case-dir terrain_test_output/bench_smoke --digest terrain_test_output/bench_smoke/digests.txt
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(terrain.bench.smoke PROPERTIES
  RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS terrain)

# The terrain plugs into scene_sbr. The terrain's materials (ISurfaceReflectivity) and the
# placement as IEnvironmentSource on the mechanism harness, and the scene_sbr compositions
# composed in process from the built simulation, terrain and complex-scene plug-ins
# (mesh_occlusion_*_test.cpp, references in mesh_occlusion_reference.hpp).
# argv: <check> <terrain plug-in> <simulation plug-in> <complex-scene plug-in or none>.
_terrain_model_test(curf_terrain_mesh_occlusion_test
  mesh_occlusion_test.cpp
  mesh_occlusion_surface_test.cpp
  mesh_occlusion_sbr_test.cpp
  mesh_occlusion_shadow_test.cpp
  mesh_occlusion_slot_test.cpp)
target_include_directories(curf_terrain_mesh_occlusion_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_definitions(curf_terrain_mesh_occlusion_test PRIVATE
  "CURF_TERRAIN_REFERENCES_DIR=\"${_terrain_references_dir}\""
  "CURF_TERRAIN_TEST_MESHES_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/meshes\"")
add_dependencies(curf_terrain_mesh_occlusion_test curf_simulation_plugin)
if(TARGET cuRF::complex_scene_core)
  add_dependencies(curf_terrain_mesh_occlusion_test curf_complex_scene_plugin)
endif()
# Stage B: mesh shadows in the clutter, the meshes slot's refusals and capture,
# with complex-scene mesh models created in process; determinism reruns the binary once.
foreach(check IN ITEMS reflectivity placement_source other_terrain ridge materials_chain
    shadow_box shadow_raised shadow_trunk shadow_clearing shadow_off determinism knots
    mesh_refusals capture)
  add_test(NAME terrain.mesh_occlusion.${check}
    COMMAND curf_terrain_mesh_occlusion_test ${check} "$<TARGET_FILE:curf_terrain_plugin>"
      "$<TARGET_FILE:curf_simulation_plugin>" "${_terrain_complex_scene_plugin}"
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(terrain.mesh_occlusion.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 1200 LABELS terrain)
endforeach()
