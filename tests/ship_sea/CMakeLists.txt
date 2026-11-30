# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Ships on the sea, terrain occlusion and wakes (docs/explanation/simulation/physics/ship-motion-and-ship-sea.md).
#
# ship_sea.scene_sbr.*: curf.complex_scene.scene_sbr over an instance structure (ships only). The
# checks run curf-run from this build's installed SDK (the physics_sdk fixture of
# physics_pipeline), like physics.pipeline.*. ship_sea.scene_sbr.setup is host-only. Each group is a
# pytest -k selection of test_scene_sbr.py.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_scene_sbr_tests "${CMAKE_CURRENT_SOURCE_DIR}/test_scene_sbr.py")

add_test(NAME ship_sea.scene_sbr.setup
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_scene_sbr_tests} -k test_setup_)
set_tests_properties(ship_sea.scene_sbr.setup PROPERTIES TIMEOUT 600 LABELS ship_sea)

foreach(check IN ITEMS split parity shadow doppler determinism capacity anchors diagnostics)
  add_test(NAME ship_sea.scene_sbr.${check}
    COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_scene_sbr_tests} -k test_${check}_)
  set_tests_properties(ship_sea.scene_sbr.${check} PROPERTIES
    ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 1800 LABELS "ship_sea;physics")
endforeach()

# ship_sea.seakeeping.*: curf.simulation.platform.seakeeping and curf.ocean_surface.components. The pipeline groups
# are pytest -k selections of test_seakeeping.py; they run curf-run from the installed SDK,
# like the ship_sea.scene_sbr.* groups. ship_sea.seakeeping.setup is
# host-only (the closed forms against the stored reference outputs). The unit groups
# (components_*, seakeeping_open_ended) create the models through the plug-ins' registered
# factories.
set(_seakeeping_tests "${CMAKE_CURRENT_SOURCE_DIR}/test_seakeeping.py")

add_test(NAME ship_sea.seakeeping.setup
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_seakeeping_tests} -k test_setup_)
set_tests_properties(ship_sea.seakeeping.setup PROPERTIES TIMEOUT 600 LABELS ship_sea)

foreach(check IN ITEMS parity regular rao wigley interpolation flat determinism diagnostics
    refusals rotation_center)
  add_test(NAME ship_sea.seakeeping.${check}
    COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_seakeeping_tests} -k test_${check}_)
  set_tests_properties(ship_sea.seakeeping.${check} PROPERTIES
    ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 3600 LABELS "ship_sea;physics")
endforeach()

add_executable(curf_ship_sea_seakeeping_models_test seakeeping_models_test.cpp)
target_link_libraries(curf_ship_sea_seakeeping_models_test PRIVATE
  cuRF::ocean_surface_core cuRF::runtime)
target_include_directories(curf_ship_sea_seakeeping_models_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../ocean_surface")
set_target_properties(curf_ship_sea_seakeeping_models_test PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
add_dependencies(curf_ship_sea_seakeeping_models_test
  curf_ocean_surface_plugin curf_simulation_plugin)
foreach(check IN ITEMS components_fields components_one_wave components_three_waves
    components_band_limit components_flat components_grid components_moments)
  add_test(NAME ship_sea.seakeeping.${check}
    COMMAND $<TARGET_FILE:curf_ship_sea_seakeeping_models_test>
      ${check} $<TARGET_FILE:curf_ocean_surface_plugin>
      $<TARGET_FILE:curf_simulation_plugin>)
  set_tests_properties(ship_sea.seakeeping.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS ship_sea)
endforeach()
# The simulation plug-in's build-tree RUNPATH is not absolute, which the sealed loader
# refuses for its private dependency (libcurf_simulation). Like physics.pipeline.*, this
# check loads both plug-ins from this build's installed SDK (absolute RUNPATH), installed by
# the physics_sdk fixture, into a Composition (the executor's setup allocator prepares the
# simulation models).
set(_seakeeping_sdk_plugins "${CMAKE_INSTALL_PREFIX}/lib/curf/plugins")
add_test(NAME ship_sea.seakeeping.seakeeping_open_ended
  COMMAND $<TARGET_FILE:curf_ship_sea_seakeeping_models_test>
    seakeeping_open_ended "${_seakeeping_sdk_plugins}/libcurf_ocean_surface_plugin.so"
    "${_seakeeping_sdk_plugins}/libcurf_simulation_plugin.so")
set_tests_properties(ship_sea.seakeeping.seakeeping_open_ended PROPERTIES
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS ship_sea)

# ship_sea.sea.*: the sea instance of scene_sbr. Each group is a pytest -k selection of
# test_sea.py and test_sea_setup.py; the pipeline groups run curf-run from the installed SDK.
# ship_sea.sea.setup is host only. The Monte Carlo group runs
# 66 pipelines (two cases of a flat sea and 32 seeds, about 3 min) and deletes each run's carrier files after reading them.
set(_sea_tests "${CMAKE_CURRENT_SOURCE_DIR}/test_sea.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/test_sea_setup.py")

add_test(NAME ship_sea.sea.setup
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_sea_tests} -k test_setup_)
set_tests_properties(ship_sea.sea.setup PROPERTIES TIMEOUT 900 LABELS ship_sea)

foreach(check IN ITEMS calm seawater roughness motion anchoring ownership refusals determinism
    extent fft montecarlo)
  if(check STREQUAL "montecarlo")
    set(_sea_timeout 5400)
  else()
    set(_sea_timeout 1800)
  endif()
  add_test(NAME ship_sea.sea.${check}
    COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_sea_tests} -k test_${check}_)
  set_tests_properties(ship_sea.sea.${check} PROPERTIES
    ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT ${_sea_timeout}
    LABELS "ship_sea;physics")
endforeach()

# ship_sea.clutter.*: sea clutter consistent with hulls, the `hulls` slot of
# curf.sea_clutter.ocean. Each group is a pytest -k selection of test_clutter.py; the
# pipeline groups run curf-run from the installed SDK. ship_sea.clutter.setup is host only.
set(_clutter_tests "${CMAKE_CURRENT_SOURCE_DIR}/test_clutter.py")

add_test(NAME ship_sea.clutter.setup
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_clutter_tests} -k test_setup_)
set_tests_properties(ship_sea.clutter.setup PROPERTIES TIMEOUT 600 LABELS ship_sea)

foreach(check IN ITEMS masking shadowing moving breaking nohulls refusals determinism
    diagnostics)
  add_test(NAME ship_sea.clutter.${check}
    COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_clutter_tests} -k test_${check}_)
  set_tests_properties(ship_sea.clutter.${check} PROPERTIES
    ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 1800 LABELS "ship_sea;physics")
endforeach()

# ship_sea.surfaces.*: scene_sbr's generic surface. The test-only plug-in surface_plugin/
# (test.surface.plane, test.surface.reflective_plane) is built out of tree against the installed
# SDK by ship_sea.surfaces.surface_plugin (fixture test_surface_plugin), like the sea-clutter carrier
# plug-in, into this build directory, never into the SDK. Each group is a pytest -k selection of
# test_surfaces.py; the pipeline groups run curf-run from the installed SDK with that
# plug-in. ship_sea.surfaces.setup is host only.
set(_surfaces_tests "${CMAKE_CURRENT_SOURCE_DIR}/test_surfaces.py")
string(REPLACE ";" ":" _surfaces_dependency_path "${CMAKE_PREFIX_PATH}")
set(_surface_plugin_work "${CMAKE_CURRENT_BINARY_DIR}/test-surface-plugin")
add_test(NAME ship_sea.surfaces.surface_plugin
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
    "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/surface_plugin"
    "-DWORK=${_surface_plugin_work}" "-DPREFIX_PATH=${_surfaces_dependency_path}"
    "-DPLUGIN_FILE=libcurf_ship_sea_test_surfaces.so"
    "-DCXX=${CMAKE_CXX_COMPILER}" "-DCUDA_HOST=${CMAKE_CXX_COMPILER}"
    "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/../support/build_sdk_plugin.cmake")
set_tests_properties(ship_sea.surfaces.surface_plugin PROPERTIES
  FIXTURES_REQUIRED physics_sdk FIXTURES_SETUP test_surface_plugin TIMEOUT 600 LABELS ship_sea)

add_test(NAME ship_sea.surfaces.setup
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_surfaces_tests} -k test_setup_)
set_tests_properties(ship_sea.surfaces.setup PROPERTIES TIMEOUT 600 LABELS ship_sea)

foreach(check IN ITEMS still dihedral trihedral materials height extent velocity ownership
    refusals calls)
  add_test(NAME ship_sea.surfaces.${check}
    COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_surfaces_tests} -k test_${check}_)
  set_tests_properties(ship_sea.surfaces.${check} PROPERTIES
    ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX};CURF_TEST_SURFACE_PLUGINS=${_surface_plugin_work}/install/lib/curf/plugins"
    FIXTURES_REQUIRED "physics_sdk;test_surface_plugin" RESOURCE_LOCK curf_gpu TIMEOUT 1800
    LABELS "ship_sea;physics")
endforeach()

# ship_sea.occlusion.*: sea clutter's hulls through the shared mesh occlusion. Each group is a pytest
# -k selection of test_occlusion.py. ship_sea.occlusion.setup is host only.
set(_occlusion_tests "${CMAKE_CURRENT_SOURCE_DIR}/test_occlusion.py")

add_test(NAME ship_sea.occlusion.setup
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_occlusion_tests} -k test_setup_)
set_tests_properties(ship_sea.occlusion.setup PROPERTIES TIMEOUT 600 LABELS ship_sea)

# ship_sea.terrain.*: canonical checks of scene_sbr's ground bounces on the terrain. Each
# group is a pytest -k selection of test_terrain.py; the pipeline groups run curf-run from
# the installed SDK on crafted curf.terrain.surface layers, with the test surface plug-in for
# the PEC reference plane (fixture test_surface_plugin). ship_sea.terrain.setup is host only.
set(_terrain_tests "${CMAKE_CURRENT_SOURCE_DIR}/test_terrain.py")

add_test(NAME ship_sea.terrain.setup
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_terrain_tests} -k test_setup_)
set_tests_properties(ship_sea.terrain.setup PROPERTIES TIMEOUT 600 LABELS ship_sea)

foreach(check IN ITEMS dihedral trihedral image fresnel placement)
  add_test(NAME ship_sea.terrain.${check}
    COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_terrain_tests} -k test_${check}_)
  set_tests_properties(ship_sea.terrain.${check} PROPERTIES
    ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX};CURF_TEST_SURFACE_PLUGINS=${_surface_plugin_work}/install/lib/curf/plugins"
    FIXTURES_REQUIRED "physics_sdk;test_surface_plugin" RESOURCE_LOCK curf_gpu TIMEOUT 1800
    LABELS "ship_sea;physics")
endforeach()

include(${CMAKE_CURRENT_SOURCE_DIR}/wake_seakeeping.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/wake_kelvin_consumers.cmake)
