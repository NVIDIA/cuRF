# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Physics checks of the PD, FMCW and SAR example pipelines against closed-form
# radar physics. Each test runs curf-run from this build's installed SDK.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_curf_repository_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
cmake_path(NORMAL_PATH _curf_repository_root)

# The sealed plug-in loader needs absolute RUNPATHs, so the tests use this build's
# installed SDK. Installing is a ctest fixture shared by the tests.
add_test(NAME physics.pipeline.install COMMAND ${CMAKE_COMMAND} --install ${CMAKE_BINARY_DIR})
set_tests_properties(physics.pipeline.install PROPERTIES FIXTURES_SETUP physics_sdk)

# The example radar-effects plug-in, built out of tree against the installed SDK
# only. Its build tree stays under the example's data/output directory.
cmake_path(GET CMAKE_BINARY_DIR FILENAME _curf_build_name)
string(REPLACE ";" ":" _curf_dependency_path "${CMAKE_PREFIX_PATH}")
set(_radar_effects_work
  "${_curf_repository_root}/examples/simulation/plugins/radar-effects/data/output/ctest-${_curf_build_name}")
add_test(NAME physics.pipeline.radar_effects_plugin
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
    "-DSOURCE=${_curf_repository_root}/examples/simulation/plugins/radar-effects"
    "-DWORK=${_radar_effects_work}" "-DPREFIX_PATH=${_curf_dependency_path}"
    "-DPLUGIN_FILE=libradar_effects_plugin.so"
    "-DCXX=${CMAKE_CXX_COMPILER}" "-DCUDA_HOST=${CMAKE_CXX_COMPILER}"
    "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/../support/build_sdk_plugin.cmake")
set_tests_properties(physics.pipeline.radar_effects_plugin PROPERTIES
  FIXTURES_REQUIRED physics_sdk FIXTURES_SETUP radar_effects_plugin TIMEOUT 600)

# test.array_probe writes a stage's PulseArrayBlock output and its port's axes for the FMCW
# range-output checks. It installs beside the SDK, which the sealed loader needs.
curf_add_plugin(curf_array_probe_test VERSION 0.1.0 PLUGIN_NAME test.array_probe
  SOURCES array_probe.cu INSTALL_DESTINATION lib/curf/test-plugins)
set(_array_probe
  "${CMAKE_INSTALL_PREFIX}/lib/curf/test-plugins/$<TARGET_FILE_NAME:curf_array_probe_test>")

foreach(mode IN ITEMS pd fmcw sar receiver antenna_loss scatter waveform timeline writer
    kinematics ship_motion bistatic)
  add_test(NAME physics.pipeline.${mode}
    COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
      ${CMAKE_CURRENT_SOURCE_DIR}/test_${mode}.py)
  set_tests_properties(physics.pipeline.${mode} PROPERTIES
    ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX};CURF_EXAMPLE_PLUGINS=${_radar_effects_work}/install/lib/curf/plugins"
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 1200 LABELS physics)
endforeach()
set_property(TEST physics.pipeline.fmcw APPEND PROPERTY ENVIRONMENT
  "CURF_ARRAY_PROBE=${_array_probe}")
set_tests_properties(physics.pipeline.receiver physics.pipeline.antenna_loss
  physics.pipeline.scatter physics.pipeline.waveform physics.pipeline.timeline
  physics.pipeline.bistatic PROPERTIES
  FIXTURES_REQUIRED "physics_sdk;radar_effects_plugin")

# Native FMCW DDM capture and replay through the standalone processing API.
if(TARGET cuRF::core)
  set(_ddm_example "${_curf_repository_root}/examples/simulation-to-processing/ddm-mimo")
  add_executable(curf_ddm_replay "${_ddm_example}/replay.cpp")
  target_compile_features(curf_ddm_replay PRIVATE cxx_std_20)
  target_link_libraries(curf_ddm_replay PRIVATE cuRF::core CUDA::cudart)
  add_test(NAME physics.pipeline.fmcw_ddm
    COMMAND ${Python3_EXECUTABLE} "${_ddm_example}/demo.py"
      --sdk "${CMAKE_INSTALL_PREFIX}" --replay "$<TARGET_FILE:curf_ddm_replay>" --triangle)
  set_tests_properties(physics.pipeline.fmcw_ddm PROPERTIES
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 180 LABELS physics)
endif()

# The complex-scene checks (complex_scene/test_*.py).
add_test(NAME physics.pipeline.complex_scene
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/complex_scene)
set_tests_properties(physics.pipeline.complex_scene PROPERTIES
  ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 1200 LABELS physics)

# One 2048-pulse CPI in blocks of 64, with land clutter, through the whole PD chain. Like the
# other CPI tests it holds the GPU resource lock.
add_test(NAME physics.pipeline.cpi_end_to_end
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -s -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cpi_end_to_end.py)
set_tests_properties(physics.pipeline.cpi_end_to_end PROPERTIES
  ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 1200
  LABELS "physics;cpi")

# Diagonal HH/VV carriers through the scatter stage, from the test-only mechanism
# test.sea_clutter.fixed_carriers (tests/sea_clutter/carrier_plugin), built out of tree
# against the installed SDK like the example plug-in. Its build tree stays in this build
# directory.
set(_sea_clutter_carriers_work "${CMAKE_CURRENT_BINARY_DIR}/sea-clutter-carriers")
add_test(NAME physics.pipeline.sea_clutter_carriers_plugin
  COMMAND "${CMAKE_COMMAND}" "-DSDK=${CMAKE_INSTALL_PREFIX}"
    "-DSOURCE=${_curf_repository_root}/tests/sea_clutter/carrier_plugin"
    "-DWORK=${_sea_clutter_carriers_work}" "-DPREFIX_PATH=${_curf_dependency_path}"
    "-DPLUGIN_FILE=libcurf_sea_clutter_test_carriers.so"
    "-DCXX=${CMAKE_CXX_COMPILER}" "-DCUDA_HOST=${CMAKE_CXX_COMPILER}"
    "-DGENERATOR=${CMAKE_GENERATOR}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/../support/build_sdk_plugin.cmake")
set_tests_properties(physics.pipeline.sea_clutter_carriers_plugin PROPERTIES
  FIXTURES_REQUIRED physics_sdk FIXTURES_SETUP sea_clutter_carriers_plugin TIMEOUT 600)
add_test(NAME physics.pipeline.diagonal_carriers
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/test_diagonal_carriers.py)
set_tests_properties(physics.pipeline.diagonal_carriers PROPERTIES
  ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX};CURF_SEA_CLUTTER_TEST_PLUGINS=${_sea_clutter_carriers_work}/install/lib/curf/plugins"
  FIXTURES_REQUIRED "physics_sdk;sea_clutter_carriers_plugin"
  RESOURCE_LOCK curf_gpu TIMEOUT 1200 LABELS physics)

# curf.sea_clutter.ocean over curf.ocean_surface.sea in test_pd's pipeline, both plug-ins
# from the installed SDK.
add_test(NAME physics.pipeline.sea_clutter
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/test_sea_clutter.py)
set_tests_properties(physics.pipeline.sea_clutter PROPERTIES
  ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
  FIXTURES_REQUIRED physics_sdk
  RESOURCE_LOCK curf_gpu TIMEOUT 1200 LABELS physics)

# Several mechanisms bound to the scatter stage's repeated `mechanism` slot.
# test_scatter_mechanisms.py runs them in test_pd's pipeline and with a complex_scene .po ship,
# against separate runs and closed form, with the fixed-carriers test plug-in.
add_test(NAME physics.pipeline.scatter_mechanisms
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/test_scatter_mechanisms.py)
set_tests_properties(physics.pipeline.scatter_mechanisms PROPERTIES
  ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX};CURF_SEA_CLUTTER_TEST_PLUGINS=${_sea_clutter_carriers_work}/install/lib/curf/plugins"
  FIXTURES_REQUIRED "physics_sdk;sea_clutter_carriers_plugin"
  RESOURCE_LOCK curf_gpu TIMEOUT 1800 LABELS physics)

# Scattering-center tables (examples/simulation/scenarios/pulse-doppler/scatterer-table): the
# checked-in truck table through the PD chain, in every build (reading a table needs no OptiX),
# and the baked transport against SBR over a pass (the example's comparison at test size; slow),
# which needs the baker and the SBR solver, built only with the OptiX headers.
add_test(NAME physics.pipeline.scatterer_table
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/test_scatterer_table.py -k truck)
set_tests_properties(physics.pipeline.scatterer_table PROPERTIES
  ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS physics)
if(TARGET curf_bake_scatterers_core)
  add_test(NAME physics.pipeline.scatterer_table_validation
    COMMAND ${Python3_EXECUTABLE} -m pytest -q -s -p no:cacheprovider
      ${CMAKE_CURRENT_SOURCE_DIR}/test_scatterer_table.py -k transport)
  set_tests_properties(physics.pipeline.scatterer_table_validation PROPERTIES
    ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 3600 LABELS physics)
endif()
