# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Tests of the sea-clutter plug-in (docs/explanation/simulation/physics/sea-clutter.md).
# The closed-form projections of diagonal carriers (host). The pipeline check itself is
# physics.pipeline.diagonal_carriers, with the test-only mechanism in carrier_plugin/ built out of
# tree against the installed SDK by the physics_pipeline tests.

function(_sea_clutter_test_executable target)
  add_executable(${target} ${ARGN})
  target_link_libraries(${target} PRIVATE cuRF::contracts)
  set_target_properties(${target} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
endfunction()

_sea_clutter_test_executable(curf_sea_clutter_projection_test projection_test.cpp)
foreach(check IN ITEMS
    closed_form
    bsa_sign)
  add_test(NAME sea_clutter.projection.${check}
    COMMAND curf_sea_clutter_projection_test ${check})
  set_tests_properties(sea_clutter.projection.${check} PROPERTIES TIMEOUT 60 LABELS sea_clutter)
endforeach()
# The FP64 sigma0 reference: the physics engine, the empirical mean (CMOD5.N, XMOD2, Mouche at
# C band, TS-X T_PR at X band) and its breaking-preserving calibration (host); the GPU sigma0
# tables against it. The sea's spectral moments are tested with the sea plug-in in
# tests/ocean_surface.
_sea_clutter_test_executable(curf_sea_clutter_sigma0_reference_test sigma0_reference_test.cpp)
target_include_directories(curf_sea_clutter_sigma0_reference_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
foreach(check IN ITEMS
    identities
    local_frame
    specular_term
    sea_moments
    breaker_zone
    breaking_fraction
    modulation_coefficients
    breaking_source
    low_wind_bragg
    breaking_level
    clean_polarization
    xmod2_transcription
    empirical_mean
    calibration_resolution
    khcc_published_report
    calibration_report
    calibration_fallback_report)
  add_test(NAME sea_clutter.sigma0_reference.${check}
    COMMAND curf_sea_clutter_sigma0_reference_test ${check})
  set_tests_properties(sea_clutter.sigma0_reference.${check} PROPERTIES TIMEOUT 900 LABELS sea_clutter)
endforeach()

_sea_clutter_test_executable(curf_sea_clutter_sigma0_tables_test sigma0_tables_test.cu)
target_link_libraries(curf_sea_clutter_sigma0_tables_test PRIVATE curf_sea_clutter_physics)
target_include_directories(curf_sea_clutter_sigma0_tables_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(curf_sea_clutter_sigma0_tables_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
foreach(check IN ITEMS
    match_reference
    azimuth_wrap
    error_paths
    download_layout)
  add_test(NAME sea_clutter.sigma0_tables.${check}
    COMMAND curf_sea_clutter_sigma0_tables_test ${check})
  set_tests_properties(sea_clutter.sigma0_tables.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 900 LABELS sea_clutter)
endforeach()

# The sea-clutter mechanism curf.sea_clutter.ocean. The host reference checks (nested_mean,
# linear_theory, doppler_model) need no mechanism. The GPU checks use only test seas defined here
# (TestSea, ModalSea).
_sea_clutter_test_executable(curf_sea_clutter_mechanism_reference_test mechanism_reference_test.cpp)
target_include_directories(curf_sea_clutter_mechanism_reference_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
foreach(check IN ITEMS
    nested_mean
    linear_theory
    doppler_model)
  add_test(NAME sea_clutter.mechanism_reference.${check}
    COMMAND curf_sea_clutter_mechanism_reference_test ${check})
  set_tests_properties(sea_clutter.mechanism_reference.${check} PROPERTIES TIMEOUT 1800 LABELS sea_clutter)
endforeach()

_sea_clutter_test_executable(curf_sea_clutter_mechanism_test mechanism_test.cu
  mechanism_contract_test.cu
  mechanism_single_wave_test.cu
  mechanism_calm_sea_test.cu
  mechanism_modal_sea_test.cu
  mechanism_time_step_test.cu)
target_link_libraries(curf_sea_clutter_mechanism_test PRIVATE curf_sea_clutter_mechanism cuRF::runtime)
target_include_directories(curf_sea_clutter_mechanism_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(curf_sea_clutter_mechanism_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
foreach(check IN ITEMS
    layout
    single_wave_kinematics
    single_wave_tilt
    single_wave_hydrodynamic
    calm_sea_power
    uniform_current_phase
    speckle_decorrelation
    breaker_slots
    mean_power
    doppler_centroid_cdop
    doppler_spectrum
    determinism
    graph_capture
    error_paths
    sea_time_step)  # time-decimated sea sampling
  add_test(NAME sea_clutter.mechanism.${check} COMMAND curf_sea_clutter_mechanism_test ${check})
  set_tests_properties(sea_clutter.mechanism.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 1800 LABELS sea_clutter)
endforeach()
# DGX Spark measured 7,994 s with the original inputs and assertions (seven geometries; five now).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set_tests_properties(sea_clutter.mechanism.doppler_centroid_cdop PROPERTIES TIMEOUT 10800)
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/wake_film.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/ambient_slope.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/clean_sea_x.cmake)

# Report-only checks: they print validation tables and assert nothing against a value. The
# `report` label lets CI exclude them (ctest -LE report).
set_property(TEST
    sea_clutter.sigma0_reference.khcc_published_report
    sea_clutter.sigma0_reference.calibration_report
    sea_clutter.sigma0_reference.calibration_fallback_report
    sea_clutter.clean_sea_x.dark_wake_report
    sea_clutter.wake_film.published_contrasts
  APPEND PROPERTY LABELS report)
