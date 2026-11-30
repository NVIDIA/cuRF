# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# wake.film.* (docs/explanation/simulation/physics/wake.md): the film, bubble and foam fields of
# curf.wake.vessels, made by the built plug-in's registered factory over
# curf.ocean_surface.sea and measured against closed forms (the moving point source, the
# slender form, the film content, the foam lifetime, the film calibration, the Langmuir EOS),
# independent FP64 numerics written in the test (age and emission-time quadrature, box sums) and
# the wake study's FP64 values stored in film_support.hpp with their provenance. Included at the
# end of tests/wake/CMakeLists.txt:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/film.cmake)
# The timeout of each test is 600 s.

add_executable(curf_wake_film_test
  "${CMAKE_CURRENT_LIST_DIR}/film_test.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/film_configuration_test.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/film_closed_forms_test.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/film_transport_test.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/film_horizons_test.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/film_execution_test.cpp")
target_link_libraries(curf_wake_film_test PRIVATE
  cuRF::ocean_surface_core cuRF::runtime)
target_include_directories(curf_wake_film_test PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}" "${CMAKE_CURRENT_LIST_DIR}/../ocean_surface")
set_target_properties(curf_wake_film_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
add_dependencies(curf_wake_film_test curf_wake_plugin curf_ocean_surface_plugin)
foreach(check IN ITEMS
    schema
    refusals
    missing_bubble_source
    width_law
    point_source
    slender
    calibration
    fade_horizon
    conservation
    curved_track
    foam
    combine
    frozen
    determinism
    capture
    edges
    kelvin_horizon
    light_wind)
  add_test(NAME wake.film.${check}
    COMMAND $<TARGET_FILE:curf_wake_film_test> ${check}
      $<TARGET_FILE:curf_ocean_surface_plugin> $<TARGET_FILE:curf_wake_plugin>)
  set_tests_properties(wake.film.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS wake)
endforeach()
