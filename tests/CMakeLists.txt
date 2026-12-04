# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_curf_test_directories
  support
  sdk_smoke
  core_layout
  io
  core
  rng
  oracle_harness
  config
  plugin_loader
  executor
  session
  simulator
  composer
  physics_pipeline
  ship_sea
  scenario
  curf_run
  map_axes
  cfar
  mti
  detection_cluster
  absent_outputs
  cpi_blocks
  cpi_windows
  session_rearm
  timeline_ids
  schedule_antennas
  schema_bounds
  conformance_acceptance
  complex_scene
  scatterer_table
  kinematics
  point_legs
  ocean_surface
  sea_clutter
  wake
  source_rules
  land_clutter
  terrain
  receiver_hw
  custom_cfar
  skills)
foreach(directory IN LISTS _curf_test_directories)
  add_subdirectory(${directory})
endforeach()

# Labels of every test, added to those its directory sets (README.md, "Labels"):
# - its component: the first segment of its name (`core`, `wake`, `ship_sea`, ...);
# - `gpu` when it holds the CTest resource lock curf_gpu, else `host`. A test that uses CUDA
#   at run time holds that lock;
# - `slow` when it is listed here: a typical run takes more than about two minutes.
set(_curf_slow_tests
  physics.pipeline.complex_scene
  physics.pipeline.scatterer_table_validation
  sea_clutter.mechanism.doppler_centroid_cdop
  sea_clutter.mechanism.doppler_spectrum
  sea_clutter.wake_film.axis
  ship_sea.sea.montecarlo
  simulator.wakes.dwells
  simulator.wakes.variants
  wake.kelvin.upstream)
foreach(directory IN LISTS _curf_test_directories)
  get_property(_curf_tests DIRECTORY ${directory} PROPERTY TESTS)
  foreach(test IN LISTS _curf_tests)
    get_test_property(${test} LABELS DIRECTORY ${directory} _curf_labels)
    if(NOT _curf_labels)
      set(_curf_labels)
    endif()
    string(REGEX MATCH "^[^.]+" _curf_component "${test}")
    list(APPEND _curf_labels ${_curf_component})
    get_test_property(${test} RESOURCE_LOCK DIRECTORY ${directory} _curf_locks)
    if("curf_gpu" IN_LIST _curf_locks)
      list(APPEND _curf_labels gpu)
    else()
      list(APPEND _curf_labels host)
    endif()
    if(test IN_LIST _curf_slow_tests)
      list(APPEND _curf_labels slow)
    endif()
    list(REMOVE_DUPLICATES _curf_labels)
    set_tests_properties(${test} DIRECTORY ${directory} PROPERTIES LABELS "${_curf_labels}")
  endforeach()
endforeach()
