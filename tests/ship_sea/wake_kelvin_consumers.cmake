# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Sea clutter and scene_sbr over curf.wake.vessels with Kelvin on, each declaring a bounded
# sampling region.
# Included at the end of this directory's CMakeLists.txt (it uses Python3 found there):
#   include(${CMAKE_CURRENT_SOURCE_DIR}/wake_kelvin_consumers.cmake)
# pytest selections of test_wake_kelvin_consumers.py; they run curf-run from the installed SDK.
# Budget: 120 s each.

set(_wake_kelvin_consumers "${CMAKE_CURRENT_SOURCE_DIR}/test_wake_kelvin_consumers.py")
foreach(consumer IN ITEMS sea_clutter scene_sbr)
  add_test(NAME wake.kelvin_consumers.${consumer}
    COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider ${_wake_kelvin_consumers} -k ${consumer})
  set_tests_properties(wake.kelvin_consumers.${consumer} PROPERTIES
    ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX};CURF_SHARED_PHYSICS_BUDGET_S=120"
    FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS "wake;physics")
endforeach()
