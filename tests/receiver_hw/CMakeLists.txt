# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Receiver hardware effects (src/simulator/plugins/receiver_hw; docs/explanation/simulation/physics/receiver-hardware.md)
# against FP64 host references. Each receiver_hw.<check> is one GPU check of
# curf_receiver_hw_test. physics.pipeline.receiver_hw runs scenarios through the installed SDK
# (examples/common/pipeline/curf_pipeline.py).
if(NOT CURF_BUILD_RECEIVER_HW)
  message(STATUS "Tests: CURF_BUILD_RECEIVER_HW is OFF; the receiver_hw.* tests and "
    "physics.pipeline.receiver_hw are not registered")
  return()
endif()

add_executable(curf_receiver_hw_test receiver_hw_test.cpp)
target_link_libraries(curf_receiver_hw_test PRIVATE
  cuRF::receiver_hw_core cuRF::simulator_models cuRF::runtime cuRF::config cuRF::strict_math
  CUDA::cudart)
target_include_directories(curf_receiver_hw_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(curf_receiver_hw_test PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(curf_receiver_hw_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)

foreach(check IN ITEMS
    thermal_noise_bandwidth
    stc_gain
    stc_order
    stc_receive_only
    filter_scipy
    filter_response
    filter_convolution
    filter_chunks
    filter_workspace
    filter_delay
    filter_noise
    filter_bandwidth_check
    filter_refusals
    filter_dc
    adc_codes
    adc_error
    adc_sqnr
    adc_clipping
    adc_ranging
    adc_refusals
    order_rules
    determinism
    no_host_sync
    call_checks)
  add_test(NAME receiver_hw.${check} COMMAND curf_receiver_hw_test ${check})
  set_tests_properties(receiver_hw.${check} PROPERTIES
    RESOURCE_LOCK curf_gpu TIMEOUT 600 LABELS receiver_hw)
endforeach()

# End to end: PD scenarios with the receiver hardware keys (record and codes, block-split
# determinism, missing plug-in, STC refused on dechirped input) through this build's installed
# SDK (the physics_sdk fixture of physics_pipeline).
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME physics.pipeline.receiver_hw
  COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/test_receiver_hw_pipeline.py)
set_tests_properties(physics.pipeline.receiver_hw PROPERTIES
  ENVIRONMENT "CURF_SDK=${CMAKE_INSTALL_PREFIX}"
  FIXTURES_REQUIRED physics_sdk RESOURCE_LOCK curf_gpu TIMEOUT 1200
  LABELS "physics;receiver_hw")
