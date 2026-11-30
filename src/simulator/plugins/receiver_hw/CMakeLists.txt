# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Receiver hardware plug-in (curf.receiver_hw): the optional receiver effects
# curf.receiver_hw.stc, .filter and .adc.
# It links only the public SDK targets, the installed radio models library (the shared
# receiver-effect checks and receive-time helpers) and cuFFT; no other plug-in links it.
curf_add_plugin(curf_receiver_hw_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.receiver_hw
  SOURCES "${PROJECT_SOURCE_DIR}/src/simulator/plugins/receiver_hw/plugin_entry.cpp"
  LINK_LIBRARIES cuRF::common cuRF::contracts cuRF::runtime)
target_include_directories(curf_receiver_hw_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(curf_receiver_hw_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>")

# Effects core: the three models, their schemas and the FP64 filter design, as a static
# library linked into the plug-in and into the tests. No FMA contraction or flush-to-zero,
# so the kernels round as the FP64 host references of the tests expect. New files in
# src/ need no CMake edit.
get_target_property(_receiver_hw_cuda_architectures curf_receiver_hw_plugin CUDA_ARCHITECTURES)
file(GLOB _receiver_hw_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu")
add_library(curf_receiver_hw_core STATIC ${_receiver_hw_sources}
  "${PROJECT_SOURCE_DIR}/src/simulation/receiver_hw/src/filter_design.cpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/receiver_hw/src/adc_math.cpp")
add_library(cuRF::receiver_hw_core ALIAS curf_receiver_hw_core)
target_include_directories(curf_receiver_hw_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  "${PROJECT_SOURCE_DIR}/src/signal/detail")
target_link_libraries(curf_receiver_hw_core
  PUBLIC cuRF::common cuRF::contracts cuRF::runtime cuRF::radio cuRF::strict_math
         CUDA::cudart CUDA::cufft
  PRIVATE cuRF::internal)
target_compile_options(curf_receiver_hw_core
  PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra;--Wreorder;--Wdefault-stream-launch>"
  PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>")
set_target_properties(curf_receiver_hw_core PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${_receiver_hw_cuda_architectures}" CUDA_RUNTIME_LIBRARY Shared
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

target_link_libraries(curf_receiver_hw_plugin PRIVATE curf_receiver_hw_core)

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_receiver_hw_plugin PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/receiver_hw")

# Callable implementation headers used by this adapter or its tests.
target_include_directories(curf_receiver_hw_core PUBLIC
  "${PROJECT_SOURCE_DIR}/src/simulation/receiver_hw")
