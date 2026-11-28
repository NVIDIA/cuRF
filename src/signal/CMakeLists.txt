# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(curf_taper SHARED window/taper.cpp)
add_library(cuRF::taper ALIAS curf_taper)
set_target_properties(curf_taper PROPERTIES
  EXPORT_NAME taper OUTPUT_NAME curf_taper
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_definitions(curf_taper PRIVATE CURF_RADIO_BUILD)
target_link_libraries(curf_taper PUBLIC cuRF::core PRIVATE cuRF::processing)
target_include_directories(curf_taper PRIVATE "${PROJECT_SOURCE_DIR}/src/common/detail")
target_compile_options(curf_taper PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
install(TARGETS curf_taper EXPORT cuRFTargets LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
# Preliminary simulator signal-processing algorithms: the CA-CFAR adapter,
# FMCW range and Doppler FFTs, and PD
# pulse compression and range-Doppler. The DSP plug-ins wrap these as pipeline
# stages, and applications may call them through private in-tree targets.
# The library registers no stage or model.
add_library(curf_dsp SHARED
  ${PROJECT_SOURCE_DIR}/src/signal/fmcw/kernels.cu
  ${PROJECT_SOURCE_DIR}/src/signal/detection/cfar.cu ${PROJECT_SOURCE_DIR}/src/signal/fmcw/fmcw_fft.cu
  ${PROJECT_SOURCE_DIR}/src/signal/pulse_doppler/pc.cu ${PROJECT_SOURCE_DIR}/src/signal/pulse_doppler/rd.cu)
add_library(cuRF::dsp ALIAS curf_dsp)
set_target_properties(curf_dsp PROPERTIES
  EXPORT_NAME dsp OUTPUT_NAME curf_dsp
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${CURF_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Shared
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_definitions(curf_dsp PRIVATE CURF_DSP_BUILD)
target_include_directories(curf_dsp PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/signal>"
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE "${PROJECT_SOURCE_DIR}/src/signal")
# pc_rd.hpp exposes the radio taper and the contracts' data roles; the PC/RD
# cores compute their window weights with the radio taper functions.
# FMCW uses checked window generation and normalization from cuRF::processing.
target_link_libraries(curf_dsp PUBLIC cuRF::core cuRF::contracts cuRF::taper
  PRIVATE cuRF::processing CCCL::libcudacxx CUDA::cudart CUDA::cufft cuRF::internal)
target_compile_options(curf_dsp PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden;--expt-relaxed-constexpr>")
install(TARGETS curf_dsp
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
# ${PROJECT_SOURCE_DIR}/src/signal/fmcw/privatekernels.cuh adapts Apache-2.0 code; ship it with its license.
install(FILES ${PROJECT_SOURCE_DIR}/src/signal/fmcw/privatekernels.cuh
  ${PROJECT_SOURCE_DIR}/src/signal/detail/curf_internal/spectrum_output.cuh
  ${PROJECT_SOURCE_DIR}/LICENSE
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/cuRF/dsp")

# Not installed and not exported: the private CFAR entry points and
# the header-only PC/RD helpers that the shipped DSP plug-ins share with the
# library. Link it PRIVATE from in-tree plug-ins only.
add_library(curf_dsp_detail INTERFACE)
add_library(cuRF::dsp_detail ALIAS curf_dsp_detail)
target_include_directories(curf_dsp_detail INTERFACE "${PROJECT_SOURCE_DIR}/src/signal")
target_link_libraries(curf_dsp_detail INTERFACE cuRF::dsp CCCL::libcudacxx cuRF::internal)

# Preserve the original FMCW stage helper arithmetic and CUDA language options.
set_source_files_properties(${PROJECT_SOURCE_DIR}/src/signal/fmcw/kernels.cu PROPERTIES
  COMPILE_OPTIONS "--fmad=false;--expt-relaxed-constexpr")

# The checked and simulator instantiations keep their original contraction settings.
add_library(curf_sar_checked OBJECT sar/two_leg/checked_formation.cu)
set_target_properties(curf_sar_checked PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${CURF_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Shared
  CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES POSITION_INDEPENDENT_CODE YES)
target_compile_definitions(curf_sar_checked PRIVATE CURF_DSP_BUILD _GLIBCXX_USE_CXX11_ABI=1)
target_include_directories(curf_sar_checked PRIVATE "${PROJECT_SOURCE_DIR}/src/signal/detail"
  "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(curf_sar_checked PRIVATE curf_backend CUDA::cudart)
target_compile_options(curf_sar_checked PRIVATE
  --fmad=true --ftz=false --prec-div=true --prec-sqrt=true -lineinfo)

add_library(curf_sar SHARED sar/two_leg/image.cu $<TARGET_OBJECTS:curf_sar_checked>)
add_library(cuRF::sar ALIAS curf_sar)
target_include_directories(curf_sar PUBLIC "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/signal>")
set_target_properties(curf_sar PROPERTIES
  EXPORT_NAME sar OUTPUT_NAME curf_sar
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}"
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES
  CUDA_ARCHITECTURES "${CURF_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Shared
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES INSTALL_RPATH "$ORIGIN")
target_compile_definitions(curf_sar PRIVATE CURF_DSP_BUILD)
target_link_libraries(curf_sar PUBLIC cuRF::core
  PRIVATE cuRF::strict_math cuRF::internal CUDA::cufft)
# Keep the SAR runtime dependency private to the processing shared library.
target_link_libraries(curf_processing PRIVATE "$<BUILD_INTERFACE:$<TARGET_FILE:curf_sar>>")
add_dependencies(curf_processing curf_sar)
install(TARGETS curf_sar LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
add_library(curf_signal INTERFACE)
add_library(cuRF::signal ALIAS curf_signal)
set_target_properties(curf_signal PROPERTIES EXPORT_NAME signal)
target_compile_features(curf_signal INTERFACE cxx_std_20)
target_link_libraries(curf_signal INTERFACE cuRF::processing)
install(TARGETS curf_signal EXPORT cuRFTargets)
