# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# One C contract and one package root; source ownership follows the callable domains.
option(CURF_BUILD_SICD "Build native bounded SICD read/write" OFF)
option(CURF_BUILD_CPHD "Build native bounded CPHD read/write" OFF)
option(CURF_BUILD_CORE_TESTS "Build focused Core C/DLPack tests" OFF)
option(CURF_BUILD_IMAGE_FORMATION "Build the CPHD image-formation example" OFF)
option(CURF_BUILD_EXPERIMENTAL_BACKPROJECTION "Build experimental NVRadar midpoint kernels" OFF)
option(CURF_BUILD_BENCHMARKS "Build SAR diagnostic benchmarks" OFF)
set(CURF_IO_PROFILE_JSON "[]")
set(CURF_CORE_CAPABILITIES [=[ ["core", "bootstrap", "simulation"] ]=])
set(CURF_HAS_IO 0)
if(CURF_BUILD_CPHD)
  set(CURF_HAS_IO 1)
  set(CURF_CORE_CAPABILITIES [=[ ["core", "bootstrap", "simulation", "cphd"] ]=])
  set(CURF_IO_PROFILE_JSON [=[ ["cphd-1.1.0-uncompressed-fx-toa-host-read-write", "cphd-1.1.0-uncompressed-fx-toa-device-read-write", "cphd-support-arrays"] ]=])
endif()
set(CURF_HAS_SICD 0)
if(CURF_BUILD_SICD)
  set(CURF_HAS_SICD 1)
  string(REGEX REPLACE "\\][ ]*$" ", \"sicd\"]" CURF_CORE_CAPABILITIES
    "${CURF_CORE_CAPABILITIES}")
  set(_sicd_profile [=["sicd-1.3.0-monostatic", "sicd-1.4.0-monostatic-bistatic"]=])
  if(CURF_IO_PROFILE_JSON STREQUAL "[]")
    set(CURF_IO_PROFILE_JSON "[${_sicd_profile}]")
  else()
    string(REGEX REPLACE "\\][ ]*$" ", ${_sicd_profile}]" CURF_IO_PROFILE_JSON
      "${CURF_IO_PROFILE_JSON}")
  endif()
endif()
set(CURF_HAS_EXPERIMENTAL_BACKPROJECTION 0)
set(CURF_EXPERIMENTAL_BACKENDS_JSON "[]")
if(CURF_BUILD_EXPERIMENTAL_BACKPROJECTION)
  set(CURF_HAS_EXPERIMENTAL_BACKPROJECTION 1)
  set(CURF_EXPERIMENTAL_BACKENDS_JSON
    [=[["block_taylor_expanded_fused", "block_taylor_expanded_fused_phase_lut_vectorized"]]=])
endif()
set(CURF_SEMANTIC_REVISION 2)
file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/include/curf")
foreach(name IN ITEMS version features)
  configure_file("${PROJECT_SOURCE_DIR}/cmake/core/${name}.h.in"
    "${PROJECT_BINARY_DIR}/include/curf/${name}.h" @ONLY)
endforeach()
include("${PROJECT_SOURCE_DIR}/cmake/core/Contract.cmake")
curf_generate_contract()
configure_file("${PROJECT_SOURCE_DIR}/cmake/core/build-info.json.in"
  "${PROJECT_BINARY_DIR}/build-info.json" @ONLY)
install(FILES "${PROJECT_BINARY_DIR}/build-info.json" DESTINATION "${CMAKE_INSTALL_DATADIR}/curf")

add_library(curf_backend INTERFACE)
target_link_libraries(curf_backend INTERFACE matx::matx)
# The canonical DLPack contract must precede MatX's bundled compatibility header.
target_include_directories(curf_backend BEFORE INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/dlpack/include")

# One numerical planner, separate from either the imported cache or native
# caller-budgeted resource ownership. This private archive has no public ABI.
add_library(curf_compact_fft STATIC "${PROJECT_SOURCE_DIR}/src/signal/fft/compact_fft.cu")
set_target_properties(curf_compact_fft PROPERTIES POSITION_INDEPENDENT_CODE ON
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared
  CUDA_ARCHITECTURES "${CURF_CUDA_ARCHITECTURES}"
  CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(curf_compact_fft PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/signal/detail>")
target_link_libraries(curf_compact_fft PUBLIC CUDA::cufft)

add_library(curf_core SHARED
  "${PROJECT_SOURCE_DIR}/src/signal/fft/fft_plan.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spectral/reference_chirp.cpp"
  "${PROJECT_SOURCE_DIR}/src/coordinates/processing/fmcw_axes.cpp"
  "${PROJECT_SOURCE_DIR}/src/coordinates/processing/pulsed_axes.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/spectral/spectral.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/pulse_doppler/pulse_compression.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/pulse_doppler/pulse_compression_shape.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/pulse_doppler/pulse_compression_design.cu"
  "${PROJECT_SOURCE_DIR}/src/coordinates/processing/transform.cu"
  "${PROJECT_SOURCE_DIR}/src/coordinates/processing/surface.cu"
  "${PROJECT_SOURCE_DIR}/src/coordinates/processing/lattice.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/autofocus/phase_mapping.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/autofocus/autofocus.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/conditioning/conditioning.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/conditioning/complex_conditioning.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/conditioning/counted_gains.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/conditioning/power.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/conditioning/clutter.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/conditioning/notch.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/detection/cfar_calibration.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/detection/checked_cfar.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/detection/selection.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/detection/mapping.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/detection/grouping.cu"
  "${PROJECT_SOURCE_DIR}/src/io/packed_iq/packed_iq.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/mimo/tdm.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/mimo/ddm.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/mimo/snapshot.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/mimo/virtual_array.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/array_geometry.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/steering.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/covariance.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/eigensystem.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/angle_selection.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/music.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/residual.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/root_music.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/esprit.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/solver.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/spatial/beamforming.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/range_compression/range_compression.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/slant_plane.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/slant_plane.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/backprojection/accumulator.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/backprojection/adapters.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/backprojection/two_leg.cu")
target_link_libraries(curf_core PRIVATE curf_backend CUDA::cudart curf_compact_fft)
set_property(SOURCE "${PROJECT_SOURCE_DIR}/src/signal/sar/backprojection/adapters.cu"
  APPEND PROPERTY COMPILE_OPTIONS -Xcompiler=-frounding-math)

if(CURF_BUILD_EXPERIMENTAL_BACKPROJECTION)
  set(_experimental_bp "${PROJECT_SOURCE_DIR}/src/signal/sar/backprojection/experimental/formation.cu")
  target_sources(curf_core PRIVATE "${_experimental_bp}")
  set_property(SOURCE "${_experimental_bp}" APPEND PROPERTY COMPILE_OPTIONS -Xcompiler=-frounding-math)
endif()

add_library(curf ALIAS curf_core)
add_library(cuRF::core ALIAS curf_core)
add_library(cuRF::curf ALIAS curf_core)
file(GLOB _processing_bindings CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/common/processing/bindings/*.cpp"
  "${PROJECT_SOURCE_DIR}/src/coordinates/processing/bindings/*.cpp"
)
target_sources(curf_core PRIVATE ${_processing_bindings}
  "${PROJECT_SOURCE_DIR}/src/signal/conditioning/c_api/conditioning.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/autofocus/c_api/autofocus.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/autofocus/c_api/phase_mapping.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/backprojection/c_api/accumulator.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/backprojection/c_api/backprojection.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/c_api/sar_host.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/range_compression/c_api/range_compression.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/setup/c_api/sar_setup.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/window/c_api/window.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/window/c_api/window.cu"
  "${PROJECT_SOURCE_DIR}/src/common/processing/retirement.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/setup/setup.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/sar/backprojection/dispatch.cu"
  "${PROJECT_SOURCE_DIR}/src/signal/window/host.cpp"
  "${PROJECT_SOURCE_DIR}/src/signal/window/gpu.cu")
set_target_properties(curf_core PROPERTIES EXPORT_NAME core
  VERSION "${CURF_SDK_VERSION}" SOVERSION "${CURF_SDK_ABI_MAJOR}" INSTALL_RPATH "$ORIGIN")
foreach(target IN ITEMS curf_core)
  target_compile_features(${target} PRIVATE cxx_std_20 cuda_std_20)
  target_compile_definitions(${target} PRIVATE _GLIBCXX_USE_CXX11_ABI=1)
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=true;--ftz=false;--prec-div=true;--prec-sqrt=true;-lineinfo>")
  target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/include" "${PROJECT_BINARY_DIR}/include"
    "${PROJECT_SOURCE_DIR}/third_party/dlpack/include")
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON
    CXX_EXTENSIONS OFF CUDA_RUNTIME_LIBRARY Shared CXX_VISIBILITY_PRESET hidden
    CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
endforeach()
target_include_directories(curf_core PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>"
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/third_party/dlpack/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_link_libraries(curf_core PUBLIC CUDA::cudart
  PRIVATE curf_compact_fft CUDA::cufft CUDA::cublasLt CUDA::cusolver Threads::Threads)
target_link_options(curf_core PRIVATE "LINKER:-z,nodelete"
  "LINKER:--version-script=${PROJECT_SOURCE_DIR}/cmake/core/exports.map")
set_property(TARGET curf_core APPEND PROPERTY LINK_DEPENDS
  "${PROJECT_SOURCE_DIR}/cmake/core/exports.map")
install(TARGETS curf_core EXPORT cuRFTargets LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")

add_library(curf_capi_compat INTERFACE)
set_target_properties(curf_capi_compat PROPERTIES EXPORT_NAME curf)
target_link_libraries(curf_capi_compat INTERFACE curf_core)
add_library(curf_bootstrap INTERFACE)
add_library(cuRF::bootstrap ALIAS curf_bootstrap)
set_target_properties(curf_bootstrap PROPERTIES EXPORT_NAME bootstrap)
target_link_libraries(curf_bootstrap INTERFACE curf_core)
add_library(curf_matx_interop INTERFACE)
add_library(cuRF::matx ALIAS curf_matx_interop)
set_target_properties(curf_matx_interop PROPERTIES EXPORT_NAME matx)
target_compile_features(curf_matx_interop INTERFACE cxx_std_20 cuda_std_20)
target_link_libraries(curf_matx_interop INTERFACE curf_core matx::matx)
install(TARGETS curf_capi_compat curf_bootstrap EXPORT cuRFTargets)
install(TARGETS curf_matx_interop EXPORT cuRFMatXTargets)
install(EXPORT cuRFMatXTargets NAMESPACE cuRF:: DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cuRF")
install(FILES "${PROJECT_BINARY_DIR}/contract-manifest.txt" DESTINATION "${CMAKE_INSTALL_DATADIR}/curf")
install(DIRECTORY "${PROJECT_BINARY_DIR}/include/curf" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES third_party/dlpack/include/dlpack/dlpack.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/dlpack")
install(FILES third_party/dlpack/LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/curf/licenses/dlpack")

if(CURF_BUILD_CPHD)
  install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/curf/io/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/curf/io"
    FILES_MATCHING PATTERN "cphd*.h" PATTERN "cphd*.hpp")
  find_package(tinyxml2 11.0.0 EXACT CONFIG REQUIRED)
  add_library(curf_cphd SHARED
    "${PROJECT_SOURCE_DIR}/src/io/cphd/bindings/cphd.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/cphd/bindings/cphd_writer.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/cphd/reader.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/cphd/decode.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/cphd/sar_metadata.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/cphd/writer.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/cphd/device.cu")
  add_library(cuRF::cphd ALIAS curf_cphd)
  set_target_properties(curf_cphd PROPERTIES EXPORT_NAME cphd VERSION "${PROJECT_VERSION}"
    SOVERSION "${CURF_SDK_ABI_MAJOR}" CXX_VISIBILITY_PRESET hidden
    CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON CUDA_RUNTIME_LIBRARY Shared
    CXX_EXTENSIONS OFF INSTALL_RPATH "$ORIGIN")
  target_compile_features(curf_cphd PRIVATE cxx_std_20 cuda_std_20)
  target_include_directories(curf_cphd PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(curf_cphd PUBLIC curf_core
    PRIVATE tinyxml2::tinyxml2 CUDA::cudart curf_backend)
  target_compile_definitions(curf_cphd PRIVATE _GLIBCXX_USE_CXX11_ABI=1)
  target_compile_options(curf_cphd PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=true;--ftz=false;--prec-div=true;--prec-sqrt=true;-lineinfo>")
  set_property(SOURCE "${PROJECT_SOURCE_DIR}/src/io/cphd/writer.cpp" APPEND PROPERTY COMPILE_OPTIONS -frounding-math)
  target_link_options(curf_cphd PRIVATE "LINKER:-z,nodelete"
    "LINKER:--version-script=${PROJECT_SOURCE_DIR}/cmake/core/io_exports.map")
  set_property(TARGET curf_cphd APPEND PROPERTY LINK_DEPENDS "${PROJECT_SOURCE_DIR}/cmake/core/io_exports.map")
  install(TARGETS curf_cphd EXPORT cuRFTargets LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()

if(CURF_BUILD_SICD)
  find_package(tinyxml2 11.0.0 EXACT CONFIG REQUIRED)
  add_library(curf_sicd SHARED
    "${PROJECT_SOURCE_DIR}/src/io/sicd/c_api.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/sicd/slant_plane.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/sicd/device.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/sicd/host.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/sicd/metadata.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/sicd/nitf.cpp"
    "${PROJECT_SOURCE_DIR}/src/io/sicd/product_metadata.cpp")
  add_library(cuRF::sicd ALIAS curf_sicd)
  # Keep the exact tinyxml2 headers ahead of shared dependency-prefix headers.
  set_target_properties(curf_sicd PROPERTIES EXPORT_NAME sicd VERSION "${PROJECT_VERSION}"
    SOVERSION "${CURF_SDK_ABI_MAJOR}" CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON CXX_EXTENSIONS OFF NO_SYSTEM_FROM_IMPORTED ON INSTALL_RPATH "$ORIGIN")
  target_compile_features(curf_sicd PRIVATE cxx_std_20)
  target_include_directories(curf_sicd PRIVATE "${PROJECT_SOURCE_DIR}/src")
  target_link_libraries(curf_sicd PUBLIC curf_core
    PRIVATE tinyxml2::tinyxml2 CUDA::cudart CCCL::libcudacxx)
  target_compile_definitions(curf_sicd PRIVATE _GLIBCXX_USE_CXX11_ABI=1)
  target_compile_options(curf_sicd PRIVATE -frounding-math)
  set(_sicd_exports "${PROJECT_SOURCE_DIR}/cmake/core/sicd_exports.map")
  target_link_options(curf_sicd PRIVATE "LINKER:-z,nodelete" "LINKER:--version-script=${_sicd_exports}")
  set_property(TARGET curf_sicd APPEND PROPERTY LINK_DEPENDS "${_sicd_exports}")
  install(TARGETS curf_sicd EXPORT cuRFTargets LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  install(DIRECTORY examples/core/sicd DESTINATION "${CMAKE_INSTALL_DATADIR}/curf/examples/core"
    PATTERN "build*" EXCLUDE)
  install(FILES tests/processing/sicd_fixture.py
    DESTINATION "${CMAKE_INSTALL_DATADIR}/curf/examples/core/sicd/sample")
  install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/curf/io/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/curf/io"
    FILES_MATCHING PATTERN "sicd*.h" PATTERN "sicd*.hpp")
endif()

if(CURF_BUILD_CPHD)
  install(DIRECTORY examples/core/sar
    DESTINATION "${CMAKE_INSTALL_DATADIR}/curf/examples/core"
    PATTERN "data" EXCLUDE PATTERN "build*" EXCLUDE)
  install(FILES tests/processing/image_formation_fixture.py tests/processing/cphd_scene_fixture.py
    DESTINATION "${CMAKE_INSTALL_DATADIR}/curf/examples/core/sar/sample")
endif()

install(DIRECTORY examples/core/pulse-doppler
    examples/core/fmcw-range-doppler
  DESTINATION "${CMAKE_INSTALL_DATADIR}/curf/examples/core"
  PATTERN "build*" EXCLUDE)

install(FILES cmake/core/dependencies.json DESTINATION "${CMAKE_INSTALL_DATADIR}/curf")

# Keep the Markdown reading order usable in a relocated SDK. Code evidence is linked to
# its reviewed source revision; public header links resolve to the installed headers.
set(CURF_DOCUMENTATION_REVISION "${CURF_BUILD_REVISION}")
if(CURF_DOCUMENTATION_REVISION STREQUAL "unknown")
  execute_process(COMMAND git rev-parse HEAD WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE CURF_DOCUMENTATION_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _curf_revision_result ERROR_QUIET)
  if(NOT _curf_revision_result EQUAL 0)
    set(CURF_DOCUMENTATION_REVISION main)
  endif()
endif()
# Install the release-facing Markdown sections.
set(CURF_RELEASE_DOCS "^docs/(index[.]md$|(tutorials|how-to|reference|explanation)/)")
configure_file(cmake/core/InstallMarkdown.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/InstallCoreMarkdown.cmake" @ONLY)
install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/InstallCoreMarkdown.cmake")
