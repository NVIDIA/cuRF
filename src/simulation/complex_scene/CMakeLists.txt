# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Complex-scene plugin: mesh scattering mechanisms whose equivalent-point carriers
# curf.simulation.stage.scatter projects for synthesis. It links the public SDK targets and the
# internal helpers (device buffers, JSON). Without the OptiX headers only its mesh library is built
# (meshes and scatterer tables); the tracer, PO and SBR are skipped, never failed.
set(CURF_OPTIX_INCLUDE_DIR "/opt/nvidia/OptiX-9.0.0/include"
  CACHE PATH "OptiX 9.0 SDK include directory for the complex-scene plugin")

# Mesh occlusion without the tracer (trace/unavailable/): the tracer library's public header
# (include/, <curf/simulation/complex_scene/mesh_occlusion.hpp>) over a library whose mesh check
# works and whose device calls report not_supported. Always built: without OptiX it stands in
# for cuRF::complex_scene_trace, so consumers (sea clutter) link that target in every build;
# with OptiX only its own test links it.
add_library(curf_complex_scene_occlusion_unavailable STATIC
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/trace/unavailable/mesh_occlusion_unavailable.cpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/trace/mesh_occlusion_check.cpp")
target_include_directories(curf_complex_scene_occlusion_unavailable
  PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(curf_complex_scene_occlusion_unavailable
  PUBLIC cuRF::common cuRF::contracts CUDA::cudart)
target_compile_options(curf_complex_scene_occlusion_unavailable PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>")
set_target_properties(curf_complex_scene_occlusion_unavailable PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

set(_complex_scene_cuda_architectures "${CURF_CUDA_ARCHITECTURES}")

# Shared compile settings of the static libraries below.
function(_complex_scene_library_settings target)
  target_compile_options(${target}
    PRIVATE
      "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>"
    PUBLIC
      "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math;-ffp-contract=off>"
      "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-fast-math,-ffp-contract=off>")
  set_target_properties(${target} PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
    CUDA_ARCHITECTURES "${_complex_scene_cuda_architectures}" CUDA_RUNTIME_LIBRARY Shared
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
endfunction()

# Mesh library, built with or without OptiX: OBJ and material ingest, procedural meshes, PO
# tiling, the PO material check (po/triangle_po.cpp), mesh poses and the scatterer-table carrier
# writer (carriers/mesh_rows.hpp). The
# plug-in's mesh model and table mechanism need only this, so table targets run in builds
# without the OptiX headers. Its sources are listed, not globbed: other mesh/ sources (such as
# mesh_materials.cpp, which checks materials with the PO solver) belong to the solver core.
set(_complex_scene_mesh_sources
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/mesh/mesh.cpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/mesh/materials.cpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/mesh/procedural.cpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/mesh/tiling.cpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/po/triangle_po.cpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/carriers/table_rows.cu")
add_library(curf_complex_scene_mesh STATIC ${_complex_scene_mesh_sources})
add_library(cuRF::complex_scene_mesh ALIAS curf_complex_scene_mesh)
target_include_directories(curf_complex_scene_mesh
  PUBLIC "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene")
target_link_libraries(curf_complex_scene_mesh
  PUBLIC cuRF::common cuRF::contracts cuRF::internal CUDA::cudart)
_complex_scene_library_settings(curf_complex_scene_mesh)

if(NOT EXISTS "${CURF_OPTIX_INCLUDE_DIR}/optix.h")
  message(STATUS
    "complex_scene: ${CURF_OPTIX_INCLUDE_DIR}/optix.h not found; the PO, SBR and scene "
    "solvers are not built (the plug-in keeps meshes and scatterer tables), mesh occlusion is "
    "the stub.")
  add_library(cuRF::complex_scene_trace ALIAS curf_complex_scene_occlusion_unavailable)
  return()
endif()

# Two static libraries, linked into the plugin and the unit tests (tests/complex_scene):
# the tracer library (trace/) and the solver core (PO and SBR) on top of it and of the mesh
# library above. Both use the plugin's CUDA architectures and arithmetic flags.
# OptiX device programs (trace/*.optix.cu) are compiled to OptiX IR, which the driver
# lowers for the actual GPU when the module is created; PTX input is rejected for the
# OptiX intrinsics. The IR targets the lowest listed
# architecture and is embedded as a byte-array header in the build directory.
set(_complex_scene_optix_architecture "")
foreach(_architecture IN LISTS _complex_scene_cuda_architectures)
  string(REGEX MATCH "^[0-9]+" _architecture_number "${_architecture}")
  if(_architecture_number AND (NOT _complex_scene_optix_architecture OR
                               _architecture_number LESS _complex_scene_optix_architecture))
    set(_complex_scene_optix_architecture "${_architecture_number}")
  endif()
endforeach()
if(NOT _complex_scene_optix_architecture)
  message(FATAL_ERROR
    "complex_scene: OptiX IR needs a numeric CUDA architecture; the plugin's list is "
    "'${_complex_scene_cuda_architectures}'.")
endif()
# nvcc uses its default host compiler unless the build names one.
set(_complex_scene_optix_host_compiler_options)
if(CMAKE_CUDA_HOST_COMPILER)
  set(_complex_scene_optix_host_compiler_options -ccbin "${CMAKE_CUDA_HOST_COMPILER}")
endif()
# The programs include trace headers and OptiX headers; any change rebuilds the IR.
file(GLOB _complex_scene_optix_dependencies CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/mesh/geometry.hpp" "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/mesh/mesh.hpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/trace/*.hpp"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/sbr/*.hpp"
  "${CURF_OPTIX_INCLUDE_DIR}/*.h" "${CURF_OPTIX_INCLUDE_DIR}/internal/*.h")
set(_complex_scene_optix_ir_dir "${CMAKE_CURRENT_BINARY_DIR}/optix_ir")
file(MAKE_DIRECTORY "${_complex_scene_optix_ir_dir}")
file(GLOB _complex_scene_optix_programs CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/trace/*.optix.cu" "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/sbr/*.optix.cu")
set(_complex_scene_optix_headers)
foreach(_program IN LISTS _complex_scene_optix_programs)
  # ${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/trace/programs.optix.cu -> complex_scene_programs_optix_ir.hpp defining kProgramsOptixIr.
  get_filename_component(_stem "${_program}" NAME_WE)
  string(SUBSTRING "${_stem}" 0 1 _stem_first)
  string(SUBSTRING "${_stem}" 1 -1 _stem_rest)
  string(TOUPPER "${_stem_first}" _stem_first)
  set(_ir "${_complex_scene_optix_ir_dir}/${_stem}.optixir")
  set(_header "${_complex_scene_optix_ir_dir}/complex_scene_${_stem}_optix_ir.hpp")
  add_custom_command(OUTPUT "${_ir}"
    COMMAND "${CMAKE_CUDA_COMPILER}" --optix-ir --std=c++20
      --fmad=false --ftz=false --prec-div=true --prec-sqrt=true
      ${_complex_scene_optix_host_compiler_options}
      --gpu-architecture=compute_${_complex_scene_optix_architecture}
      -I "${CURF_OPTIX_INCLUDE_DIR}" -I "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene"
      -I "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene"
      "${_program}" -o "${_ir}"
    DEPENDS "${_program}" ${_complex_scene_optix_dependencies}
    COMMENT "Compiling OptiX IR ${_stem}.optixir"
    VERBATIM)
  add_custom_command(OUTPUT "${_header}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${_ir}" "-DOUTPUT=${_header}"
      "-DSYMBOL=k${_stem_first}${_stem_rest}OptixIr"
      -P "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/trace/embed_optix_ir.cmake"
    DEPENDS "${_ir}" "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/trace/embed_optix_ir.cmake"
    VERBATIM)
  list(APPEND _complex_scene_optix_headers "${_header}")
endforeach()
# The generated headers alone, for source analysis (curf-auto-check) without a full build.
add_custom_target(curf_complex_scene_optix_ir DEPENDS ${_complex_scene_optix_headers})

# Tracer library: the OptiX tracers (one mesh, and scenes of rigid instances with one
# instance structure per frame), shared by the complex-scene solvers, and mesh occlusion for
# other plugins (sea clutter). Its only public include directory is include/, the one
# public header; the source root is private (the solver core exports it to its own users).
file(GLOB _complex_scene_trace_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/trace/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/trace/*.cu")
list(FILTER _complex_scene_trace_sources EXCLUDE REGEX "\\.optix\\.cu$")
add_library(curf_complex_scene_trace STATIC
  ${_complex_scene_trace_sources} ${_complex_scene_optix_headers})
add_library(cuRF::complex_scene_trace ALIAS curf_complex_scene_trace)
target_include_directories(curf_complex_scene_trace
  PUBLIC "${PROJECT_SOURCE_DIR}/include"
  PRIVATE "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene")
target_include_directories(curf_complex_scene_trace PRIVATE "${_complex_scene_optix_ir_dir}")
target_include_directories(curf_complex_scene_trace SYSTEM PRIVATE "${CURF_OPTIX_INCLUDE_DIR}")
target_link_libraries(curf_complex_scene_trace
  PUBLIC cuRF::common cuRF::contracts cuRF::internal CUDA::cudart
  PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
_complex_scene_library_settings(curf_complex_scene_trace)

file(GLOB _complex_scene_core_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/mesh/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/mesh/*.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/po/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/po/*.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/sbr/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/sbr/*.cu")
list(FILTER _complex_scene_core_sources EXCLUDE REGEX "\\.optix\\.cu$")
list(REMOVE_ITEM _complex_scene_core_sources ${_complex_scene_mesh_sources})
add_library(curf_complex_scene_core STATIC ${_complex_scene_core_sources})
add_library(cuRF::complex_scene_core ALIAS curf_complex_scene_core)
target_include_directories(curf_complex_scene_core PUBLIC "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene")
target_include_directories(curf_complex_scene_core SYSTEM PRIVATE "${CURF_OPTIX_INCLUDE_DIR}")
target_link_libraries(curf_complex_scene_core
  PUBLIC cuRF::complex_scene_mesh cuRF::complex_scene_trace cuRF::common cuRF::contracts
         cuRF::internal CUDA::cudart
  PRIVATE CUDA::cuda_driver ${CMAKE_DL_LIBS})
# The arithmetic flags are public so the tests evaluate their references the same way.
_complex_scene_library_settings(curf_complex_scene_core)


target_sources(curf_complex_scene_core PRIVATE
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/surface/sea_film_table.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/surface/surface_sampling.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/surface/surface_materials.cu"
  "${PROJECT_SOURCE_DIR}/src/simulation/complex_scene/carriers/equivalent_points.cu"
)
