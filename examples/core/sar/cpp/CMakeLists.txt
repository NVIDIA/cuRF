# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set_source_files_properties(main.cpp autofocus.cpp PROPERTIES LANGUAGE CUDA)
add_executable(curf_image_formation main.cpp)
add_executable(curf_image_autofocus autofocus.cpp)
foreach(example IN ITEMS curf_image_formation curf_image_autofocus)
    target_compile_features(${example} PRIVATE cuda_std_20)
    set_target_properties(${example} PROPERTIES
        CUDA_EXTENSIONS OFF CUDA_RUNTIME_LIBRARY Shared
        RUNTIME_OUTPUT_DIRECTORY "${CURF_EXAMPLE_OUTPUT_DIR}")
    # NVCC emits GNU line directives and the host sees pragmas from MatX headers.
    target_compile_options(${example} PRIVATE -Xcompiler=-Wall,-Wextra,-Werror,-Wno-unknown-pragmas)
    target_include_directories(${example} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
    target_link_libraries(${example} PRIVATE cuRF::core cuRF::cphd CUDA::cudart CUDA::nvtx3 cuRF::matx)
endforeach()

if(TARGET cuRF::sicd)
    target_link_libraries(curf_image_formation PRIVATE cuRF::sicd)
endif()
