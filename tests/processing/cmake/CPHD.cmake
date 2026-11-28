# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Optional I/O targets, bounded fixtures and public example qualification.
set(_cphd_fixtures "${cuRF_BINARY_DIR}/cphd-fixtures")
add_test(NAME curf.cphd_fixtures COMMAND "${Python3_EXECUTABLE}"
    "${cuRF_SOURCE_DIR}/tests/processing/cphd_fixture.py" "${_cphd_fixtures}")
set_tests_properties(curf.cphd_fixtures PROPERTIES FIXTURES_SETUP cphd_files)
add_executable(curf_cphd_c test_cphd.c)
set_target_properties(curf_cphd_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_link_libraries(curf_cphd_c PRIVATE cuRF::cphd)
add_executable(curf_cphd_cpp test_cphd.cpp)
target_compile_features(curf_cphd_cpp PRIVATE cxx_std_20)
target_link_libraries(curf_cphd_cpp PRIVATE cuRF::cphd CUDA::cuda_driver Threads::Threads)
foreach(_language IN ITEMS c cpp)
    target_compile_options(curf_cphd_${_language} PRIVATE -Wall -Wextra -Werror -pedantic-errors)
endforeach()
add_test(NAME curf.cphd_c COMMAND curf_cphd_c "${_cphd_fixtures}/valid.cphd" "${_cphd_fixtures}/sar_valid.cphd")
add_test(NAME curf.cphd_cpp COMMAND curf_cphd_cpp "${_cphd_fixtures}")
set_tests_properties(curf.cphd_c curf.cphd_cpp PROPERTIES FIXTURES_REQUIRED cphd_files)
add_executable(curf_cphd_device_c test_cphd_device.c)
set_target_properties(curf_cphd_device_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_compile_options(curf_cphd_device_c PRIVATE -Wall -Wextra -Werror -pedantic-errors)
target_link_libraries(curf_cphd_device_c PRIVATE cuRF::cphd CUDA::cudart)
add_test(NAME curf.cphd_device_c COMMAND curf_cphd_device_c "${_cphd_fixtures}/valid.cphd")
set_tests_properties(curf.cphd_device_c PROPERTIES FIXTURES_REQUIRED cphd_files)
add_executable(curf_cphd_device test_cphd_device.cpp)
target_compile_features(curf_cphd_device PRIVATE cxx_std_20)
target_include_directories(curf_cphd_device PRIVATE "${cuRF_SOURCE_DIR}")
target_link_libraries(curf_cphd_device PRIVATE cuRF::cphd CUDA::cudart CUDA::cuda_driver)
target_compile_options(curf_cphd_device PRIVATE -Wall -Wextra -Werror -pedantic-errors)
add_test(NAME curf.cphd_device COMMAND curf_cphd_device "${_cphd_fixtures}")
set_tests_properties(curf.cphd_device PROPERTIES FIXTURES_REQUIRED cphd_files)
foreach(_tool IN ITEMS memcheck racecheck initcheck synccheck)
    set(_extra)
    if(_tool STREQUAL "memcheck")
        set(_extra --leak-check full)
    endif()
    add_test(NAME curf.cphd_device_${_tool} COMMAND "${CURF_COMPUTE_SANITIZER}"
        --tool ${_tool} ${_extra} --error-exitcode 86
        $<TARGET_FILE:curf_cphd_device> "${_cphd_fixtures}")
    set_tests_properties(curf.cphd_device_${_tool} PROPERTIES
        FIXTURES_REQUIRED cphd_files LABELS sanitizer TIMEOUT 120)
endforeach()
add_test(NAME curf.cphd_scene_fixtures COMMAND "${Python3_EXECUTABLE}"
    "${cuRF_SOURCE_DIR}/tests/processing/cphd_scene_fixture.py" "${_cphd_fixtures}")
set_tests_properties(curf.cphd_scene_fixtures PROPERTIES FIXTURES_SETUP cphd_scene_files)
if(TARGET cuRF::sicd)
    set(_slant_fixture "${cuRF_BINARY_DIR}/slant-plane-host-fixture")
    add_test(NAME curf.cphd_slant_plane_fixture
        COMMAND "${Python3_EXECUTABLE}" "${cuRF_SOURCE_DIR}/tests/processing/qualify_slant_plane.py"
            --fixture-only --work "${_slant_fixture}")
    set_tests_properties(curf.cphd_slant_plane_fixture PROPERTIES
        FIXTURES_SETUP cphd_slant_plane_file LABELS "processing;host;sicd")
    add_executable(curf_slant_plane_c test_slant_plane_c.c)
    set_target_properties(curf_slant_plane_c PROPERTIES
        C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_compile_options(curf_slant_plane_c PRIVATE -Wall -Wextra -Werror -pedantic-errors)
    target_link_libraries(curf_slant_plane_c PRIVATE cuRF::cphd cuRF::sicd)
    add_test(NAME curf.cphd_slant_plane_c COMMAND curf_slant_plane_c "${_slant_fixture}/late.cphd")
    set_tests_properties(curf.cphd_slant_plane_c PROPERTIES
        FIXTURES_REQUIRED cphd_slant_plane_file LABELS "processing;host;sicd")
endif()
if(TARGET curf_image_formation)
    if(TARGET cuRF::sicd)
        add_test(NAME curf.cphd_slant_plane
            COMMAND "${Python3_EXECUTABLE}" "${cuRF_SOURCE_DIR}/tests/processing/qualify_slant_plane.py"
                --formation $<TARGET_FILE:curf_image_formation>
                --work "${cuRF_BINARY_DIR}/slant-plane-fixtures")
        set_tests_properties(curf.cphd_slant_plane PROPERTIES
            LABELS "processing;gpu;sicd" TIMEOUT 180)
        foreach(_tool IN ITEMS memcheck racecheck initcheck synccheck)
            set(_slant_tool_args --tool ${_tool} --error-exitcode 86)
            if(_tool STREQUAL "memcheck")
                list(APPEND _slant_tool_args --leak-check full)
            endif()
            add_test(NAME curf.cphd_slant_plane_${_tool}
                COMMAND "${CURF_COMPUTE_SANITIZER}" ${_slant_tool_args}
                    $<TARGET_FILE:curf_image_formation>
                    --input "${_slant_fixture}/late.cphd" --output "${_slant_fixture}/${_tool}"
                    --output-format sicd --pulses 64 --size 32 --row-spacing .85
                    --column-spacing 1 --overwrite)
            set_tests_properties(curf.cphd_slant_plane_${_tool} PROPERTIES
                FIXTURES_REQUIRED cphd_slant_plane_file LABELS sanitizer TIMEOUT 120)
        endforeach()
        if(CURF_SICD_INTEROP_PYTHON)
            add_test(NAME curf.cphd_slant_plane_interop
                COMMAND "${CURF_SICD_INTEROP_PYTHON}"
                    "${cuRF_SOURCE_DIR}/tests/processing/qualify_slant_plane.py"
                    --formation $<TARGET_FILE:curf_image_formation> --oracle
                    --work "${cuRF_BINARY_DIR}/slant-plane-interop-fixtures")
            set_tests_properties(curf.cphd_slant_plane_interop PROPERTIES
                LABELS "processing;gpu;sicd" TIMEOUT 180)
        endif()
    endif()
    add_test(NAME curf.image_formation COMMAND "${Python3_EXECUTABLE}"
        "${cuRF_SOURCE_DIR}/tests/processing/qualify_image_formation.py"
        --executable $<TARGET_FILE:curf_image_autofocus>
        --formation $<TARGET_FILE:curf_image_formation>
        --work "${cuRF_BINARY_DIR}/image-formation-fixtures")
    set_tests_properties(curf.image_formation PROPERTIES
        TIMEOUT 180 FIXTURES_SETUP image_formation_scene)
    foreach(_tool IN ITEMS memcheck racecheck initcheck synccheck)
        set(_image_tool_args --tool ${_tool} --error-exitcode 86)
        if(_tool STREQUAL "memcheck")
            list(APPEND _image_tool_args --leak-check full)
        endif()
        add_test(NAME curf.image_formation_${_tool}
            COMMAND "${CURF_COMPUTE_SANITIZER}" ${_image_tool_args}
                $<TARGET_FILE:curf_image_autofocus>
                --input "${cuRF_BINARY_DIR}/image-formation-fixtures/corrupt.cphd"
                --output "${cuRF_BINARY_DIR}/image-formation-fixtures/${_tool}"
                --pulses 128 --size 128 --spacing 16 --auxiliary-rows 64
                --scatterers 5 --backend block_taylor_fast)
        set_tests_properties(curf.image_formation_${_tool} PROPERTIES
            FIXTURES_REQUIRED image_formation_scene LABELS sanitizer TIMEOUT 180)
    endforeach()
endif()
if(TARGET curf_cphd_sar_c)
    add_test(NAME curf.cphd_image COMMAND "${Python3_EXECUTABLE}"
        "${cuRF_SOURCE_DIR}/tests/processing/qualify_cphd_image.py"
        --c-executable $<TARGET_FILE:curf_cphd_sar_c>
        --cpp-executable $<TARGET_FILE:curf_cphd_sar_cpp>
        --file "${_cphd_fixtures}/scene.cphd" --grid "${_cphd_fixtures}/scene.grid"
        --fixture-refusals)
    set_tests_properties(curf.cphd_image PROPERTIES FIXTURES_REQUIRED cphd_scene_files)
    add_test(NAME curf.cphd_image_optimized COMMAND "${Python3_EXECUTABLE}"
        "${cuRF_SOURCE_DIR}/tests/processing/qualify_cphd_image.py"
        --c-executable $<TARGET_FILE:curf_cphd_sar_c>
        --cpp-executable $<TARGET_FILE:curf_cphd_sar_cpp>
        --file "${_cphd_fixtures}/scene.cphd" --grid "${_cphd_fixtures}/scene.grid"
        --backend block_taylor_fast --fft-length 64 --fixture-refusals)
    set_tests_properties(curf.cphd_image_optimized PROPERTIES FIXTURES_REQUIRED cphd_scene_files)
    foreach(_backend IN ITEMS direct_fp64 block_taylor_two_leg_fp64)
        if(_backend STREQUAL "direct_fp64")
            set(_test_name curf.cphd_image_tx_rx_direct_fp64)
            set(_selection --fft-length 63)
        else()
            set(_test_name curf.cphd_image_tx_rx_block_taylor_two_leg_fp64)
            set(_selection --fft-length 64 --first 1 --count 7)
        endif()
        add_test(NAME ${_test_name} COMMAND "${Python3_EXECUTABLE}"
            "${cuRF_SOURCE_DIR}/tests/processing/qualify_cphd_image.py"
            --c-executable $<TARGET_FILE:curf_cphd_sar_c>
            --cpp-executable $<TARGET_FILE:curf_cphd_sar_cpp>
            --file "${_cphd_fixtures}/scene_separate.cphd" --grid "${_cphd_fixtures}/scene.grid"
            --explicit-tx-rx --backend "${_backend}" ${_selection} --fixture-refusals)
        set_tests_properties(${_test_name} PROPERTIES
            FIXTURES_REQUIRED cphd_scene_files)
    endforeach()
endif()
add_test(NAME curf.cphd_installed_sdk
    COMMAND "${Python3_EXECUTABLE}" "${cuRF_SOURCE_DIR}/tests/processing/verify_cphd_sdk.py"
        --build "${cuRF_BINARY_DIR}" --source "${cuRF_SOURCE_DIR}"
        --cmake "${CMAKE_COMMAND}" --ctest "${CMAKE_CTEST_COMMAND}"
        --datadir "${CMAKE_INSTALL_DATADIR}"
        "--matx-package=${MatX_DIR}" "--cccl-package=${CCCL_DIR}")
set_tests_properties(curf.cphd_installed_sdk PROPERTIES FIXTURES_REQUIRED "cphd_files;cphd_scene_files"
    RUN_SERIAL TRUE TIMEOUT 300)

add_executable(curf_cphd_profiles test_cphd_profiles.cpp)
target_compile_features(curf_cphd_profiles PRIVATE cxx_std_20)
target_include_directories(curf_cphd_profiles PRIVATE "${cuRF_SOURCE_DIR}")
target_link_libraries(curf_cphd_profiles PRIVATE cuRF::cphd CUDA::cudart)
target_compile_options(curf_cphd_profiles PRIVATE -Wall -Wextra -Werror -pedantic-errors)
add_test(NAME curf.cphd_profiles COMMAND curf_cphd_profiles "${_cphd_fixtures}")
set_tests_properties(curf.cphd_profiles PROPERTIES FIXTURES_REQUIRED cphd_files)

add_executable(curf_cphd_metadata test_cphd_metadata.cpp)
target_compile_features(curf_cphd_metadata PRIVATE cxx_std_20)
target_include_directories(curf_cphd_metadata PRIVATE "${cuRF_SOURCE_DIR}")
target_link_libraries(curf_cphd_metadata PRIVATE cuRF::cphd CUDA::cudart)
target_compile_options(curf_cphd_metadata PRIVATE -Wall -Wextra -Werror -pedantic-errors)
add_test(NAME curf.cphd_metadata COMMAND curf_cphd_metadata "${_cphd_fixtures}")
set_tests_properties(curf.cphd_metadata PROPERTIES FIXTURES_REQUIRED cphd_files)

add_executable(curf_cphd_authoring test_cphd_authoring.cpp)
target_compile_features(curf_cphd_authoring PRIVATE cxx_std_20)
target_include_directories(curf_cphd_authoring PRIVATE "${cuRF_SOURCE_DIR}")
target_link_libraries(curf_cphd_authoring PRIVATE cuRF::cphd CUDA::cudart)
target_compile_options(curf_cphd_authoring PRIVATE -Wall -Wextra -Werror -pedantic-errors)
add_test(NAME curf.cphd_authoring COMMAND curf_cphd_authoring "${_cphd_fixtures}")
set_tests_properties(curf.cphd_authoring PROPERTIES FIXTURES_REQUIRED cphd_files)
add_test(NAME curf.cphd_authoring_host COMMAND curf_cphd_authoring "${_cphd_fixtures}" --host-only)
set_tests_properties(curf.cphd_authoring_host PROPERTIES FIXTURES_REQUIRED cphd_files)

set(CURF_CPHD_INTEROP_PYTHON "" CACHE FILEPATH "Python with SARkit/numpy/lxml for independent CPHD interoperability")
if(CURF_CPHD_INTEROP_PYTHON)
    add_test(NAME curf.cphd_interoperability
        COMMAND "${CURF_CPHD_INTEROP_PYTHON}" "${cuRF_SOURCE_DIR}/tests/processing/qualify_cphd_authoring.py"
            --fixtures "${_cphd_fixtures}" --executable $<TARGET_FILE:curf_cphd_authoring>)
    set_tests_properties(curf.cphd_interoperability PROPERTIES FIXTURES_REQUIRED cphd_files LABELS interoperability)
    add_test(NAME curf.cphd_compatibility
        COMMAND "${CURF_CPHD_INTEROP_PYTHON}" "${cuRF_SOURCE_DIR}/tests/processing/test_cphd_compat.py"
            --fixtures "${_cphd_fixtures}" --library $<TARGET_FILE:curf_cphd>
            --contract "${cuRF_BINARY_DIR}/include/curf/contract.h")
    set_tests_properties(curf.cphd_compatibility PROPERTIES
        FIXTURES_REQUIRED cphd_files LABELS interoperability TIMEOUT 180)

endif()
add_executable(curf_cphd_authoring_c test_cphd_authoring.c)
set_target_properties(curf_cphd_authoring_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_compile_options(curf_cphd_authoring_c PRIVATE -Wall -Wextra -Werror -pedantic-errors)
target_link_libraries(curf_cphd_authoring_c PRIVATE cuRF::cphd)
add_test(NAME curf.cphd_authoring_c COMMAND curf_cphd_authoring_c
    "${_cphd_fixtures}/author_CI4_TOA_1.cphd" "${_cphd_fixtures}/c11-written.cphd")
set_tests_properties(curf.cphd_authoring_c PROPERTIES FIXTURES_REQUIRED cphd_files)

foreach(_tool IN ITEMS memcheck racecheck initcheck synccheck)
    set(_extra)
    if(_tool STREQUAL "memcheck")
        set(_extra --leak-check full)
    endif()
    add_test(NAME curf.cphd_authoring_${_tool} COMMAND "${CURF_COMPUTE_SANITIZER}"
        --tool ${_tool} ${_extra} --error-exitcode 86
        $<TARGET_FILE:curf_cphd_authoring> "${_cphd_fixtures}")
    set_tests_properties(curf.cphd_authoring_${_tool} PROPERTIES
        FIXTURES_REQUIRED cphd_files LABELS sanitizer TIMEOUT 120)
    add_test(NAME curf.cphd_profiles_${_tool} COMMAND "${CURF_COMPUTE_SANITIZER}"
        --tool ${_tool} ${_extra} --error-exitcode 86
        $<TARGET_FILE:curf_cphd_profiles> "${_cphd_fixtures}")
    set_tests_properties(curf.cphd_profiles_${_tool} PROPERTIES
        FIXTURES_REQUIRED cphd_files LABELS sanitizer TIMEOUT 120)
endforeach()
