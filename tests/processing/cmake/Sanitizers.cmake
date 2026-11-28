# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Register instrumentation for the numerical targets declared by tests/CMakeLists.txt.
find_program(CURF_COMPUTE_SANITIZER NAMES compute-sanitizer
    HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)
foreach(_tool IN ITEMS memcheck racecheck initcheck synccheck)
    set(_extra)
    set(_ordering_args)
    if(_tool STREQUAL "initcheck")
        # API-memory checking can synchronize graph launches and asynchronous copies.
        # Keep it for numerical suites; separately instrument the blocked-stream proofs.
        set(_ordering_args --skip-ordering)
        foreach(_family IN ITEMS capture accumulator)
            add_test(NAME curf.${_family}_ordering_initcheck
                COMMAND "${CURF_COMPUTE_SANITIZER}" --tool initcheck
                    --check-api-memory-access no --error-exitcode 86
                    "$<TARGET_FILE:curf_${_family}_tests>" --ordering-only)
            set_tests_properties(curf.${_family}_ordering_initcheck PROPERTIES LABELS sanitizer TIMEOUT 180)
        endforeach()
    endif()
    if(_tool STREQUAL "memcheck")
        set(_extra --leak-check full)
        add_test(NAME curf.accumulator_retirement_memcheck
            COMMAND "${CURF_COMPUTE_SANITIZER}" --tool memcheck --leak-check full --error-exitcode 86
                "$<TARGET_FILE:curf_accumulator_retirement>")
        set_tests_properties(curf.accumulator_retirement_memcheck PROPERTIES LABELS sanitizer TIMEOUT 60)
    endif()
    add_test(NAME curf.surface_${_tool}
        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${_tool} ${_extra} --error-exitcode 86
            "$<TARGET_FILE:curf_surface_tests>")
    set_tests_properties(curf.surface_${_tool} PROPERTIES LABELS sanitizer TIMEOUT 120)
    add_test(NAME curf.capture_${_tool}
        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${_tool} ${_extra} --error-exitcode 86
            "$<TARGET_FILE:curf_capture_tests>" --memory-tools ${_ordering_args})
    set_tests_properties(curf.capture_${_tool} PROPERTIES LABELS sanitizer TIMEOUT 180)
    add_test(NAME curf.phase_mapping_${_tool}
        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${_tool} ${_extra} --error-exitcode 86
            "$<TARGET_FILE:curf_phase_mapping_tests>")
    set_tests_properties(curf.phase_mapping_${_tool} PROPERTIES LABELS sanitizer TIMEOUT 120)
    add_test(NAME curf.lattice_${_tool}
        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${_tool} ${_extra} --error-exitcode 86
            "$<TARGET_FILE:curf_lattice_tests>")
    set_tests_properties(curf.lattice_${_tool} PROPERTIES LABELS sanitizer TIMEOUT 120)
    add_test(NAME curf.autofocus_${_tool}
        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${_tool} ${_extra} --error-exitcode 86
            "$<TARGET_FILE:curf_autofocus_tests>")
    set_tests_properties(curf.autofocus_${_tool} PROPERTIES LABELS sanitizer TIMEOUT 180)
    add_test(NAME curf.conditioning_${_tool}
        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${_tool} ${_extra} --error-exitcode 86
            "$<TARGET_FILE:curf_conditioning_tests>")
    set_tests_properties(curf.conditioning_${_tool} PROPERTIES LABELS sanitizer TIMEOUT 120)
    add_test(NAME curf.accumulator_${_tool}
        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${_tool} ${_extra} --error-exitcode 86
            "$<TARGET_FILE:curf_accumulator_tests>" ${_ordering_args})
    set_tests_properties(curf.accumulator_${_tool} PROPERTIES LABELS sanitizer TIMEOUT 180)
    add_test(NAME curf.sanitizer_${_tool}
        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${_tool} ${_extra} --error-exitcode 86
            "$<TARGET_FILE:curf_sar_tests>" --memory-tools)
    add_test(NAME curf.window_sanitizer_${_tool}
        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${_tool} ${_extra} --error-exitcode 86
            "$<TARGET_FILE:curf_sar_qualification>")
    if(_tool STREQUAL "racecheck")
        # Racecheck can hang with concurrent streams when CUDA kernel-code loading is lazy.
        # Load code eagerly for this sweep, retaining the overlapping C/C++ numerical calls.
        # Preserve the complete numerical sweep per backend, while retiring the sanitizer's
        # address/stream tracking between processes instead of accumulating all effective-centre profiles.
        # Keep these cases in sync with the selector list in test_backprojection_backends.cpp.
        set(_racecheck_backends
            direct_fp64 direct_mixed direct_fp64_phase_lut direct_mixed_phase_lut
            direct_fp32 direct_fp32_phase_lut direct_compensated_phase_lut block_taylor_fast)
        if(CURF_BUILD_EXPERIMENTAL_BACKPROJECTION)
            list(APPEND _racecheck_backends
                block_taylor_expanded_fused block_taylor_expanded_fused_phase_lut_vectorized)
        endif()
        foreach(_backend IN LISTS _racecheck_backends)
            if(_backend STREQUAL "block_taylor_fast")
                # Isolate the long MatX TaylorFast cases.
                foreach(_case RANGE 0 6)
                    add_test(NAME curf.backprojection_racecheck_${_backend}_${_case}
                        COMMAND "${CURF_COMPUTE_SANITIZER}" --tool racecheck
                            --error-exitcode 86 "$<TARGET_FILE:curf_backprojection_tests>"
                            --backend ${_backend} --case ${_case})
                    set_tests_properties(curf.backprojection_racecheck_${_backend}_${_case}
                        PROPERTIES LABELS sanitizer RUN_SERIAL TRUE TIMEOUT 180
                        ENVIRONMENT "CUDA_MODULE_LOADING=EAGER")
                endforeach()
            else()
                add_test(NAME curf.backprojection_racecheck_${_backend}
                    COMMAND "${CURF_COMPUTE_SANITIZER}" --tool racecheck --error-exitcode 86
                        "$<TARGET_FILE:curf_backprojection_tests>" --backend ${_backend})
                set_tests_properties(curf.backprojection_racecheck_${_backend} PROPERTIES
                    LABELS sanitizer RUN_SERIAL TRUE TIMEOUT 180
                    ENVIRONMENT "CUDA_MODULE_LOADING=EAGER")
            endif()
        endforeach()
    else()
        add_test(NAME curf.backprojection_sanitizer_${_tool}
            COMMAND "${CURF_COMPUTE_SANITIZER}" --tool ${_tool} ${_extra} --error-exitcode 86
                "$<TARGET_FILE:curf_backprojection_tests>")
        set_tests_properties(curf.backprojection_sanitizer_${_tool} PROPERTIES
            LABELS sanitizer RUN_SERIAL TRUE TIMEOUT 180)
    endif()
    set_tests_properties(curf.sanitizer_${_tool} curf.window_sanitizer_${_tool} PROPERTIES
        LABELS sanitizer RUN_SERIAL TRUE TIMEOUT 180)
endforeach()
