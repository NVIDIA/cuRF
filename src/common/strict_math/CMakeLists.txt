# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# This target applies arithmetic requirements only to translation units that link it: no contraction, flush-to-zero or
# approximate division and square root, so host and GPU binary64 evaluations round alike.
# Fast-math is rejected instead of silently changed.
foreach(_curf_strict_flags IN ITEMS CMAKE_CXX_FLAGS CMAKE_CUDA_FLAGS
    CMAKE_CXX_FLAGS_DEBUG CMAKE_CXX_FLAGS_RELEASE CMAKE_CXX_FLAGS_RELWITHDEBINFO
    CMAKE_CXX_FLAGS_MINSIZEREL CMAKE_CUDA_FLAGS_DEBUG CMAKE_CUDA_FLAGS_RELEASE
    CMAKE_CUDA_FLAGS_RELWITHDEBINFO CMAKE_CUDA_FLAGS_MINSIZEREL)
  if("${${_curf_strict_flags}}" MATCHES "(^|[ ;])(-ffast-math|-Ofast|--?use_fast_math)([ ;]|$)")
    message(FATAL_ERROR "cuRF::strict_math rejects fast-math in ${_curf_strict_flags}.")
  endif()
endforeach()

add_library(curf_strict_math INTERFACE)
add_library(cuRF::strict_math ALIAS curf_strict_math)
set_target_properties(curf_strict_math PROPERTIES EXPORT_NAME strict_math)
target_link_libraries(curf_strict_math INTERFACE cuRF::common)
target_compile_options(curf_strict_math INTERFACE
  "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-ffp-contract=off>"
  "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false>"
  "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--ftz=false>"
  "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--prec-div=true>"
  "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--prec-sqrt=true>"
  "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-ffp-contract=off>")
install(TARGETS curf_strict_math EXPORT cuRFTargets)
