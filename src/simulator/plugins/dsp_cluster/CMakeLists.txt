# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The stage implementation is shared by the plug-in and direct executor tests.
add_library(curf_dsp_cluster_stage STATIC src/stage_cluster.cu)
set_target_properties(curf_dsp_cluster_stage PROPERTIES
  CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES CUDA_EXTENSIONS NO
  CUDA_ARCHITECTURES "${CURF_CUDA_ARCHITECTURES}" CUDA_RUNTIME_LIBRARY Shared
  CUDA_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE YES)
target_link_libraries(curf_dsp_cluster_stage PUBLIC cuRF::runtime
  PRIVATE cuRF::processing cuRF::internal cuRF::contracts CUDA::cudart)
target_compile_options(curf_dsp_cluster_stage PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;-Xcompiler=-Wall,-Wextra,-Wpedantic,-fno-fast-math,-ffp-contract=off>")
curf_add_plugin(curf_dsp_cluster_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.dsp_cluster SOURCES plugin_entry.cpp
  LINK_LIBRARIES curf_dsp_cluster_stage)
