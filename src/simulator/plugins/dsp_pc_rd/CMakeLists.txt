# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The PD pulse-compression and range-Doppler stages over the PC/RD cores
# (cuRF::dsp). The stages read any bound waveform and timeline through their
# interfaces; the radio library derives the shared PD axes from them.
curf_add_plugin(curf_dsp_pc_rd_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.dsp_pc_rd SOURCES ${PROJECT_SOURCE_DIR}/src/simulator/plugins/dsp_pc_rd/src/stage_pc_rd.cu plugin_entry.cpp
  LINK_LIBRARIES cuRF::dsp cuRF::dsp_detail cuRF::radio)
target_include_directories(curf_dsp_pc_rd_plugin PRIVATE src)
target_compile_options(curf_dsp_pc_rd_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")

# Bit-preserving transfer kernels live in I/O; launch/publication policy stays here.
target_include_directories(curf_dsp_pc_rd_plugin PRIVATE "${PROJECT_SOURCE_DIR}/src/io/detail")
