# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The FMCW range, Doppler and receive-combination stages over FmcwFft (cuRF::dsp).
curf_add_plugin(curf_dsp_fmcw_fft_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.dsp_fmcw_fft
  SOURCES ${PROJECT_SOURCE_DIR}/src/simulator/plugins/dsp_fmcw_fft/src/stage_fmcw.cpp plugin_entry.cpp
  LINK_LIBRARIES cuRF::dsp cuRF::contracts cuRF::runtime cuRF::radio
    cuRF::internal)
target_compile_options(curf_dsp_fmcw_fft_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-fno-fast-math;-ffp-contract=off>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--expt-relaxed-constexpr>")
