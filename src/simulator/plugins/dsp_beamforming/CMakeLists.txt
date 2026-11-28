# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The stage uses checked beamforming from cuRF::processing. The stage reads any bound
# array and timeline through their interfaces; the radio library resolves the
# geometry and the steering carrier.
curf_add_plugin(curf_dsp_beamforming_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.dsp_beamforming SOURCES ${PROJECT_SOURCE_DIR}/src/simulator/plugins/dsp_beamforming/src/stage_beamforming.cu plugin_entry.cpp
  LINK_LIBRARIES cuRF::processing cuRF::radio cuRF::internal)
target_include_directories(curf_dsp_beamforming_plugin PRIVATE src)
target_compile_options(curf_dsp_beamforming_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
