# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The CFAR stage over the shared CA numerical core. The stage library is not
# installed; the plug-in and the tests that register the stage directly link it.
add_library(curf_dsp_cfar_stage STATIC ${PROJECT_SOURCE_DIR}/src/simulator/plugins/dsp_cfar/src/stage_cfar.cpp)
set_target_properties(curf_dsp_cfar_stage PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
  POSITION_INDEPENDENT_CODE YES)
target_include_directories(curf_dsp_cfar_stage PUBLIC src)
target_link_libraries(curf_dsp_cfar_stage PUBLIC cuRF::dsp cuRF::runtime
  PRIVATE cuRF::dsp_detail)
curf_add_plugin(curf_dsp_cfar_plugin VERSION "${CURF_SDK_VERSION}"
  PLUGIN_NAME curf.dsp_cfar SOURCES plugin_entry.cpp
  LINK_LIBRARIES curf_dsp_cfar_stage)
