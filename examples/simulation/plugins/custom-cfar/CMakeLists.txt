# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Example out-of-tree cuRF plugin with two stages: a cell-averaging CFAR
# detector that replaces the shipped one, and a detection gate placed after it.
# It builds only against an installed cuRF SDK:
#
#   cmake -S examples/simulation/plugins/custom-cfar -B <build> \
#     -DCMAKE_PREFIX_PATH="<sdk>;/opt/curf/deps" -DCMAKE_INSTALL_PREFIX=<prefix>
#   cmake --build <build> && cmake --install <build>
#
# The plugin installs to <prefix>/lib/curf/plugins/.
cmake_minimum_required(VERSION 3.30)
project(cuRFCustomCfar LANGUAGES CXX CUDA)

find_package(cuRF 0.1 CONFIG REQUIRED COMPONENTS common contracts runtime)

curf_add_plugin(custom_cfar_plugin
  VERSION 0.1.0
  PLUGIN_NAME example.custom_cfar
  SOURCES src/cell_averaging_cfar.cu src/detection_gate.cu src/plugin.cpp)
target_include_directories(custom_cfar_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(custom_cfar_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")

# The same detector registered under the shipped stage's name. Load it with
# --plugin-override (or `override: true` in the config's plugins list) after
# the shipped CFAR plugin to replace curf.dsp_cfar.cfar without editing the config.
curf_add_plugin(custom_cfar_override_plugin
  VERSION 0.1.0
  PLUGIN_NAME example.custom_cfar_override
  SOURCES src/cell_averaging_cfar.cu src/plugin.cpp)
target_include_directories(custom_cfar_override_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_definitions(custom_cfar_override_plugin PRIVATE
  CUSTOM_CFAR_DETECTOR_ONLY=1 "CUSTOM_CFAR_STAGE_NAME=\"curf.dsp_cfar.cfar\"")
