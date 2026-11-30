# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Example out-of-tree cuRF plugin with radar-effect models. It builds only
# against an installed cuRF SDK:
#
#   cmake -S examples/simulation/plugins/radar-effects -B <build> \
#     -DCMAKE_PREFIX_PATH="<sdk>;/opt/curf/deps" -DCMAKE_INSTALL_PREFIX=<prefix>
#   cmake --build <build> && cmake --install <build>
#
# The plugin installs to <prefix>/lib/curf/plugins/.
cmake_minimum_required(VERSION 3.30)
project(cuRFRadarEffects LANGUAGES CXX CUDA)

find_package(cuRF CONFIG REQUIRED)

curf_add_plugin(radar_effects_plugin
  VERSION 0.1.0
  PLUGIN_NAME example.radar_effects
  SOURCES src/adc_quantizer.cu src/cos_power_antenna.cu src/range_loss.cu src/static_points.cu
    src/scaled_rcs.cu src/nlfm_waveform.cu src/sampled_code.cu src/staggered_timeline.cu
    src/plugin.cpp)
target_include_directories(radar_effects_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(radar_effects_plugin PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
