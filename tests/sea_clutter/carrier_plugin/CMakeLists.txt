# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Test-only plug-in of the diagonal-carrier checks: test.sea_clutter.fixed_carriers emits
# fixed source-form carriers. It builds only against an installed cuRF SDK, out of tree, like
# examples/simulation/plugins/radar-effects; the physics_pipeline ctest
# physics.pipeline.sea_clutter_carriers_plugin builds and installs it.
cmake_minimum_required(VERSION 3.30)
project(cuRFSeaClutterTestCarriers LANGUAGES CXX CUDA)

find_package(cuRF CONFIG REQUIRED)

curf_add_plugin(curf_sea_clutter_test_carriers
  VERSION 0.1.0
  PLUGIN_NAME test.sea_clutter_carriers
  SOURCES fixed_carriers.cu plugin.cpp)
target_compile_options(curf_sea_clutter_test_carriers PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
