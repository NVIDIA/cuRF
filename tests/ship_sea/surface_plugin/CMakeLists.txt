# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Test-only plug-in of the generic-surface checks (test_surfaces.py): test.surface.plane (an
# IEnvironmentModel) and test.surface.reflective_plane (the same plus ISurfaceReflectivity). It
# builds only against an installed cuRF SDK, out of tree, like
# tests/sea_clutter/carrier_plugin; the ctest ship_sea.surfaces.surface_plugin builds and
# installs it into its own work directory, never into the SDK.
cmake_minimum_required(VERSION 3.30)
project(cuRFShipSeaTestSurfaces LANGUAGES CXX CUDA)

find_package(cuRF CONFIG REQUIRED)

curf_add_plugin(curf_ship_sea_test_surfaces
  VERSION 0.1.0
  PLUGIN_NAME test.ship_sea_surfaces
  SOURCES plane_surface.cu plugin.cpp)
target_compile_options(curf_ship_sea_test_surfaces PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>")
