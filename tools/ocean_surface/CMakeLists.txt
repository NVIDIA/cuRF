# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The standalone dump tool: float32 rasters and meta.json for the rendering scripts in
# examples/simulation/tools/ocean-surface/scripts.
add_executable(curf_ocean_dump ocean_dump.cpp)
set_target_properties(curf_ocean_dump PROPERTIES
  OUTPUT_NAME ocean_dump CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_compile_options(curf_ocean_dump PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>")
target_link_libraries(curf_ocean_dump PRIVATE cuRF::ocean_surface_core)

# OS-6b timing of SeaSurface::evaluate_points over many distinct times (SAR-like).
add_executable(curf_ocean_bench ocean_bench.cpp)
set_target_properties(curf_ocean_bench PROPERTIES
  OUTPUT_NAME ocean_bench CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_compile_options(curf_ocean_bench PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wno-missing-field-initializers>")
target_link_libraries(curf_ocean_bench PRIVATE cuRF::ocean_surface_core)
