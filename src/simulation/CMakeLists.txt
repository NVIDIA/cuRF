# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_subdirectory(radio)
add_subdirectory(land)
add_subdirectory(complex_scene)
add_subdirectory(ocean_surface)
add_subdirectory(sea_clutter)
add_subdirectory(terrain)
add_subdirectory(scatterer_table)
add_library(curf_simulation_domain INTERFACE)
add_library(cuRF::simulation ALIAS curf_simulation_domain)
set_target_properties(curf_simulation_domain PROPERTIES EXPORT_NAME simulation)
target_link_libraries(curf_simulation_domain INTERFACE cuRF::radio cuRF::coordinates)
install(TARGETS curf_simulation_domain EXPORT cuRFTargets)
