# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(curf_coordinates INTERFACE)
add_library(cuRF::coordinates ALIAS curf_coordinates)
set_target_properties(curf_coordinates PROPERTIES EXPORT_NAME coordinates)
# Phase helpers remain in the shared contracts binary for installed ABI compatibility.
target_link_libraries(curf_coordinates INTERFACE cuRF::contracts cuRF::processing)
install(TARGETS curf_coordinates EXPORT cuRFTargets)
