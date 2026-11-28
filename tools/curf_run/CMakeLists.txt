# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(curf_run main.cpp)
set_target_properties(curf_run PROPERTIES OUTPUT_NAME curf-run)
target_link_libraries(curf_run PRIVATE cuRF::runtime cuRF::scenario)
target_compile_options(curf_run PRIVATE -Wall -Wextra -Wpedantic)
file(RELATIVE_PATH curf_run_library_path "/${CMAKE_INSTALL_BINDIR}" "/${CMAKE_INSTALL_LIBDIR}")
set_target_properties(curf_run PROPERTIES INSTALL_RPATH "$ORIGIN/${curf_run_library_path}")
install(TARGETS curf_run RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
