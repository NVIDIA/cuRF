# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The film, bubble and foam fields of curf.wake.vessels.
# Included by the plugin's CMakeLists.txt after the model library curf_wake_model is
# declared; the sources use the library's include directories and compile options. New files in
# film/ need no CMake edit.
file(GLOB _wake_film_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/simulation/wake/film/*.cpp" "${PROJECT_SOURCE_DIR}/src/simulation/wake/film/*.cu")
target_sources(curf_wake_model PRIVATE ${_wake_film_sources})
