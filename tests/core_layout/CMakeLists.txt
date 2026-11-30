# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(curf_core_layout_test types.cpp)
target_link_libraries(curf_core_layout_test PRIVATE cuRF::common)
add_test(NAME core.public_type_layout COMMAND curf_core_layout_test)
