# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(curf_oracle_metrics_test metrics.cpp)
target_link_libraries(curf_oracle_metrics_test PRIVATE cuRF::validation)
add_test(NAME oracle_harness.analytical_metrics COMMAND curf_oracle_metrics_test)
