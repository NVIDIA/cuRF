# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(Threads REQUIRED)
target_sources(curf_runtime PRIVATE pipeline.cpp executor.cpp carrier.cpp planning.cpp
  failure_text.cpp)
target_link_libraries(curf_runtime PRIVATE Threads::Threads)
