// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdio>
#include <curf/core/status.hpp>
#include <stdexcept>

namespace test {
  inline void require(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
  }
  inline void ok(curf::Status status) {
    if (!curf::is_ok(status)) throw std::runtime_error(status.message);
  }
  inline void cuda_ok(cudaError_t status) { ok(curf::cuda_status(status)); }
  template <typename Function>
  int run(Function function) {
    try {
      function();
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 1;
    }
  }
}  // namespace test
