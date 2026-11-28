// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <iostream>
#include <stdexcept>
#include <string_view>

#include "curf/abi.hpp"

// Compile with both an ordinary C++ compiler and nvcc against the altered SDK.
// Only the expected bootstrap refusal counts as success.
int main() {
  try {
    curf::check_contract();
  } catch (const std::runtime_error& error) {
    if (std::string_view(error.what()).starts_with("cuRF C contract mismatch")) {
      return 0;
    }
    std::cerr << error.what() << '\n';
    return 1;
  }
  std::cerr << "Expected rejection of mismatched headers\n";
  return 1;
}
