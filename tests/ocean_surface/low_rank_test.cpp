// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Dispatch of the low-rank second-order correction checks
 * (second_order/low_rank.hpp): the first argument names the check; ctest registers each as
 * ocean_surface.low_rank.<check>.
 *
 * The checks live in low_rank_oracle_test.cpp (the FP64 oracle and the truncation),
 * low_rank_expansion_test.cpp (the table and the eigen-solver diagnostics),
 * low_rank_ensemble_test.cpp (skewness and mean level), low_rank_slope_variance_test.cpp (the
 * slope variance and the scale-separated kernel) and low_rank_contract_test.cpp (determinism and
 * the error paths); low_rank_checks.hpp holds what they share.
 */

#include <functional>
#include <iostream>
#include <map>
#include <string>

#include "low_rank_checks.hpp"

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"oracle", low_rank_checks::oracle},
      {"truncation", low_rank_checks::truncation},
      {"expansion", low_rank_checks::expansion},
      {"skewness", low_rank_checks::skewness},
      {"mean_level", low_rank_checks::mean_level},
      {"slope_variance", low_rank_checks::slope_variance},
      {"slope_variance_c05", low_rank_checks::slope_variance_c05},
      {"slope_variance_c0", low_rank_checks::slope_variance_c0},
      {"slope_variance_broad_c0", low_rank_checks::slope_variance_broad_c0},
      {"kernel_reproduction", low_rank_checks::kernel_reproduction},
      {"determinism", low_rank_checks::determinism},
      {"error_paths", low_rank_checks::error_paths},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_ocean_surface_low_rank_test <check>\n";
    return 2;
  }
  return found->second();
}
