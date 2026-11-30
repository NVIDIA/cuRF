// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Dispatch of the checks of the device-only sampling contract of the
 * curf.ocean_surface.sea model (docs/reference/simulation/plugins/ocean_surface.md), created by the
 * registered factory of the built plug-in.
 *
 * Arguments: the check name and the absolute path of the plug-in; ctest registers each check as
 * ocean_surface.sampling.<check>. The checks live in sampling_fields_test.cpp (the sampled
 * fields, the wind and the column packing), sampling_band_limit_test.cpp (the band limit),
 * sampling_capture_test.cpp (graph capture and determinism) and sampling_errors_test.cpp (the
 * error paths); sampling_checks.hpp holds what they share.
 */

#include <functional>
#include <iostream>
#include <map>
#include <string>

#include "sampling_checks.hpp"

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  sampling_checks::plugin_path = argc > 2 ? argv[2] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"new_fields_c0", sampling_checks::new_fields_c0},
      {"new_fields_c1", sampling_checks::new_fields_c1},
      {"wind_velocity", sampling_checks::wind_velocity},
      {"multi_field_columns", sampling_checks::multi_field_columns},
      {"band_limit_bitwise", sampling_checks::band_limit_bitwise},
      {"band_limit_cascade", sampling_checks::band_limit_cascade},
      {"band_limit_skewness", sampling_checks::band_limit_skewness},
      {"band_limit_mean_level", sampling_checks::band_limit_mean_level},
      {"invalid_device_inputs", sampling_checks::invalid_device_inputs},
      {"capture", sampling_checks::capture},
      {"determinism", sampling_checks::determinism},
      {"capacity_errors", sampling_checks::capacity_errors},
  };
  const auto found = checks.find(check);
  if (found == checks.end() || sampling_checks::plugin_path.empty() ||
      sampling_checks::plugin_path[0] != '/') {
    std::cerr << "usage: curf_ocean_surface_sampling_test <check> <absolute plug-in path>\n";
    return 2;
  }
  return found->second();
}
