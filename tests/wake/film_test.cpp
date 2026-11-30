// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of curf.wake.vessels: the film, bubble and foam fields on the GPU
// (docs/explanation/simulation/physics/wake.md), made by the built plug-in's registered factory
// over curf.ocean_surface.sea, Kelvin off. The checks are grouped by behavior under test:
// configuration and refusals (film_configuration_test.cpp), closed forms
// (film_closed_forms_test.cpp), transport and superposition (film_transport_test.cpp), fade
// horizons and foam (film_horizons_test.cpp), and determinism, capture and edge cases
// (film_execution_test.cpp); film_checks.hpp holds their shared helpers and declarations.
// Expected values come from closed forms, numerics written here and the wake study's FP64 values
// (film_support.hpp); never from the wake plug-in. Usage:
//   curf_wake_film_test <check> <ocean_surface plug-in> <wake plug-in>

#include <functional>
#include <iostream>
#include <map>
#include <string>

#include "film_checks.hpp"

int main(int argc, char** argv) {
  using namespace wake_film_checks;
  const std::string check = argc > 1 ? argv[1] : "";
  plugin_ocean = argc > 2 ? argv[2] : "";
  plugin_wake = argc > 3 ? argv[3] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"schema", schema},
      {"refusals", refusals},
      {"missing_bubble_source", missing_bubble_source},
      {"width_law", width_law},
      {"point_source", point_source},
      {"slender", slender},
      {"calibration", calibration},
      {"fade_horizon", fade_horizon},
      {"conservation", conservation},
      {"curved_track", curved_track},
      {"foam", foam},
      {"combine", combine},
      {"frozen", frozen},
      {"determinism", determinism},
      {"capture", capture},
      {"edges", edges},
      {"kelvin_horizon", kelvin_horizon},
      {"light_wind", light_wind},
  };
  const auto found = checks.find(check);
  if (found == checks.end() || plugin_ocean.empty() || plugin_ocean[0] != '/' ||
      plugin_wake.empty() || plugin_wake[0] != '/') {
    std::cerr << "usage: curf_wake_film_test <check> <absolute ocean_surface plug-in> "
                 "<absolute wake plug-in>\n";
    return 2;
  }
  return found->second();
}
