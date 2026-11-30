// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Dispatch of the GPU checks of curf.sea_clutter.ocean
 * (docs/explanation/simulation/physics/sea-clutter.md).
 *
 * Expected values come from closed-form theory, the FP64 references (sigma0_reference.hpp,
 * mechanism_reference.hpp) and published values; never from C++ output. Arguments: the check
 * name. One GPU, through the caller's CUDA_VISIBLE_DEVICES; the device is logical 0. The
 * statistical checks use the in-test ModalSea (mechanism_support.hpp).
 *
 * The checks live in mechanism_contract_test.cu (layout, determinism, graph capture and the
 * error paths), mechanism_single_wave_test.cu (the one-wave sea), mechanism_calm_sea_test.cu
 * (the calm sea and its breakers), mechanism_modal_sea_test.cu (mean power and Doppler) and
 * mechanism_time_step_test.cu (time-decimated sea sampling); mechanism_checks.hpp holds what
 * they share.
 */

#include <iostream>
#include <string>

#include "mechanism_checks.hpp"

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  if (check == "layout") return mechanism_checks::layout();
  if (check == "single_wave_kinematics") return mechanism_checks::single_wave_kinematics();
  if (check == "single_wave_tilt") return mechanism_checks::single_wave_tilt();
  if (check == "single_wave_hydrodynamic") return mechanism_checks::single_wave_hydrodynamic();
  if (check == "calm_sea_power") return mechanism_checks::calm_sea_power();
  if (check == "uniform_current_phase") return mechanism_checks::uniform_current_phase();
  if (check == "speckle_decorrelation") return mechanism_checks::speckle_decorrelation();
  if (check == "breaker_slots") return mechanism_checks::breaker_slots();
  if (check == "mean_power") return mechanism_checks::mean_power();
  if (check == "doppler_centroid_cdop") return mechanism_checks::doppler_centroid_cdop();
  if (check == "doppler_spectrum") return mechanism_checks::doppler_spectrum();
  if (check == "determinism") return mechanism_checks::determinism();
  if (check == "graph_capture") return mechanism_checks::graph_capture();
  if (check == "error_paths") return mechanism_checks::error_paths();
  if (check == "sea_time_step") return mechanism_checks::sea_time_step();
  std::cerr << "unknown check: " << check << '\n';
  return 2;
}
