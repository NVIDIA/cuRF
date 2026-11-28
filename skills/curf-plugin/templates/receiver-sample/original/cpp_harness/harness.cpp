// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief YOUR FILE when the original code is C++: the call into it. Write this file whole.
 *
 * Use this in place of original/call_original.py. Include the user's header
 * (put their code in original/), read the parameters you need from the case,
 * and replace each sample by the original code's output. Put every unit
 * conversion here, where the user can review it. harness_io.hpp does the file
 * handling; do not copy it in here.
 *
 * Then put this one line in check/harness.txt:
 *   bash original/cpp_harness/run.sh
 * and run that command once from the project directory to write
 * check/reference.c64. run.sh compiles this file when it has changed.
 *
 * The version here is the template's placeholder effect, written in C++: a
 * separate gain on the I and Q rails, then a clip of each rail.
 */
#include <algorithm>
#include <complex>

#include "harness_io.hpp"

namespace {
  // Stands for the user's original code. In your project, delete this and
  // include the user's header instead.
  std::complex<double> rail_gain_and_clip(std::complex<double> sample,
                                          double gain_i,
                                          double gain_q,
                                          double clip) {
    return {std::clamp(gain_i * sample.real(), -clip, clip),
            std::clamp(gain_q * sample.imag(), -clip, clip)};
  }
}  // namespace

int main(int argc, char** argv) {
  return harness::run(
      argc,
      argv,
      [](const harness::Values& parameters,
         const harness::Layout& /*layout*/,
         harness::Samples& samples) {
        // Parameter values as check/case.yaml gives them.
        const double gain_i = parameters.real("gain_i");
        const double gain_q = parameters.real("gain_q");
        const double clip = parameters.real("clip_sqrt_w");
        // Samples arrive and leave in sqrt(W). Convert to and
        // from the original's unit here if it differs.
        for (std::complex<float>& sample : samples) {
          const std::complex<double> out =
              rail_gain_and_clip(std::complex<double>(sample), gain_i, gain_q, clip);
          sample = std::complex<float>(out);
        }
      });
}
