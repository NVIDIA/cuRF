// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief What the model source must define. DO NOT EDIT.
 *
 * The model is src/model.cpp, with its parameters in src/parameters.def and
 * its State in src/state.hpp. Those three files are yours; this one, the
 * cuRF side (mechanism.cpp) and the check tool (tests/model_dump.cpp) are
 * not. The model includes only this header and the C++ standard library (and
 * your own code): not cuRF, not CUDA.
 */
#pragma once

#include "model_types.hpp"
#include "state.hpp"

namespace plugin_model {
  /** Build the State once from the parameters. May throw std::exception. */
  State make_state(const Parameters& parameters);

  /**
   * Fill the scatterers of every transmission of one block and return how
   * many scatterers each transmission has (the same number for all of them).
   * Return a number above out.capacity, without writing, when the model needs
   * more rows than max_scatterers allows; the run then stops with an error.
   *
   * Rules:
   * - The same transmission must get the same scatterers whenever it appears:
   *   a block can repeat transmissions of the block before it. Depend on the
   *   absolute time (epoch_gps_ns and time_s), not on the row number.
   * - Scatterer i is the same physical scatterer in every transmission.
   * - Draw random numbers from `seed` only, so a run can be repeated.
   * - May throw std::exception; the run then stops with the message.
   */
  std::size_t generate(const Parameters& parameters,
                       const State& state,
                       std::uint64_t seed,
                       const Block& block,
                       const Output& out);
}  // namespace plugin_model
