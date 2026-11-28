// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief YOUR FILE: the scatterer model. Write this file whole.
 *
 * It must define plugin_model::make_state() and plugin_model::generate(), as
 * model.hpp declares them. The version here is the placeholder the template
 * ships with: a line of point scatterers with seeded random phase, ported
 * from original/model.py. Replace all of it with the port of your own model,
 * or with a call into your existing C++ code.
 */
#include "model.hpp"

#include <cmath>

namespace plugin_model {
  namespace {
    // SplitMix64: the same integer arithmetic as original/model.py, so the
    // random phases match the original exactly.
    std::uint64_t splitmix64(std::uint64_t value) {
      value += 0x9e3779b97f4a7c15ull;
      value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
      value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
      return value ^ (value >> 31);
    }

    // Uniform in [0, 1) from the top 53 bits.
    double unit_interval(std::uint64_t bits) { return static_cast<double>(bits >> 11) * 0x1.0p-53; }
  }  // namespace

  State make_state(const Parameters&) { return {}; }

  std::size_t generate(const Parameters& parameters,
                       const State&,
                       std::uint64_t seed,
                       const Block& block,
                       const Output& out) {
    const std::size_t count = static_cast<std::size_t>(parameters.count);
    if (count > out.capacity) return count;

    const double two_pi = 6.283185307179586476925286766559;
    const double magnitude = std::sqrt(parameters.rcs_sqm);
    // Time is counted from a fixed reference, not from the block, so a
    // transmission gets the same scatterers in every block it appears in.
    const double block_offset_s =
        static_cast<double>(block.epoch_gps_ns - parameters.reference_epoch_gps_ns) * 1.0e-9;
    for (std::size_t t = 0; t < block.transmission_count; ++t) {
      const Transmission& transmission = block.transmissions[t];
      const double elapsed_s = block_offset_s + transmission.time_s;
      for (std::size_t i = 0; i < count; ++i) {
        Scatterer& scatterer = out.rows[t * out.capacity + i];
        const double along_x = parameters.first_range_m +
                               static_cast<double>(i) * parameters.spacing_m +
                               parameters.speed_m_s * elapsed_s;
        scatterer.position_m[0] = along_x;
        scatterer.position_m[1] = 0;
        scatterer.position_m[2] = 0;
        scatterer.velocity_m_s[0] = parameters.speed_m_s;
        scatterer.velocity_m_s[1] = 0;
        scatterer.velocity_m_s[2] = 0;
        if (parameters.follow_platform == 1)
          for (int axis = 0; axis < 3; ++axis) {
            scatterer.position_m[axis] += transmission.position_m[axis];
            scatterer.velocity_m_s[axis] += transmission.velocity_m_s[axis];
          }
        const double phase = two_pi * unit_interval(splitmix64(seed + i));
        scatterer.amplitude[0] = magnitude * std::cos(phase);
        scatterer.amplitude[1] = magnitude * std::sin(phase);
      }
    }
    return count;
  }
}  // namespace plugin_model
