// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Types shared by the model, the cuRF side and the check tool. DO NOT EDIT.
 *
 * Included by model.hpp.
 */
#pragma once

#include "parameters.hpp"

namespace plugin_model {
  /** One transmission of the block being simulated. */
  struct Transmission {
    double time_s;           ///< emission time, seconds after Block::epoch_gps_ns
    double position_m[3];    ///< transmit antenna position, scene frame
    double velocity_m_s[3];  ///< transmit antenna velocity, scene frame
  };

  /** The block being simulated: every transmission whose echoes it may receive. */
  struct Block {
    std::int64_t epoch_gps_ns;          ///< block reference time, GPS nanoseconds
    const Transmission* transmissions;  ///< [transmission_count]
    std::size_t transmission_count;
  };

  /** One scatterer as one transmission sees it. */
  struct Scatterer {
    double position_m[3];    ///< scene frame, at the transmission's time
    double velocity_m_s[3];  ///< scene frame
    double amplitude[2];     ///< complex scattering amplitude [re, im], sqrt(m^2); |a|^2 is the RCS
  };

  /**
   * Where the model writes. Scatterer i of transmission t is
   * rows[t * capacity + i]; capacity is the max_scatterers parameter.
   */
  struct Output {
    Scatterer* rows;
    std::size_t capacity;
  };
}  // namespace plugin_model
