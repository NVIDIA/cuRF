// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Shared radio enumerations and the array element reader.
 *
 * The export macro of the radio library, the scalar antenna pattern
 * laws and the host reader of an IArrayGeometry's receive element offsets.
 */
#pragma once

#include <array>
#include <curf/signal/taper_export.hpp>
#include <curf/simulation/interfaces.hpp>
#include <vector>

namespace curf::radio {
  /**
   * Scalar voltage pattern laws of the built-in antenna. Boresight is pattern
   * +x, azimuth toward +y, elevation above the pattern x-y plane; the shape
   * parameters are full half-power beamwidths (gaussian, rad), first-null
   * angles (sinc, rad) or voltage exponents (cos_n).
   */
  enum class ScalarPatternFamily : std::uint8_t { isotropic, gaussian, sinc, cos_n };

  /**
   * Read body-frame receive element offsets in meters (host only).
   * A nonpositive element count or limit and offsets that are not finite in
   * float return invalid_argument; more than maximum_elements elements, a
   * nonzero pattern ID or beam-0 channel weights [E,E] other than the identity
   * return not_supported; allocation failure returns out_of_memory. Model
   * errors are returned unchanged. output must not alias provider-owned
   * storage; on failure it is left unchanged.
   */
  CURF_RADIO_EXPORT Status
  receive_element_offsets(const IArrayGeometry& model,
                          std::int32_t maximum_elements,
                          std::vector<std::array<double, 3>>& output) noexcept;
}  // namespace curf::radio
