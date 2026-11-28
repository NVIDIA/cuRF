// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Generates named complex phase-code chips during radio setup.
 *
 * Returns dimensionless double-precision chips on the host for the waveform
 * adapters. Chip duration, carrier and sampling are the caller's concern.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulation/radio/definitions.hpp>
#include <vector>

namespace curf::radio {
  /** Named chip laws; text names and aliases belong to the adapters. */
  enum class PhaseCodeFamily : std::uint8_t { barker, frank, p1, p2, p3, p4, zadoff_chu };

  /** Generate chip_count chips in transmit order.
   *
   * chip_count must be positive. Barker accepts 2, 3, 4, 5, 7, 11 and 13.
   * Frank/P1/P2 need a square count, and P2 an even square side. Zadoff-Chu
   * needs gcd(|sequence_index|, chip_count) == 1 (any root when the count is
   * 1); sequence_index is ignored for the other families.
   *
   * Non-Barker chips are cos(phi) + i*sin(phi) and are unnormalized.
   * For N = n*n, i,j in [0,n) (row-major) and k = i*n + j, phi in radians is
   * Frank: 2*pi*i*j/n; P1: (-pi/n)*(n-1-2*i)*k;
   * P2: (pi/n)*(n-1-2*j)*(n-1-2*i)/2. For k in [0,N), P3: pi*k*k/N;
   * P4: pi*k*(k-N)/N; Zadoff-Chu with signed root r: -pi*r*k*k/N (even N) or
   * -pi*r*k*(k+1)/N (odd N). Zadoff–Chu reduces the integer numerator modulo
   * 2N before conversion to radians. The other laws preserve their unreduced
   * binary64 operation order and compile without fast math or FMA.
   *
   * maximum_output_bytes bounds the new chip payload only. Errors:
   * invalid_argument (family, count, root, size overflow), work_limit (byte
   * budget), out_of_memory. On failure output is unchanged.
   */
  CURF_RADIO_EXPORT Status generate_phase_code_chips(PhaseCodeFamily family,
                                                     std::int64_t chip_count,
                                                     std::int64_t sequence_index,
                                                     std::size_t maximum_output_bytes,
                                                     std::vector<c128>& output) noexcept;
}  // namespace curf::radio
