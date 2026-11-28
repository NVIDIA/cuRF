// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Builds host phase-code chips for the radio waveform adapters.
 *
 * The legacy phase laws keep a fixed binary64 operation order. Zadoff–Chu
 * uses the shared modular phase recurrence. Output is published once complete.
 */
#include <cmath>
#include <curf/core/constants.hpp>
#include <curf/simulation/radio/phase_codes.hpp>
#include <curf_internal/zadoff_chu.hpp>
#include <limits>
#include <numbers>
#include <numeric>

#if defined(__FAST_MATH__)
#error "Phase-code generation requires strict floating-point operation order and signed zeros"
#endif

namespace curf::radio {
  namespace {
    // kPi is pi rounded to binary64 for the other phase laws.
    static_assert(std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53 &&
                  std::numeric_limits<double>::max_exponent == 1024);
    static_assert(kPi == std::numbers::pi);

    // Barker signs in transmit order, one row per entry of kBarkerLengths.
    // Trailing entries in each fixed-width row are unused.
    constexpr std::int64_t kBarkerLengths[] = {2, 3, 4, 5, 7, 11, 13};
    constexpr double kBarkerSigns[][13] = {{1, -1},
                                           {1, 1, -1},
                                           {1, 1, -1, 1},
                                           {1, 1, 1, -1, 1},
                                           {1, 1, 1, -1, -1, 1, -1},
                                           {1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1},
                                           {1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1}};

    // Return floor(sqrt(count)) for positive signed counts. Division avoids an
    // overflowing trial square, including near the int64 storage boundary.
    std::int64_t integer_square_root(std::int64_t count) noexcept {
      std::int64_t lower = 1;
      std::int64_t upper = count;
      while (lower < upper) {
        const std::int64_t middle = lower + (upper - lower) / 2 + 1;
        if (middle <= count / middle)
          lower = middle;
        else
          upper = middle - 1;
      }
      return lower;
    }

    // Store exp(+i*phase_rad) without reduction or snapping. std::sin keeps the
    // sign of a zero phase, which P1 and P4 can produce.
    void store_phase(std::vector<c128>& chips, std::size_t index, double phase_rad) noexcept {
      const double real = std::cos(phase_rad);
      const double imaginary = std::sin(phase_rad);
      chips[index] = {real, imaginary};
    }
  }  // namespace

  Status generate_phase_code_chips(PhaseCodeFamily family,
                                   std::int64_t chip_count,
                                   std::int64_t sequence_index,
                                   std::size_t maximum_output_bytes,
                                   std::vector<c128>& output) noexcept {
    switch (family) {
      case PhaseCodeFamily::barker:
      case PhaseCodeFamily::frank:
      case PhaseCodeFamily::p1:
      case PhaseCodeFamily::p2:
      case PhaseCodeFamily::p3:
      case PhaseCodeFamily::p4:
      case PhaseCodeFamily::zadoff_chu:
        break;
      default:
        return failure(StatusCode::invalid_argument, "phase-code family is unknown");
    }
    if (chip_count <= 0)
      return failure(StatusCode::invalid_argument, "phase-code chip count must be positive");

    // A square side is at most sqrt(INT64_MAX), so the signed row/column
    // arithmetic and flattened indices below cannot overflow.
    std::size_t barker_row = 0;
    std::int64_t side = 0;
    if (family == PhaseCodeFamily::barker) {
      while (barker_row < 7 && kBarkerLengths[barker_row] != chip_count) ++barker_row;
      if (barker_row == 7)
        return failure(StatusCode::invalid_argument, "Barker chip count is unsupported");
    } else if (family == PhaseCodeFamily::frank || family == PhaseCodeFamily::p1 ||
               family == PhaseCodeFamily::p2) {
      side = integer_square_root(chip_count);
      if (chip_count / side != side || chip_count % side != 0)
        return failure(StatusCode::invalid_argument, "square phase code needs a square chip count");
      if (family == PhaseCodeFamily::p2 && side % 2 != 0)
        return failure(StatusCode::invalid_argument, "P2 phase code needs an even square side");
    } else if (family == PhaseCodeFamily::zadoff_chu) {
      // Unsigned negation gives |root| even for INT64_MIN. The magnitude is
      // only for gcd; the shared generator uses the signed root.
      const auto root_bits = static_cast<std::uint64_t>(sequence_index);
      const std::uint64_t root_magnitude =
          sequence_index < 0 ? std::uint64_t{0} - root_bits : root_bits;
      if (std::gcd(root_magnitude, static_cast<std::uint64_t>(chip_count)) != 1)
        return failure(StatusCode::invalid_argument, "Zadoff-Chu root must be coprime with length");
    }

    // The budget covers the new payload only; the old output lives until the
    // swap, so peak storage can exceed it.
    std::vector<c128> chips;
    const auto unsigned_count = static_cast<std::uint64_t>(chip_count);
    if (unsigned_count > std::numeric_limits<std::size_t>::max())
      return failure(StatusCode::invalid_argument, "phase-code chip count exceeds host size range");
    const auto size = static_cast<std::size_t>(unsigned_count);
    if (size > std::numeric_limits<std::size_t>::max() / sizeof(c128) || size > chips.max_size())
      return failure(StatusCode::invalid_argument, "phase-code storage size overflows");
    const std::size_t requested_bytes = size * sizeof(c128);
    if (requested_bytes > maximum_output_bytes)
      return failure(StatusCode::work_limit, "phase-code storage exceeds the output byte budget");
    try {
      chips.resize(size);
    } catch (...) {
      return failure(StatusCode::out_of_memory, "phase-code storage allocation failed");
    }

    if (family == PhaseCodeFamily::barker) {
      // Barker chips are exact real signs with imaginary part +0.
      for (std::size_t k = 0; k < size; ++k) chips[k] = {kBarkerSigns[barker_row][k], 0.0};
    } else if (side != 0) {
      // Row-major with n = side and k = i*n + j (formulas in phase_codes.hpp).
      // Index factors are converted to double before multiplying; the
      // parentheses fix the intermediate rounding.
      for (std::int64_t i = 0; i < side; ++i)
        for (std::int64_t j = 0; j < side; ++j) {
          const std::int64_t index = i * side + j;
          double phase;
          if (family == PhaseCodeFamily::frank)
            phase = (((2.0 * kPi) * static_cast<double>(i)) * static_cast<double>(j)) /
                    static_cast<double>(side);
          else if (family == PhaseCodeFamily::p1)
            phase = ((-kPi / static_cast<double>(side)) * static_cast<double>(side - 1 - 2 * i)) *
                    static_cast<double>(index);
          else
            phase = (((kPi / static_cast<double>(side)) * static_cast<double>(side - 1 - 2 * j)) *
                     static_cast<double>(side - 1 - 2 * i)) /
                    2.0;
          store_phase(chips, static_cast<std::size_t>(index), phase);
        }
    } else if (family == PhaseCodeFamily::zadoff_chu) {
      detail::generate_zadoff_chu_row(chips.data(), chip_count, sequence_index);
    } else {
      for (std::int64_t k = 0; k < chip_count; ++k) {
        const double phase =
            family == PhaseCodeFamily::p3
                ? ((kPi * static_cast<double>(k)) * static_cast<double>(k)) /
                      static_cast<double>(chip_count)
                : ((kPi * static_cast<double>(k)) * static_cast<double>(k - chip_count)) /
                      static_cast<double>(chip_count);
        store_phase(chips, static_cast<std::size_t>(k), phase);
      }
    }
    output.swap(chips);
    return success();
  }
}  // namespace curf::radio
