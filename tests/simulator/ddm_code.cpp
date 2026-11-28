// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file @brief Host checks for FMCW DDM schedule sizing and phase evaluation. */
#include "src/simulation/builtin/radio/ddm_code.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numbers>

namespace {
  namespace detail = curf::scene::detail;
  using curf::is_ok;

  void require(bool ok, const char* message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::exit(EXIT_FAILURE);
  }

  bool same_phase(double actual, double expected) {
    return std::abs(std::remainder(actual - expected, 1.0)) < 1e-14;
  }

  void code_cadence() {
    constexpr double pi = std::numbers::pi_v<double>;
    constexpr std::array offsets{0.5, 0.25};
    constexpr std::array initial{pi / 2, -pi / 2};
    const detail::DdmCode linear{offsets, initial, {}};
    require(is_ok(detail::validate_ddm_code(linear, 2, 6, true)), "valid pair offsets refused");
    require(same_phase(detail::ddm_phase_cycles(linear, 6, true, 0, 0), 0.25),
            "linear initial phase lost");
    require(same_phase(detail::ddm_phase_cycles(linear, 6, true, 2, 0), 0.75),
            "linear code did not advance at the next pair");
    require(same_phase(detail::ddm_phase_cycles(linear, 6, true, 3, 0), 0.75),
            "split pair advanced at the down ramp");
    require(same_phase(detail::ddm_phase_cycles(linear, 6, false, 3, 1), 0.5),
            "sawtooth code did not advance at each ramp");

    constexpr std::array table{pi / 2, 0.0, pi, -pi / 2, pi / 4, -pi / 4};
    const detail::DdmCode nonlinear{{}, {}, table};
    require(is_ok(detail::validate_ddm_code(nonlinear, 2, 6, true)),
            "valid TX-major pair table refused");
    require(same_phase(detail::ddm_phase_cycles(nonlinear, 6, true, 2, 1), 0.125),
            "nonlinear code read the wrong TX or pair");
    require(same_phase(detail::ddm_phase_cycles(nonlinear, 6, true, 3, 1), 0.125),
            "nonlinear code differs between ramps of the same pair");
    require(is_ok(detail::validate_ddm_code(nonlinear, 2, 3, false)),
            "valid TX-major sawtooth table refused");
    require(same_phase(detail::ddm_phase_cycles(nonlinear, 3, false, 2, 0), 0.5),
            "sawtooth table read the wrong chirp");

    constexpr auto ramp_count = std::numeric_limits<std::int32_t>::max();
    constexpr std::array precise_offsets{0x1.fffffffffffffp-1};
    const detail::DdmCode precise{precise_offsets, {}, {}};
    require(is_ok(detail::validate_ddm_code(precise, 1, ramp_count, false)),
            "valid large linear schedule refused");
    const double expected = -static_cast<double>(ramp_count - 1) * 0x1.0p-53;
    require(detail::ddm_phase_cycles(precise, ramp_count, false, ramp_count - 1, 0) == expected,
            "linear code dropped fractional phase from a large ramp index");
  }

  void invalid_codes() {
    constexpr std::array offsets{0.0, 0.5};
    constexpr std::array initial{1.0};
    constexpr std::array phase{0.0, 0.0};
    constexpr std::array nonfinite{std::numeric_limits<double>::infinity(), 0.0};
    constexpr std::array out_of_range{0.0, 1.0};

    require(!is_ok(detail::validate_ddm_code({}, 2, 2, true)), "missing code accepted");
    require(!is_ok(detail::validate_ddm_code({offsets, {}, phase}, 2, 2, true)),
            "both code families accepted");
    require(!is_ok(detail::validate_ddm_code({offsets, initial, {}}, 2, 2, true)),
            "incomplete initial phase accepted");
    require(!is_ok(detail::validate_ddm_code({{}, initial, phase}, 2, 2, true)),
            "extra initial phase accepted with explicit codes");
    require(!is_ok(detail::validate_ddm_code({{}, {}, phase}, 2, 4, true)),
            "incomplete phase table accepted");
    require(!is_ok(detail::validate_ddm_code({offsets, {}, {}}, 2, 3, true)),
            "partial triangle pair accepted");
    require(!is_ok(detail::validate_ddm_code({out_of_range, {}, {}}, 2, 2, true)),
            "out-of-range linear offset accepted");
    require(!is_ok(detail::validate_ddm_code({{}, {}, nonfinite}, 2, 2, true)),
            "nonfinite phase accepted");
  }

  void emission_spans() {
    std::int32_t first = 0, count = 0;
    require(is_ok(detail::ddm_emission_span(5, 3, 4, first, count)) && first == 20 && count == 12,
            "incorrect range of emission rows");
    const curf::Status overflow =
        detail::ddm_emission_span(std::numeric_limits<std::int32_t>::max(), 1, 4, first, count);
    require(overflow.code == curf::StatusCode::work_limit && first == 20 && count == 12,
            "overflowing emission span did not fail without changing outputs");
  }

  void block_windows() {
    require(detail::ddm_block_windows(64, 16, 15, 512, false) == 16,
            "history reduced the size of a full-dwell block");
    require(detail::ddm_block_windows(64, 8, 7, 512, true) == 8,
            "history reduced the size of a full-dwell mesh block");
    require(detail::ddm_block_windows(64, 17, 3, 512, false) == 13,
            "split dwell did not reserve transmit rows for history");
    require(detail::ddm_block_windows(64, 17, 16, 512, false) == 0,
            "block sizing accepted history that uses the entire transmit-row budget");
  }
}  // namespace

int main() {
  code_cadence();
  invalid_codes();
  emission_spans();
  block_windows();
}
