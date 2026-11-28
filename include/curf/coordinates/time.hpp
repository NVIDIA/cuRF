// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/contracts/export.hpp>
#include <curf/core/types.hpp>
namespace curf {
  /**
   * One ideal clock: it shares GPS time and starts at origin. The ID names an
   * immutable run-level reference; reserved must be zero.
   */
  struct ClockReference {
    std::uint32_t id;
    std::uint32_t reserved;
    Epoch origin;
  };

  /** An oscillator phase reference: phase_cycles at origin on clock clock_id. */
  struct PhaseReference {
    std::uint32_t id;
    std::uint32_t clock_id;  ///< ClockReference::id of a clock in the same store
    Epoch origin;
    double phase_cycles;
  };

  /**
   * Borrowed arrays of run-level clock and phase references; the caller owns
   * the storage and keeps it live while RunContext::phases points to it.
   */
  struct PhaseReferenceStore {
    const ClockReference* clocks;
    std::int32_t clock_count;
    const PhaseReference* phases;
    std::int32_t phase_count;
  };

  /**
   * Checks a reference store: nonnegative counts with non-null arrays, zero
   * reserved bits, unique clock and phase IDs, finite phase origins and known
   * clock IDs. Returns invalid_argument for the first violation.
   */
  CURF_CONTRACTS_EXPORT Status validate(const PhaseReferenceStore& store) noexcept;
  /**
   * Host helper: the fractional phase of an ideal oscillator at GPS `epoch`
   * plus offset_s, in cycles in [-0.5, 0.5]. Exact integer epoch arithmetic
   * keeps sub-cycle precision at GPS-scale times. Returns invalid_argument
   * for a nonfinite input, a frequency outside [0, 1e12] Hz or an overflowing
   * time product; out_cycles is then unchanged.
   */
  CURF_CONTRACTS_EXPORT Status oscillator_fraction(const PhaseReference& reference,
                                                   Epoch epoch,
                                                   double offset_s,
                                                   double frequency_hz,
                                                   double& out_cycles) noexcept;
  /**
   * Mixer phase TX(t - delay) - RX(t) in cycles in [-0.5, 0.5], which is
   * -f * delay for equal coherent references. delay_s may be negative (the
   * effective FD reference-point delay). Returns invalid_argument for a
   * nonfinite delay, an overflowing delay product or any oscillator_fraction
   * refusal.
   */
  CURF_CONTRACTS_EXPORT Status mixer_fraction(const PhaseReference& tx,
                                              const PhaseReference& rx,
                                              Epoch epoch,
                                              double offset_s,
                                              double delay_s,
                                              double frequency_hz,
                                              double& out_cycles) noexcept;

}  // namespace curf
