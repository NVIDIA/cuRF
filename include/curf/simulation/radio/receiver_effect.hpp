// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Callable checks shared by receiver effects (IReceiverEffect).
 *
 * The simulation's built-in effects and plug-in effects such as the receiver
 * hardware ones act on c64 sqrt(W) [channel, window, sample] signals. This
 * header gives them one set of domain masks, description and call checks,
 * nominal-transmission lookup. The simulator prepare lifecycle is declared in
 * curf/simulator/receiver_effect.hpp. These checks queue no GPU work.
 */
#pragma once

#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/contracts/data.hpp>
#include <curf/contracts/validation.hpp>
#include <curf/core/completion.hpp>
#include <curf/simulation/conventions.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulation/radio/definitions.hpp>

namespace curf::radio {
  /** The bit of `domain` in an IReceiverEffect::domains() mask. */
  inline constexpr std::uint32_t domain_bit(Domain domain) noexcept {
    return 1u << static_cast<unsigned>(domain);
  }
  /** Mask of the time-sampled domains: fast_time and dechirped. */
  inline constexpr std::uint32_t kTimeDomains =
      domain_bit(Domain::fast_time) | domain_bit(Domain::dechirped);
  /** Mask of every receive domain: the time domains plus fd_stepped. */
  inline constexpr std::uint32_t kReceiveDomains = kTimeDomains | domain_bit(Domain::fd_stepped);

  /** Windows of the per-window tables an effect passes to a kernel by value. */
  inline constexpr std::size_t kMaximumEffectWindows = 512;

  /**
   * Check a described noise power: finite, nonnegative, its quadrature
   * deviation normal when nonzero and an 8-sigma amplitude 16x below the f32
   * maximum. Returns invalid_argument otherwise.
   */
  CURF_RADIO_EXPORT Status check_noise_power(double power) noexcept;

  /**
   * Check that `in` is a valid c64 sqrt(W) description in one of `domains`
   * with a representable noise power. Another dtype, unit or domain returns
   * not_supported; a bad noise power or description returns invalid_argument.
   */
  CURF_RADIO_EXPORT Status check_description(const SignalDescription& in,
                                             std::uint32_t domains) noexcept;

  /**
   * Nominal transmission ID of each receive window, the key of noise draws and
   * residual phase; `count` entries of `ids` are valid.
   */
  struct NominalRows {
    std::int64_t ids[kMaximumEffectWindows]{};
    std::size_t count = 0;
  };

  /**
   * Fill `rows` from a host-readable pulse block. Every window needs an
   * explicit nominal ID present in the block's TX slice: positive, or also zero
   * for a dechirped ramp index; TX IDs must be unique and, when the slice pairs
   * one transmission per window, equal the nominal IDs. Receive-only windows
   * (ID -1), more than kMaximumEffectWindows windows or twice that many
   * transmissions, or a stepped-FD block without one transmission per window
   * return not_supported; other ID errors return invalid_argument.
   */
  CURF_RADIO_EXPORT Status nominal_rows(const PulseBlock& pulse,
                                        Domain domain,
                                        NominalRows& rows) noexcept;

  /**
   * Refuse any overlap between the dense active byte ranges of two views with
   * invalid_argument; an absent (null, rank-0) view never overlaps.
   */
  CURF_RADIO_EXPORT Status disjoint_views(const TensorView& output,
                                          const TensorView& input) noexcept;

  /** Refuse any overlap between `output` and `bytes` of memory at `input`. */
  CURF_RADIO_EXPORT Status disjoint_bytes(const TensorView& output,
                                          const void* input,
                                          std::size_t bytes) noexcept;

  /**
   * Check one apply() call before any data write: the explicit nondefault
   * stream on device zero, round-to-nearest, the run, pulse and signal
   * identities, the c64 [channel, window, sample] CUDA storage of `in` (1..64
   * channels, in one of `domains`, with at most `maximum_windows` windows) and
   * of `out` (256-byte aligned, at least the input shape), their aliasing
   * (exact alias or disjoint, never overlapping the pulse record) and
   * ctx.limits. Fills `checked` with the output view narrowed to the input
   * shape and a copy of the input header, and `alias`; both are written only
   * on success. Another domain or too many windows returns not_supported, a
   * work-limit breach work_limit, and other mismatches invalid_argument.
   */
  CURF_RADIO_EXPORT Status check_effect_call(const PulseBlock& pulse,
                                             const SignalBlock& in,
                                             const SignalBlock& out,
                                             const ExecCtx& ctx,
                                             std::uint32_t domains,
                                             std::uint64_t run_id,
                                             std::size_t maximum_windows,
                                             SignalBlock& checked,
                                             bool& alias) noexcept;

  /**
   * Enqueue a device-to-device copy of `in` to a non-aliased `out` on
   * ctx.stream (an identity effect); both must already be checked, for
   * example by check_effect_call. Returns the CUDA enqueue status.
   */
  CURF_RADIO_EXPORT Status copy_signal(const SignalBlock& in,
                                       const SignalBlock& out,
                                       const ExecCtx& ctx) noexcept;

}  // namespace curf::radio
