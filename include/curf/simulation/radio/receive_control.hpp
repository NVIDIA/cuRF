// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Receive input gate and final hard-blank intervals.
 *
 * Times are seconds from the receive-window reference (PD receive time or
 * FMCW LO start); axis0 already includes the ADC start. A gate suppresses
 * incident IQ before the receiver electronics; a hard blank forces exact zero
 * after them. Neither removes samples or changes random draws. The intervals
 * are curf::TimeInterval (src/simulation/contracts/data.hpp).
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <curf/contracts/data.hpp>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define CURF_RECEIVE_HD __host__ __device__
#else
#define CURF_RECEIVE_HD
#endif
namespace curf::radio {
  /** Kernel-argument form of a gate or blank list. intervals points to device
   * storage in a kernel or to the host list on the CPU; its blank_count sorted,
   * disjoint entries must stay live and unchanged through the use.
   */
  struct ReceiveControlValues {
    bool gate_enabled = false;  ///< False: receive_gate_s is ignored and the gate stays open.
    /** Receive-local window outside which incident signal is removed; noise and DC remain. */
    TimeInterval receive_gate_s{};
    /** Hard-blank intervals; samples inside them are zeroed, signal, noise and DC alike. */
    const TimeInterval* intervals = nullptr;
    std::size_t blank_count = 0;
  };

  /** axis0 + double(sample)*axis_step in receive-local seconds, as a separate
   * multiply and add, each rounded to nearest (host callers need FE_TONEAREST).
   * The volatile blocks FMA contraction, so CPU metadata and CUDA IQ agree on
   * which side of an interval endpoint every sample falls.
   */
  CURF_RECEIVE_HD inline double receive_sample_time(double axis0,
                                                    double axis_step,
                                                    std::uint64_t sample) noexcept {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(axis0, __dmul_rn(static_cast<double>(sample), axis_step));
#else
    volatile double offset = static_cast<double>(sample) * axis_step;
    return axis0 + offset;
#endif
  }

  /** True when the gate is disabled or time_s lies in [begin_s, end_s). A
   * closed gate removes incident signal only; receiver noise/DC remain.
   */
  CURF_RECEIVE_HD inline bool receive_gate_open(ReceiveControlValues controls,
                                                double time_s) noexcept {
    return !controls.gate_enabled ||
           (time_s >= controls.receive_gate_s.begin_s && time_s < controls.receive_gate_s.end_s);
  }

  /** True when time_s lies in a blank interval [begin_s, end_s), found by
   * binary search of the sorted list. A hit zeroes the final output: signal,
   * noise and DC.
   */
  CURF_RECEIVE_HD inline bool receive_hard_blanked(ReceiveControlValues controls,
                                                   double time_s) noexcept {
    std::size_t first = 0, last = controls.blank_count;
    while (first < last) {
      const std::size_t middle = first + (last - first) / 2;
      const TimeInterval interval = controls.intervals[middle];
      if (time_s < interval.begin_s)
        last = middle;
      else if (time_s >= interval.end_s)
        first = middle + 1;
      else
        return true;
    }
    return false;
  }
}  // namespace curf::radio
#undef CURF_RECEIVE_HD
