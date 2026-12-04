// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <curf/core/types.hpp>
#include <curf/simulation/data.hpp>

namespace curf::scene::detail {
  // The PulseBlock fields the synthesis and truth kernels read, passed by value
  // in its place. A PulseBlock is 4,032 bytes, 64-byte aligned, and mostly host
  // views the kernels never touch; passing it put every synthesis kernel's
  // parameters just over 4 KiB, where some sizes do not load on Ampere
  // (kParamLayoutLimit). This is about 1.5 KiB with 8-byte alignment. Members
  // keep the PulseBlock names, so kernel code reads pulse.device.tx_time,
  // pulse.header.tx_count and pulse.channels as before.
  struct SynthesisPulse {
    struct Header {
      std::int64_t window_begin;
      std::int32_t window_count, tx_count;
    } header;
    std::int64_t tx_per_ramp;  ///< transmitters_per_ramp(PulseBlock), from host views
    TensorView channels;
    TensorView pol_channels;
    PulseBlockDevice device;
  };

  inline SynthesisPulse synthesis_pulse(const PulseBlock& pulse) noexcept {
    return {{pulse.header.window_begin, pulse.header.window_count, pulse.header.tx_count},
            transmitters_per_ramp(pulse),
            pulse.channels,
            pulse.pol_channels,
            pulse.device};
  }

#if defined(__CUDACC__)
  __host__ __device__
#endif
      inline std::int64_t
      transmitters_per_ramp(const SynthesisPulse& pulse) noexcept {
    return pulse.tx_per_ramp;
  }
}  // namespace curf::scene::detail
