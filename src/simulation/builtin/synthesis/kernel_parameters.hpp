// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>

namespace curf::scene::detail {
  // Carriers per batch from which synthesis splits each sample's carriers
  // across a thread block, and, with scratch and no echo history, computes
  // each carrier's sample-independent terms once.
  inline constexpr int kLargeBatchCarriers = 1024;
  // Carriers per batch from which a fast-time batch that sums by sample
  // recurrence does so (with scratch), below kLargeBatchCarriers too. Below it
  // the binning and sort cost more than the direct sum saves: on an H100 with
  // 1,601 samples the two break even at 48 to 64 carriers for 128 and 512
  // windows, and at 1,000 carriers the recurrence is 6 to 8 times faster.
  inline constexpr int kTdRecurrenceCarriers = 64;
  // Recurrence partial sums: thread blocks per (window, channel, sample tile).
  inline constexpr int kCarrierGroups = 128;
  // Threads of a recurrence block; a carrier group holds this many carriers.
  inline constexpr unsigned kRecurrenceThreads = 128;
  // Carrier groups a fast-time recurrence over a batch of `carriers` can
  // fill: group g starts at sorted position g * kRecurrenceThreads of a tile's
  // range, and a tile's range holds at most `carriers`. Only these run and
  // keep partials; with few carriers the empty groups' blocks, stores and
  // reads otherwise set the cost (about 7 us per window at 1,601 samples).
  constexpr std::size_t td_recurrence_groups(std::size_t carriers) noexcept {
    const std::size_t needed = (carriers + kRecurrenceThreads - 1) / kRecurrenceThreads;
    return needed < 1 ? 1 : needed > kCarrierGroups ? kCarrierGroups : needed;
  }
  // Fast-time recurrence: samples per tile.
  inline constexpr int kTdTile = 16;
  // Stepped-FD frequency recurrence: samples per thread (its blocks have
  // kRecurrenceThreads threads). On H100 with 284k carriers a tile of 8
  // (76 registers) took 3.77 ms per block against 3.93 ms for 16; 32 exceeds
  // the static shared-memory limit of the reduction tree.
  inline constexpr int kRecurrenceTile = 8;
  // Sample tiles a recurrence launch can hold: its grid's y axis.
  inline constexpr long long kMaximumRecurrenceTiles = 65535;

  // Kernel parameters a little over 4 KiB that the driver refuses to load on
  // Ampere: the first launch returns cudaErrorNotSupported (seen on sm_86 with
  // R580 and R620 drivers, CUDA 13.0 and 13.1). ptxas places parameters from
  // constant-bank offset 0x160, so a 64-byte-aligned first parameter (PulseBlock,
  // 4,032 bytes) starts 32 bytes in. ptxas keeps the 4 KiB layout while the
  // parameters without that padding fit in 4,352 bytes, but the driver applies
  // the limit to the padded end, so a kernel whose parameters land in the 32
  // bytes between cannot load. A kernel above 4,352 bytes unpadded gets the
  // large-parameter layout and loads.
  inline constexpr std::size_t kParamLayoutLimit = 4352;
  inline constexpr std::size_t kParamBankOffset = 0x160;

  constexpr std::size_t align_param(std::size_t offset, std::size_t alignment) noexcept {
    return (offset + alignment - 1) / alignment * alignment;
  }

  // Whether a kernel taking Params by value stays out of that window.
  template <class... Params>
  constexpr bool loadable_params() noexcept {
    std::size_t unpadded = 0, banked = kParamBankOffset;
    ((unpadded = align_param(unpadded, alignof(Params)) + sizeof(Params),
      banked = align_param(banked, alignof(Params)) + sizeof(Params)),
     ...);
    return unpadded > kParamLayoutLimit || banked - kParamBankOffset <= kParamLayoutLimit;
  }

  template <class Kernel>
  struct LoadableKernel;
  template <class... Params>
  struct LoadableKernel<void(Params...)> {
    static constexpr bool value = loadable_params<Params...>();
  };

}  // namespace curf::scene::detail
