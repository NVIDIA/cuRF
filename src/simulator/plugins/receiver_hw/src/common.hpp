// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Pieces shared by the receiver hardware effects.
 *
 * The effects act on c64 sqrt(W) [channel, window, sample] signals in the
 * time domains. The domain masks, description and call checks and the prepare
 * lifecycle are the ones every receiver effect uses
 * (curf/simulation/radio/receiver_effect.hpp). Every apply() checks the call before it
 * queues work and then launches on the caller's stream only; nothing in apply
 * waits for the GPU.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/receiver_effect.hpp>
#include <limits>

namespace curf::receiver_hw {
  using radio::domain_bit;
  using radio::kReceiveDomains;
  using radio::kTimeDomains;
  inline constexpr std::uint32_t kFastTimeDomain = domain_bit(Domain::fast_time);

  // The effects read per-window values on the device, so they accept any
  // number of windows per block.
  inline constexpr std::size_t kAnyWindowCount = std::numeric_limits<std::size_t>::max();

  // Model identity of an effect; every receiver hardware effect is version 1.0.
  inline constexpr ModelInfo effect_info(const char* type, ReusePolicy reuse) noexcept {
    return {type, "IReceiverEffect", 1, 0, 0, reuse};
  }

  // An effect's own refusals of the inputs the receive-chain order rules
  // exclude, naming the effect. Every effect advertises all receive domains
  // from domains(), so these messages, not the receive stage's generic one,
  // reach the user.
  struct InputRefusals {
    const char* stepped_fd;  // the input is stepped FD
    const char* quantized;   // the input is already quantized (after the ADC)
  };

  // Check a description with radio::check_description, then refuse stepped FD
  // and quantized input with the effect's messages.
  Status check_input(const SignalDescription& in, const InputRefusals& refusals) noexcept;

  // 256-thread blocks covering `elements`, within the 32-bit grid limit.
  Status grid_for(std::size_t elements, unsigned& blocks) noexcept;
}  // namespace curf::receiver_hw
