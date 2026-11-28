// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Input refusals and launch sizing of the receiver hardware effects.
 */
#include "src/common.hpp"

namespace curf::receiver_hw {
  Status check_input(const SignalDescription& in, const InputRefusals& refusals) noexcept {
    const Status status = radio::check_description(in, kReceiveDomains);
    if (!is_ok(status)) return status;
    if (in.domain == Domain::fd_stepped) return unsupported(refusals.stepped_fd);
    if (in.quantization_step > 0) return invalid(refusals.quantized);
    return success();
  }

  Status grid_for(std::size_t elements, unsigned& blocks) noexcept {
    const std::size_t count = elements / 256 + static_cast<std::size_t>(elements % 256 != 0);
    if (count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      return unsupported("receiver hardware launch exceeds the CUDA grid");
    blocks = static_cast<unsigned>(count);
    return success();
  }
}  // namespace curf::receiver_hw
