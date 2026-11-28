// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "src/common/contract_validation.hpp"

namespace curf {
  // Checks identity and counts only; receive and source counts may differ.
  Status validate(const BlockHeader& header, ContractId expected_id) noexcept {
    const Status status = contract(header.contract, expected_id);
    if (!is_ok(status)) return status;

    if (header.block_index < 0 || header.window_begin < 0 || header.window_count < 0 ||
        header.window_begin > std::numeric_limits<std::int64_t>::max() - header.window_count ||
        header.tx_count < 0 || header.reserved0 != 0)
      return failure(StatusCode::invalid_argument, "invalid block counts or reserved fields");
    for (std::uint8_t value : header.reserved)
      if (value != 0) return failure(StatusCode::invalid_argument, "nonzero block reserved byte");
    return success();
  }
}  // namespace curf
