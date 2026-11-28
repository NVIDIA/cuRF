// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <curf/core/types.hpp>
#include <type_traits>

static_assert(sizeof(curf::ContractId) == 8);
static_assert(sizeof(curf::c64) == 8);
static_assert(sizeof(curf::c128) == 16);
static_assert(sizeof(curf::ci16) == 4);
static_assert(sizeof(double) == 8);
static_assert(sizeof(curf::Epoch) == 8);
static_assert(sizeof(curf::TensorView) == 56);
static_assert(offsetof(curf::TensorView, dtype) == 8);
static_assert(offsetof(curf::TensorView, device_id) == 12);
static_assert(offsetof(curf::TensorView, shape) == 16);
static_assert(sizeof(curf::Status) == 16);
static_assert(sizeof(curf::RngKey) == 16);
static_assert(sizeof(curf::WorkLimits) == 24);
static_assert(std::is_standard_layout_v<curf::TensorView>);
static_assert(std::is_trivially_copyable_v<curf::TensorView>);
static_assert(std::is_trivially_copyable_v<curf::c64>);
static_assert(std::is_trivially_copyable_v<double>);

int main() {
  curf::TensorView absent{};
  return absent.empty() ? 0 : 1;
}
