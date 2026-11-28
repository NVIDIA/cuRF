// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace curf::scene::detail {
  // Carriers per batch from which synthesis splits each sample's carriers
  // across a thread block, and, with scratch and no echo history, computes
  // each carrier's sample-independent terms once.
  inline constexpr int kLargeBatchCarriers = 1024;
  // Recurrence partial sums: thread blocks per (window, channel, sample tile).
  inline constexpr int kCarrierGroups = 128;
  // Fast-time recurrence: samples per tile.
  inline constexpr int kTdTile = 16;

}  // namespace curf::scene::detail
