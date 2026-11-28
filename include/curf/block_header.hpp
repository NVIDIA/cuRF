// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <curf/core/types.hpp>
#include <iterator>
#include <limits>
#include <string_view>
#include <type_traits>

namespace curf {
  /**
   * Shared block identity and counts. tx_count (T) includes look-back
   * transmissions from earlier blocks, while window_count (W) counts only this
   * block's receive windows, so T and W can differ. Absolute time is epoch plus
   * each declared offset. Reserved fields must be zero.
   */
  struct alignas(64) BlockHeader {  // host POD, 128 bytes
    ContractId contract;
    std::uint64_t run_id;
    std::uint64_t scenario_id;
    std::uint32_t receiver_id;
    std::uint32_t presence;  ///< bitmask of the optional fields this contract carries
    std::int64_t block_index;
    std::int64_t window_begin;      ///< first receive-window index on this receiver's timeline
    std::int32_t window_count;      ///< W
    std::int32_t tx_count;          ///< T, look-back transmissions included
    std::uint64_t reserved0;        ///< zero; transmission IDs live in tx.transmission_id
    Epoch epoch;                    ///< block reference time; device times are offsets from it
    std::uint64_t scene_version;    ///< equals the run's SceneSnapshot::version
    std::uint64_t provenance_hash;  ///< opaque caller value from the block list
    std::uint8_t reserved[40];      ///< explicit padding to 128 bytes
  };

  /**
   * Whether two headers name the same acquisition block: run, scenario, receiver, block, window
   * range, transmit count, epoch, scene version and provenance. The contract and presence fields
   * are excluded, so the pulse, truth and product records of one block compare equal.
   */
  inline bool same_acquisition(const BlockHeader& left, const BlockHeader& right) noexcept {
    return left.run_id == right.run_id && left.scenario_id == right.scenario_id &&
           left.receiver_id == right.receiver_id && left.block_index == right.block_index &&
           left.window_begin == right.window_begin && left.window_count == right.window_count &&
           left.tx_count == right.tx_count && left.epoch.gps_ns == right.epoch.gps_ns &&
           left.scene_version == right.scene_version &&
           left.provenance_hash == right.provenance_hash;
  }

}  // namespace curf
