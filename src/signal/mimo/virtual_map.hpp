// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <vector>

#include "common/processing/resources.hpp"
#include "curf/signal/virtual_array.h"

struct curf_virtual_channel_assembly {
  std::vector<curf_array_position> positions;
  std::int64_t tx, rx;
  const std::int64_t* offsets = nullptr;
  const std::int64_t* members = nullptr;
  const std::int64_t* firing_slots = nullptr;
  void* storage = nullptr;
  int device = -1;

  curf_virtual_channel_assembly() = default;
  curf_virtual_channel_assembly(const curf_virtual_channel_assembly&) = delete;
  curf_virtual_channel_assembly& operator=(const curf_virtual_channel_assembly&) = delete;
  ~curf_virtual_channel_assembly();
  void check_device() const;
};

struct curf_tdm_virtual_channel_assembly : curf_virtual_channel_assembly {};

namespace curf::detail {
  struct VirtualDimensions {
    std::int64_t tx, rx, channels;
  };

  inline VirtualDimensions virtual_dimensions(const curf_virtual_channel_assembly& assembly) {
    return {assembly.tx, assembly.rx, static_cast<std::int64_t>(assembly.positions.size())};
  }

  struct DeviceVirtualMap {
    std::int64_t tx, rx, channels;
    const std::int64_t* offsets;
    const std::int64_t* members;
    const std::int64_t* firing_slots;
  };

  inline DeviceVirtualMap device_virtual_map(const curf_virtual_channel_assembly& assembly) {
    return {assembly.tx,
            assembly.rx,
            virtual_dimensions(assembly).channels,
            assembly.offsets,
            assembly.members,
            assembly.firing_slots};
  }

  struct VirtualMapping {
    std::int64_t tx, rx;
    std::vector<curf_array_position> positions;
    std::vector<std::int64_t> offsets{0}, members, slots;
    std::size_t unique_count;

    VirtualDimensions dimensions() const {
      return {tx, rx, static_cast<std::int64_t>(positions.size())};
    }
  };

  VirtualMapping make_virtual_mapping(curf_virtual_geometry geometry);
  VirtualMapping make_tdm_virtual_mapping(curf_tdm_geometry config);
  void warn_if_omitted(const VirtualMapping& map, curf_assembly_policy policy);
  // Callers validate context and reject capture before preparing device storage.
  struct TemporaryVirtualMap {
    AsyncMemory storage;
    DeviceVirtualMap view;

    TemporaryVirtualMap(VirtualMapping& map, cudaStream_t stream);
  };
}  // namespace curf::detail
