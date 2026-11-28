// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <curf/simulation/interfaces.hpp>
namespace curf {
  /** One configured slot-to-model binding; the pipeline retains the model. */
  struct ModelBinding {
    std::uint32_t slot;  ///< index into the declaring ModelSlotInfo array
    IModel* model;
  };

  /**
   * Borrowed configuration-time bindings; slot IDs need not be contiguous. A
   * repeated slot has one entry per listed model, in list order.
   */
  class ModelBindings {
   public:
    const ModelBinding* data = nullptr;
    std::size_t count = 0;
    /** Find the index-th model bound to `slot`, or return null when there is none. */
    IModel* at(std::uint32_t slot, std::size_t index = 0) const noexcept {
      if (data == nullptr) return nullptr;
      for (std::size_t i = 0; i < count; ++i)
        if (data[i].slot == slot && index-- == 0) return data[i].model;
      return nullptr;
    }
    /** Number of models bound to `slot`. */
    std::size_t size(std::uint32_t slot) const noexcept {
      std::size_t n = 0;
      for (std::size_t i = 0; data != nullptr && i < count; ++i) n += data[i].slot == slot;
      return n;
    }
  };

}  // namespace curf
