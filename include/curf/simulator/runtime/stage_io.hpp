// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Defines the borrowed stage-call views used by installed plug-ins.
 *
 * The executor supplies model bindings, input message descriptors, prepared
 * output tensors and an output-publication callback. These small ABI objects
 * own no models or tensor storage. Their pointers are valid for the active
 * callback; copy/retain the appropriate owner before keeping payloads longer.
 * CUDA ordering is supplied by BlockContext and the executor, not by accessors.
 */
#pragma once

#include <cstddef>
#include <curf/simulation/model_bindings.hpp>
#include <curf/simulator/stage.hpp>
#include <type_traits>

namespace curf {
  /**
   * Borrow an outer contract POD and its tensor-owner handle. bytes describes
   * the POD, not the total nested payload size. Copying either this descriptor
   * or its ContractOwner does not retain storage. The executor orders connected
   * input readiness before execute; a direct caller must provide that ordering.
   */
  struct MessageView {
    ContractId contract{};
    const void* data = nullptr;
    std::size_t bytes = 0;
    ContractOwner owner{};  ///< Borrowed. Copying this handle acquires no reference.
  };

  /** Port-indexed borrowed inputs; an absent optional port has no data. */
  class Inputs {
   public:
    const MessageView* data = nullptr;
    std::size_t count = 0;
    /** Return a present port, or null for a missing, absent or invalid index. */
    const MessageView* at(std::size_t port) const noexcept {
      return data != nullptr && port < count && data[port].data ? &data[port] : nullptr;
    }
  };

  /** Borrow the executor's publisher; state is opaque callback context. */
  class Outputs {
   public:
    void* state = nullptr;
    /** The executor's callback; call it through publish(). */
    Status (*publish_fn)(void* state,
                         std::size_t port,
                         ContractId contract,
                         const void* view,
                         std::size_t bytes,
                         const ContractOwner& owner) noexcept = nullptr;
    /**
     * Publish one contract POD through the installed callback. The executor
     * copies the POD into its message storage, checks declared capacity and
     * retains a nonempty owner for nested private storage. An empty owner is
     * valid only when payloads use the declared runtime-owned output storage.
     * This wrapper does not wait for CUDA completion. Propagate callback errors;
     * a failed use registration may still require executor drain/quarantine.
     */
    Status publish(std::size_t port,
                   ContractId contract,
                   const void* view,
                   std::size_t bytes,
                   const ContractOwner& owner = {}) noexcept {
      return publish_fn ? publish_fn(state, port, contract, view, bytes, owner)
                        : Status{StatusCode::invalid_argument, "no output publisher"};
    }
  };

  /**
   * Borrow one execute call's header, stage scratch/persistent storage and
   * prepared output lookup. exec.workspace belongs to this stage call, whereas
   * persistent is the stage's prepared store. Neither view transfers ownership.
   * Bound model scratch is resolved separately by model_call_context; do not
   * pass stage scratch as an assumed model workspace. state is runtime-private.
   */
  class BlockContext {
   public:
    const BlockHeader* header = nullptr;  ///< header of the block this call processes
    ExecCtx exec{};
    TensorView persistent{};
    void* state = nullptr;
    /** The executor's callback; call it through output_tensor(). */
    Status (*output_tensor_fn)(void* state,
                               std::size_t port,
                               std::size_t tensor,
                               TensorView& out) noexcept = nullptr;
    /** Return the call's CUDA stream; this performs no synchronization. */
    cudaStream_t stream() const noexcept { return exec.stream; }
    /**
     * Borrow a preallocated output tensor by port and tensor ordinal. Its view
     * describes capacity; the stage checks the required shape and writes only
     * admitted extents. No allocation, resize or publication occurs here. An
     * unavailable callback returns invalid_argument; otherwise forward its status.
     */
    Status output_tensor(std::size_t port, std::size_t tensor, TensorView& out) const noexcept {
      return output_tensor_fn ? output_tensor_fn(state, port, tensor, out)
                              : Status{StatusCode::invalid_argument, "no output tensors"};
    }
  };

  static_assert(std::is_standard_layout_v<ModelBindings>);
  static_assert(std::is_standard_layout_v<BlockContext>);
  static_assert(std::is_standard_layout_v<Inputs>);
  static_assert(std::is_standard_layout_v<Outputs>);
}  // namespace curf
