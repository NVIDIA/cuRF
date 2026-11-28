// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_CONSUMERS_COMMON_GRAPH_HPP_
#define CURF_TESTS_CONSUMERS_COMMON_GRAPH_HPP_

#include <cuda_runtime_api.h>

#include "common/cuda.hpp"

namespace curf_example {
  /**
   * @brief Application-owned CUDA graph; all referenced payloads/context outlive this object.
   * @details The caller first warms the chain successfully and observes its completion on the
   * recording stream. Allocation-node graphs use one executable and are not cloned. Calls sharing
   * payloads are serialized explicitly by the application. This is not a public library resource.
   */
  class Graph {
   public:
    /// @brief Record a prepared chain and instantiate it; recording executes no numerical work.
    template <typename Function>
    Graph(cudaStream_t stream, Function function) {
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      try {
        function();
      } catch (...) {
        static_cast<void>(cudaStreamEndCapture(stream, &graph_));
        if (graph_) static_cast<void>(cudaGraphDestroy(graph_));
        throw;
      }
      const auto ended = cudaStreamEndCapture(stream, &graph_);
      if (ended != cudaSuccess) {
        if (graph_) static_cast<void>(cudaGraphDestroy(graph_));
        check(ended);
      }
      const auto instantiated = cudaGraphInstantiateWithFlags(&executable_, graph_, 0);
      if (instantiated != cudaSuccess) {
        static_cast<void>(cudaGraphDestroy(graph_));
        check(instantiated);
      }
    }

    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    /// @brief Retire graph references; the caller separately observes outstanding GPU completion.
    ~Graph() {
      if (executable_) static_cast<void>(cudaGraphExecDestroy(executable_));
      if (graph_) static_cast<void>(cudaGraphDestroy(graph_));
    }

    /// @brief Enqueue replay on the application's explicitly ordered stream.
    void launch(cudaStream_t stream) const { check(cudaGraphLaunch(executable_, stream)); }

   private:
    cudaGraph_t graph_{};
    cudaGraphExec_t executable_{};
  };
}  // namespace curf_example
#endif  // CURF_TESTS_CONSUMERS_COMMON_GRAPH_HPP_
