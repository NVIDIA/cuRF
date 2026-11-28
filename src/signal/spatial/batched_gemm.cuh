// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

#include "common/processing/resources.hpp"

namespace curf::detail::spatial {
  struct BatchedGemmMatrix {
    cublasLtMatrixLayoutOpaque_t layout{};
    std::int64_t stride;
    int batch;

    BatchedGemmMatrix(cudaDataType type,
                      std::int64_t rows,
                      std::int64_t columns,
                      std::int64_t leading,
                      std::int64_t stride,
                      int batch,
                      cublasLtOrder_t order)
        : stride(stride), batch(batch) {
      cublaslt_check(cublasLtMatrixLayoutInit(&layout, type, rows, columns, leading));
      if (order != CUBLASLT_ORDER_COL)
        cublaslt_check(cublasLtMatrixLayoutSetAttribute(&layout,
                                                        CUBLASLT_MATRIX_LAYOUT_ORDER,
                                                        &order,
                                                        sizeof(order)));
      cublaslt_check(cublasLtMatrixLayoutSetAttribute(&layout,
                                                      CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                      &batch,
                                                      sizeof(batch)));
      cublaslt_check(cublasLtMatrixLayoutSetAttribute(&layout,
                                                      CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                      &stride,
                                                      sizeof(stride)));
    }

    std::uint32_t alignment(const void* data, std::size_t element_bytes) const noexcept {
      auto bits = reinterpret_cast<std::uintptr_t>(data);
      if (batch > 1) bits |= static_cast<std::uintptr_t>(stride) * element_bytes;
      return static_cast<std::uint32_t>(
          std::min<std::uintptr_t>(256, bits ? bits & (~bits + 1) : 256));
    }
  };

  template <class T>
  class ZeroWorkspaceBatchedGemm {
   public:
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    static constexpr cudaDataType type = sizeof(T) == 4 ? CUDA_C_32F : CUDA_C_64F;

    static BatchedGemmMatrix matrix(std::int64_t rows,
                                    std::int64_t columns,
                                    std::int64_t leading,
                                    std::int64_t stride,
                                    int batch,
                                    cublasLtOrder_t order) {
      return {type, rows, columns, leading, stride, batch, order};
    }

    // A null input address describes a staging allocation with CUDA's 256-byte alignment.
    static std::optional<ZeroWorkspaceBatchedGemm> select(cublasLtHandle_t handle,
                                                          cublasOperation_t transpose_b,
                                                          const BatchedGemmMatrix& a,
                                                          const BatchedGemmMatrix& b,
                                                          const BatchedGemmMatrix& output,
                                                          const void* lhs,
                                                          const void* rhs,
                                                          const void* destination) {
      ZeroWorkspaceBatchedGemm plan(handle, transpose_b, a, b, output);
      cublasLtMatmulPreferenceOpaque_t preference{};
      cublaslt_check(cublasLtMatmulPreferenceInit(&preference));
      const std::uint64_t workspace = 0;
      cublaslt_check(cublasLtMatmulPreferenceSetAttribute(&preference,
                                                          CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &workspace,
                                                          sizeof(workspace)));
      const std::uint32_t out_alignment = output.alignment(destination, 2 * sizeof(T));
      const std::array<std::uint32_t, 4> alignments{a.alignment(lhs, 2 * sizeof(T)),
                                                    b.alignment(rhs, 2 * sizeof(T)),
                                                    out_alignment,
                                                    out_alignment};
      constexpr std::array attributes{CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                                      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                                      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                                      CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES};
      for (std::size_t i = 0; i < attributes.size(); ++i)
        cublaslt_check(cublasLtMatmulPreferenceSetAttribute(&preference,
                                                            attributes[i],
                                                            &alignments[i],
                                                            sizeof(alignments[i])));
      cublasLtMatmulHeuristicResult_t candidate{};
      int found = 0;
      const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(handle,
                                                                   &plan.operation_,
                                                                   &plan.a_.layout,
                                                                   &plan.b_.layout,
                                                                   &plan.output_.layout,
                                                                   &plan.output_.layout,
                                                                   &preference,
                                                                   1,
                                                                   &candidate,
                                                                   &found);
      if (status == CUBLAS_STATUS_NOT_SUPPORTED) return std::nullopt;
      cublaslt_check(status);
      if (!found || candidate.state != CUBLAS_STATUS_SUCCESS || candidate.workspaceSize)
        return std::nullopt;
      plan.algorithm_ = candidate.algo;
      return plan;
    }

    // Actual pointers must preserve at least the alignments used for selection.
    void submit(const void* lhs, const void* rhs, void* destination, T scale, cudaStream_t stream) {
      alignas(2 * sizeof(T)) const std::array<T, 2> alpha{scale, T{}}, beta{};
      cublaslt_check(cublasLtMatmul(handle_,
                                    &operation_,
                                    alpha.data(),
                                    lhs,
                                    &a_.layout,
                                    rhs,
                                    &b_.layout,
                                    beta.data(),
                                    destination,
                                    &output_.layout,
                                    destination,
                                    &output_.layout,
                                    &algorithm_,
                                    nullptr,
                                    0,
                                    stream));
    }

   private:
    ZeroWorkspaceBatchedGemm(cublasLtHandle_t handle,
                             cublasOperation_t transpose_b,
                             const BatchedGemmMatrix& a,
                             const BatchedGemmMatrix& b,
                             const BatchedGemmMatrix& output)
        : handle_(handle), a_(a), b_(b), output_(output) {
      constexpr cublasComputeType_t compute =
          sizeof(T) == 4 ? CUBLAS_COMPUTE_32F_PEDANTIC : CUBLAS_COMPUTE_64F_PEDANTIC;
      cublaslt_check(cublasLtMatmulDescInit(&operation_, compute, type));
      cublaslt_check(cublasLtMatmulDescSetAttribute(&operation_,
                                                    CUBLASLT_MATMUL_DESC_TRANSB,
                                                    &transpose_b,
                                                    sizeof(transpose_b)));
    }

    cublasLtHandle_t handle_;
    BatchedGemmMatrix a_, b_, output_;
    cublasLtMatmulDescOpaque_t operation_{};
    cublasLtMatmulAlgo_t algorithm_{};
  };
}  // namespace curf::detail::spatial
