// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>
#include <library_types.h>

#include <cstddef>
#include <cstdint>

namespace curf::detail {
  /// Size a packed chunk for the supplied matrix element width.
  std::int64_t hermitian_chunk_size(std::int64_t channels,
                                    std::int64_t items,
                                    std::size_t element_bytes);

  /// Eager in-place solve of packed column-major Hermitian matrices on stream.
  /// Values are real and ascending. With vectors, each input matrix becomes the
  /// paired column-major eigenvector matrix. The caller owns device info[i].
  /// The call waits for submitted work and checks call-level backend failures.
  void solve_packed_hermitian(void* matrices,
                              void* eigenvalues,
                              int* info,
                              std::int64_t channels,
                              std::int64_t items,
                              cudaDataType complex_type,
                              bool vectors,
                              cudaStream_t stream);
}  // namespace curf::detail
