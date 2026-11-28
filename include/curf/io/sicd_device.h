// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Stream-ordered SICD device reads and synchronous device writes.
 */
#ifndef CURF_INCLUDE_CURF_IO_SICD_DEVICE_H_
#define CURF_INCLUDE_CURF_IO_SICD_DEVICE_H_

#include <cuda_runtime_api.h>

#include "curf/io/sicd_writer.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Queue the final transfer on stream. Keep the output payload alive through stream
 * completion. */
CURF_API curf_status curf_sicd_read_image_device(curf_sicd_file* file,
                                                 const DLTensor* output,
                                                 int64_t row,
                                                 int64_t column,
                                                 cudaStream_t stream,
                                                 curf_error* error);
/** @brief Finish transfer and file I/O before returning. Keep the source stable through the call.
 */
CURF_API curf_status curf_sicd_write_image_device(curf_sicd_writer* writer,
                                                  const DLTensor* input,
                                                  int64_t row,
                                                  int64_t column,
                                                  curf_sicd_write_conversion conversion,
                                                  cudaStream_t stream,
                                                  curf_error* error);

#ifdef __cplusplus
}
#endif

#endif  // CURF_INCLUDE_CURF_IO_SICD_DEVICE_H_
