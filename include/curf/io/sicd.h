// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief SICD file ownership and synchronous host image windows.
 */
#ifndef CURF_INCLUDE_CURF_IO_SICD_H_
#define CURF_INCLUDE_CURF_IO_SICD_H_

#include <dlpack/dlpack.h>

#include "curf/io/sicd_metadata.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Open a counted native path and inspect metadata without loading image pixels. */
CURF_API curf_status curf_sicd_open(curf_sicd_string path, curf_sicd_file** out, curf_error* error);
/** @brief Consume the file owner and drain retained CUDA work. Serialize close against all calls.
 */
CURF_API curf_status curf_sicd_close(curf_sicd_file** file, curf_error* error);
/** @brief Borrow immutable metadata through the open file lifetime. */
CURF_API curf_status curf_sicd_get_metadata(const curf_sicd_file* file,
                                            const curf_sicd_metadata** out,
                                            curf_error* error);
/** @brief Read a zero-based stored-image window. The rank-two output tensor defines its extent. */
CURF_API curf_status curf_sicd_read_image_host(const curf_sicd_file* file,
                                               const DLTensor* output,
                                               int64_t row,
                                               int64_t column,
                                               curf_error* error);

#ifdef __cplusplus
}
#endif

#endif  // CURF_INCLUDE_CURF_IO_SICD_H_
