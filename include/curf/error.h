// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Bounded C statuses and caller-owned diagnostic storage.
 */

#ifndef CURF_INCLUDE_CURF_ERROR_H_
#define CURF_INCLUDE_CURF_ERROR_H_

#include <stdint.h>

/**
 * @brief Host validation/submission result, separate from asynchronous CUDA completion.
 */
typedef int32_t curf_status;

#define CURF_SUCCESS INT32_C(0)
#define CURF_ERROR_INVALID_ARGUMENT INT32_C(1)
#define CURF_ERROR_NOT_SUPPORTED INT32_C(2)
#define CURF_ERROR_OUT_OF_MEMORY INT32_C(3)
#define CURF_ERROR_CUDA INT32_C(4)
#define CURF_ERROR_BACKEND INT32_C(5)
#define CURF_ERROR_IO INT32_C(6)
#define CURF_ERROR_INTERNAL INT32_C(7)

#define CURF_ERROR_DOMAIN_NONE UINT32_C(0)
#define CURF_ERROR_DOMAIN_CUDA_RUNTIME UINT32_C(1)
#define CURF_ERROR_DOMAIN_CUDA_DRIVER UINT32_C(2)
#define CURF_ERROR_DOMAIN_CUFFT UINT32_C(3)
#define CURF_ERROR_DOMAIN_MATX UINT32_C(4)
#define CURF_ERROR_DOMAIN_SYSTEM UINT32_C(5)
#define CURF_ERROR_DOMAIN_CUBLAS UINT32_C(6)
#define CURF_ERROR_DOMAIN_CUSOLVER UINT32_C(7)

#define CURF_ERROR_OPERATION_TRUNCATED UINT32_C(1)
#define CURF_ERROR_MESSAGE_TRUNCATED UINT32_C(2)

/**
 * @brief Caller-owned bounded diagnostics for a single C call.
 *
 * Optional caller-owned output. Calls clear supplied records on success and initialize
 * all fields on failure. Only CURF_SUCCESS means host validation/submission succeeded;
 * CUDA completion and scientific validity remain separate. NONE has native_code zero.
 * Text is NUL-terminated; truncation is in bytes and may split UTF-8 code points.
 */
typedef struct curf_error {
  uint32_t domain;      ///< Native error domain; NONE means no native backend code.
  uint32_t flags;       ///< Byte-truncation flags for operation/message text.
  int64_t native_code;  ///< Domain-specific native code, zero for NONE.
  char operation[64];   ///< NUL-terminated operation name.
  char message[512];    ///< NUL-terminated bounded failure description.
} curf_error;

#define CURF_ERROR_INIT \
  {                     \
    0, 0, 0, {0}, { 0 } \
  }

#endif  // CURF_INCLUDE_CURF_ERROR_H_
