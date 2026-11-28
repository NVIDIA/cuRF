// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief SICD host authoring, coverage and atomic publication.
 */
#ifndef CURF_INCLUDE_CURF_IO_SICD_WRITER_H_
#define CURF_INCLUDE_CURF_IO_SICD_WRITER_H_

#include "curf/io/sicd.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Create a private sibling file from complete metadata and the requested publication mode.
 */
CURF_API curf_status curf_sicd_writer_create(curf_sicd_string path,
                                             const curf_sicd_metadata* metadata,
                                             curf_sicd_writer** out,
                                             curf_sicd_create_mode mode,
                                             curf_error* error);
/** @brief Query pending pixels, coverage use and writer state. */
CURF_API curf_status curf_sicd_writer_get_status(const curf_sicd_writer* writer,
                                                 curf_sicd_writer_status* out,
                                                 curf_error* error);
/** @brief Write a disjoint window from a host tensor. Narrowing requires explicit conversion. */
CURF_API curf_status curf_sicd_write_image_host(curf_sicd_writer* writer,
                                                const DLTensor* input,
                                                int64_t row,
                                                int64_t column,
                                                curf_sicd_write_conversion conversion,
                                                curf_error* error);
/** @brief Verify complete coverage and atomically publish. Incomplete coverage leaves the writer
 * usable. */
CURF_API curf_status curf_sicd_writer_finalize(curf_sicd_writer* writer, curf_error* error);
/** @brief Consume the writer and discard any unpublished output. */
CURF_API curf_status curf_sicd_writer_close(curf_sicd_writer** writer, curf_error* error);

#ifdef __cplusplus
}
#endif

#endif  // CURF_INCLUDE_CURF_IO_SICD_WRITER_H_
