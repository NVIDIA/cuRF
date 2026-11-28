// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_IO_PACKED_IQ_H_
#define CURF_IO_PACKED_IQ_H_

#include <cuda_runtime_api.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/precision.h"
#include "curf/requirements.h"

#define CURF_PACKED_LSB_FIRST UINT32_C(1)
#define CURF_PACKED_MSB_FIRST UINT32_C(2)
#define CURF_PACKED_LITTLE_ENDIAN UINT32_C(1)
#define CURF_PACKED_BIG_ENDIAN UINT32_C(2)
#define CURF_PACKED_UNSIGNED UINT32_C(1)
#define CURF_PACKED_TWOS_COMPLEMENT UINT32_C(2)
#define CURF_PACKED_OFFSET_BINARY UINT32_C(3)
#define CURF_PACKED_CODE_LEVELS UINT32_C(4)
#define CURF_PACKED_INVALID_VALUE UINT32_C(1)

/** Positions refer to the logical uint8 sequence. stream_bit_order selects
 * the bit read first in each source byte. Starting at each field's own first
 * bit, divide it into consecutive groups of eight bits, with any short group
 * last. code_bit_order orders significance inside each group; byte_order
 * orders group significance (little puts the first group at the low end).
 * value = scale * mapped_code + bias, rounded to output precision.
 */
typedef struct curf_packed_iq_component {
  uint64_t start_bit, sample_stride_bits, row_stride_bits;
  uint32_t width_bits, stream_bit_order, code_bit_order, byte_order, mapping;
  double scale, bias;
} curf_packed_iq_component;

/** I and Q each have their own placement, so this value describes either
 * interleaved or planar storage. Rows contain samples_per_row except for an
 * optional short final row. The output is a logical vector of sample_count.
 */
typedef struct curf_packed_iq_layout {
  int64_t sample_count, samples_per_row;
  curf_packed_iq_component i, q;
} curf_packed_iq_layout;

#ifdef __cplusplus
extern "C" {
#endif

/** Host-only sizing. Returns the minimum logical bytes required and a
 * complex vector output plus one required uint32 device status scalar.
 */
CURF_API curf_status curf_decode_packed_iq_requirements(const curf_packed_iq_layout* layout,
                                                        curf_precision precision,
                                                        curf_processing_requirements* output,
                                                        uint64_t* minimum_input_bytes,
                                                        curf_error* error);

/** Decode CUDA uint8 bytes into a CUDA complex float/double vector.
 * Each CODE_LEVELS component requires a device lookup vector of output real
 * precision with 2**width_bits values. Null lookup for integer mappings.
 * Each invalid mapped/scaled sample writes (NaN,NaN) and sets device_status.
 * Supports CUDA Graph capture with fixed tensor addresses and layout.
 * Input storage, lookup tables and output payloads stay live through completion.
 */
CURF_API curf_status curf_decode_packed_iq(const DLTensor* bytes,
                                           const curf_packed_iq_layout* layout,
                                           const DLTensor* i_levels,
                                           const DLTensor* q_levels,
                                           const DLTensor* output,
                                           const DLTensor* device_status,
                                           cudaStream_t stream,
                                           curf_error* error);

#ifdef __cplusplus
}
#endif
#endif
