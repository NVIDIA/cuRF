// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "curf/abi.h"
#include "curf/contract.h"
#include "curf/io/cphd_writer.h"

/** @brief Preserve machine-readable failure details in a standalone strict C11 consumer. */
static void check(curf_status status, const curf_error* error) {
  if (status != CURF_SUCCESS) {
    fprintf(stderr, "%s: %s\n", error->operation, error->message);
    exit(1);
  }
}

/** @brief Bound request-local storage, never allocate from declared whole-collection extents. */
static void* storage(uint64_t bytes) {
  if (bytes > SIZE_MAX) exit(1);
  void* value = malloc((size_t)(bytes ? bytes : 1));
  if (!value) exit(1);
  return value;
}

int main(int argc, char** argv) {
  if (argc != 3) return 1;
  if (strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) != 0 ||
      strcmp(curf_io_contract_digest(), CURF_CONTRACT_DIGEST) != 0)
    return 1;
  curf_error error = CURF_ERROR_INIT;
  curf_cphd_file* file = NULL;
  curf_cphd_writer* writer = NULL;
  check(curf_cphd_open(argv[1], strlen(argv[1]), &file, &error), &error);
  const curf_cphd_metadata_entry* entries = NULL;
  uint64_t count = 0;
  check(curf_cphd_get_product_metadata(file, &entries, &count, &error), &error);
  check(curf_cphd_writer_create(argv[2],
                                strlen(argv[2]),
                                entries,
                                count,
                                &writer,
                                CURF_CPHD_CREATE_REPLACE,
                                &error),
        &error);
  curf_cphd_metadata metadata;
  check(curf_cphd_get_metadata(file, &metadata, &error), &error);
  for (uint64_t index = 0; index < metadata.channel_count; ++index) {
    curf_cphd_channel_info channel;
    check(curf_cphd_get_channel(file, &channel, (int64_t)index, &error), &error);
    uint64_t signal_bytes = 0, pvp_bytes = 0;
    check(curf_cphd_read_sizes(file, &signal_bytes, &pvp_bytes, (int64_t)index, 1, &error), &error);
    void* signal = storage(signal_bytes);
    void* pvp = storage(pvp_bytes);
    for (int64_t row = channel.vectors; row-- > 0;) {
      check(curf_cphd_read_pvp_records(file, pvp, pvp_bytes, (int64_t)index, row, 1, &error),
            &error);
      check(curf_cphd_write_pvp_records(writer, pvp, pvp_bytes, (int64_t)index, row, 1, &error),
            &error);
      check(
          curf_cphd_read_stored_signal(file, signal, signal_bytes, (int64_t)index, row, 1, &error),
          &error);
      check(curf_cphd_write_stored_signal(writer,
                                          signal,
                                          signal_bytes,
                                          (int64_t)index,
                                          row,
                                          1,
                                          &error),
            &error);
    }
    free(signal);
    free(pvp);
  }
  check(curf_cphd_support_array_count(file, &count, &error), &error);
  for (uint64_t index = 0; index < count; ++index) {
    curf_cphd_support_info info;
    check(curf_cphd_get_support_array(file, &info, index, &error), &error);
    const uint64_t bytes = info.columns * info.bytes_per_element;
    void* row = storage(bytes);
    for (uint64_t first = 0; first < info.rows; ++first) {
      check(curf_cphd_read_support_array(file, row, bytes, index, first, 1, &error), &error);
      check(curf_cphd_write_support_array(writer, row, bytes, index, first, 1, &error), &error);
    }
    free(row);
  }
  check(curf_cphd_close(&file, &error), &error);
  check(curf_cphd_writer_finalize(writer, &error), &error);
  curf_cphd_writer_status status;
  check(curf_cphd_writer_get_status(writer, &status, &error), &error);
  if (!status.finalized || status.poisoned || status.pending_signal_vectors ||
      status.pending_pvp_vectors)
    return 1;
  check(curf_cphd_writer_close(&writer, &error), &error);
  return 0;
}
