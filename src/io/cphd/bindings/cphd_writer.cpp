// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/io/cphd_writer.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/processing/c_api_guard.hpp"
#include "curf/io/cphd_device.h"
#include "io/cphd/reader.hpp"
#include "io/cphd/writer.hpp"

/** @brief Keep writer filesystem, metadata and coverage resources behind the C boundary. */
struct curf_cphd_writer : curf::detail::cphd::Writer {
  using Writer::Writer;
};

namespace {
  /** @brief Refuse null required pointers before accessing caller records or opaque owners. */
  template <typename T>
  T& required(T* pointer) {
    if (!pointer) throw std::invalid_argument("Required CPHD writer handle or output is null");
    return *pointer;
  }
}  // namespace

extern "C" curf_status curf_cphd_writer_create(const char* path,
                                               uint64_t bytes,
                                               const curf_cphd_metadata_entry* entries,
                                               uint64_t count,
                                               curf_cphd_writer** output,
                                               curf_cphd_create_mode mode,
                                               curf_error* error) {
  return curf::detail::guard_call("curf_cphd_writer_create", error, [&] {
    required(output);
    const auto view = curf::detail::cphd::text(path, bytes);
    auto writer = std::make_unique<curf_cphd_writer>(std::string(view), entries, count, mode);
    *output = writer.release();
  });
}

extern "C" curf_status curf_cphd_writer_close(curf_cphd_writer** writer, curf_error* error) {
  return curf::detail::guard_call("curf_cphd_writer_close", error, [&] {
    if (writer) {
      std::unique_ptr<curf_cphd_writer> owner(std::exchange(*writer, nullptr));
      if (owner) owner->close();
    }
  });
}

extern "C" curf_status curf_cphd_writer_get_metadata(const curf_cphd_writer* writer,
                                                     curf_cphd_metadata* output,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_cphd_writer_get_metadata", error, [&] {
    required(output) = required(writer).metadata();
  });
}

extern "C" curf_status curf_cphd_writer_get_status(const curf_cphd_writer* writer,
                                                   curf_cphd_writer_status* output,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_cphd_writer_get_status", error, [&] {
    required(output) = required(writer).status();
  });
}

extern "C" curf_status curf_cphd_write_stored_signal(curf_cphd_writer* writer,
                                                     const void* bytes,
                                                     uint64_t size,
                                                     int64_t channel,
                                                     int64_t first,
                                                     int64_t count,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_cphd_write_stored_signal", error, [&] {
    required(writer).write(bytes, size, channel, first, count, false);
  });
}

extern "C" curf_status curf_cphd_write_pvp_records(curf_cphd_writer* writer,
                                                   const void* bytes,
                                                   uint64_t size,
                                                   int64_t channel,
                                                   int64_t first,
                                                   int64_t count,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_cphd_write_pvp_records", error, [&] {
    required(writer).write(bytes, size, channel, first, count, true);
  });
}

extern "C" curf_status curf_cphd_write_support_array(curf_cphd_writer* writer,
                                                     const void* bytes,
                                                     uint64_t size,
                                                     uint64_t index,
                                                     uint64_t first,
                                                     uint64_t count,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_cphd_write_support_array", error, [&] {
    required(writer).write_support(bytes, size, index, first, count);
  });
}

extern "C" curf_status curf_cphd_write_signal_host(curf_cphd_writer* writer,
                                                   const DLTensor* samples,
                                                   const DLTensor* amp_sf,
                                                   int64_t channel,
                                                   int64_t first,
                                                   int64_t count,
                                                   curf_cphd_conversion conversion,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_cphd_write_signal_host", error, [&] {
    required(writer).write_host(samples, amp_sf, channel, first, count, conversion);
  });
}

extern "C" curf_status curf_cphd_write_signal_device(curf_cphd_writer* writer,
                                                     const DLTensor* samples,
                                                     const DLTensor* amp_sf,
                                                     int64_t channel,
                                                     int64_t first,
                                                     int64_t count,
                                                     curf_cphd_conversion conversion,
                                                     cudaStream_t stream,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_cphd_write_signal_device", error, [&] {
    required(writer).write_device(samples, amp_sf, channel, first, count, conversion, stream);
  });
}

extern "C" curf_status curf_cphd_writer_finalize(curf_cphd_writer* writer, curf_error* error) {
  return curf::detail::guard_call("curf_cphd_writer_finalize", error, [&] {
    required(writer).finalize();
  });
}
