// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/io/cphd.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/processing/c_api_guard.hpp"
#include "curf/contract.h"
#include "curf/io/cphd_device.hpp"
#include "io/cphd/reader.hpp"

/** @brief Keep all parser/native state behind the C handle. */
struct curf_cphd_file : curf::detail::cphd::Reader {
  using Reader::Reader;
};

namespace {
  namespace impl = curf::detail::cphd;

  /// @brief Validate required opaque handles/outputs before reading their storage.
  template <typename T>
  T& required(T* pointer) {
    if (!pointer) throw std::invalid_argument("Required CPHD handle or output is null");
    return *pointer;
  }
}  // namespace

extern "C" const char* curf_io_contract_digest(void) { return CURF_CONTRACT_DIGEST; }

extern "C" curf_status curf_cphd_open(const char* path,
                                      uint64_t bytes,
                                      curf_cphd_file** output,
                                      curf_error* error) {
  return curf::detail::guard_call("curf_cphd_open", error, [&] {
    required(output);
    const auto view = impl::text(path, bytes);
    if (view.empty() || view.find('\0') != view.npos)
      throw std::invalid_argument("CPHD path is empty or contains an embedded NUL");
    auto file = std::make_unique<curf_cphd_file>(std::string(view));
    *output = file.release();
  });
}

extern "C" curf_status curf_cphd_close(curf_cphd_file** file, curf_error* error) {
  return curf::detail::guard_call("curf_cphd_close", error, [&] {
    if (file) {
      std::unique_ptr<curf_cphd_file> owner(std::exchange(*file, nullptr));
      if (owner)
        if (const int native = owner->close()) impl::io_failure("Closing CPHD file failed", native);
    }
  });
}

extern "C" curf_status curf_cphd_get_metadata(const curf_cphd_file* file,
                                              curf_cphd_metadata* output,
                                              curf_error* error) {
  return curf::detail::guard_call("curf_cphd_get_metadata", error, [&] {
    required(output) = required(file).metadata();
  });
}

extern "C" curf_status curf_cphd_get_channel(const curf_cphd_file* file,
                                             curf_cphd_channel_info* output,
                                             int64_t channel,
                                             curf_error* error) {
  return curf::detail::guard_call("curf_cphd_get_channel", error, [&] {
    required(output) = required(file).channel(channel);
  });
}

extern "C" curf_status curf_cphd_get_pvp_schema(const curf_cphd_file* file,
                                                curf_cphd_pvp_schema* output,
                                                curf_error* error) {
  return curf::detail::guard_call("curf_cphd_get_pvp_schema", error, [&] {
    required(output) = required(file).schema();
  });
}

extern "C" curf_status curf_cphd_read_sizes(const curf_cphd_file* file,
                                            uint64_t* signal,
                                            uint64_t* pvp,
                                            int64_t channel,
                                            int64_t count,
                                            curf_error* error) {
  return curf::detail::guard_call("curf_cphd_read_sizes", error, [&] {
    required(signal);
    required(pvp);
    if (signal == pvp) throw std::invalid_argument("CPHD byte-count outputs must be disjoint");
    const auto signal_bytes = required(file).size(channel, count, false);
    const auto pvp_bytes = file->size(channel, count, true);
    *signal = signal_bytes;
    *pvp = pvp_bytes;
  });
}

extern "C" curf_status curf_cphd_read_stored_signal(const curf_cphd_file* file,
                                                    void* output,
                                                    uint64_t capacity,
                                                    int64_t channel,
                                                    int64_t first,
                                                    int64_t count,
                                                    curf_error* error) {
  return curf::detail::guard_call("curf_cphd_read_stored_signal", error, [&] {
    required(file).read(output, capacity, channel, first, count, false);
  });
}

extern "C" curf_status curf_cphd_read_pvp_records(const curf_cphd_file* file,
                                                  void* output,
                                                  uint64_t capacity,
                                                  int64_t channel,
                                                  int64_t first,
                                                  int64_t count,
                                                  curf_error* error) {
  return curf::detail::guard_call("curf_cphd_read_pvp_records", error, [&] {
    required(file).read(output, capacity, channel, first, count, true);
  });
}

extern "C" curf_status curf_cphd_decode_pvp_field(const void* records,
                                                  uint64_t capacity,
                                                  const curf_cphd_pvp_field* field,
                                                  uint64_t stride,
                                                  const DLTensor* output,
                                                  int64_t vectors,
                                                  curf_error* error) {
  return curf::detail::guard_call("curf_cphd_decode_pvp_field", error, [&] {
    impl::decode_field(records, capacity, required(field), stride, output, vectors);
  });
}

extern "C" curf_status curf_cphd_read_pvp_field(const curf_cphd_file* file,
                                                const DLTensor* output,
                                                int64_t channel,
                                                int64_t first,
                                                int64_t count,
                                                const char* field,
                                                uint64_t field_bytes,
                                                curf_error* error) {
  return curf::detail::guard_call("curf_cphd_read_pvp_field", error, [&] {
    impl::read_field(required(file), output, channel, first, count, impl::text(field, field_bytes));
  });
}

extern "C" curf_status curf_cphd_read_spotlight(const curf_cphd_file* file,
                                                const curf_cphd_spotlight_outputs* outputs,
                                                curf_cphd_spotlight_metadata* metadata,
                                                int64_t channel,
                                                int64_t first,
                                                int64_t count,
                                                curf_error* error) {
  return curf::detail::guard_call("curf_cphd_read_spotlight", error, [&] {
    auto& result = required(metadata);
    result = impl::read_spotlight(required(file), required(outputs), channel, first, count);
  });
}

extern "C" curf_status curf_cphd_read_sar_metadata(const curf_cphd_file* file,
                                                   const curf_cphd_sar_metadata_outputs* outputs,
                                                   int64_t channel,
                                                   int64_t first,
                                                   int64_t count,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_cphd_read_sar_metadata", error, [&] {
    impl::read_sar_metadata(required(file), required(outputs), channel, first, count);
  });
}

extern "C" curf_status curf_cphd_decode_signal_host(const void* stored,
                                                    uint64_t capacity,
                                                    const DLTensor* amp_sf,
                                                    const DLTensor* output,
                                                    curf_cphd_sample_format format,
                                                    int64_t vectors,
                                                    int64_t samples,
                                                    curf_cphd_amplitude_scaling scaling,
                                                    curf_error* error) {
  return curf::detail::guard_call("curf_cphd_decode_signal_host", error, [&] {
    impl::decode_signal(stored, capacity, amp_sf, output, format, vectors, samples, scaling);
  });
}

extern "C" curf_status curf_cphd_read_signal_host(const curf_cphd_file* file,
                                                  const DLTensor* output,
                                                  int64_t channel,
                                                  int64_t first,
                                                  int64_t count,
                                                  curf_error* error) {
  return curf::detail::guard_call("curf_cphd_read_signal_host", error, [&] {
    impl::read_signal(required(file), output, channel, first, count);
  });
}

extern "C" curf_status curf_cphd_decode_signal_device(const DLTensor* stored,
                                                      const DLTensor* scales,
                                                      const DLTensor* output,
                                                      curf_cphd_sample_format format,
                                                      int64_t vectors,
                                                      int64_t samples,
                                                      curf_cphd_amplitude_scaling scaling,
                                                      cudaStream_t stream,
                                                      curf_error* error) {
  return curf::detail::guard_call("curf_cphd_decode_signal_device", error, [&] {
    impl::decode_device(stored, scales, output, format, vectors, samples, scaling, stream);
  });
}

extern "C" curf_status curf_cphd_read_signal_device(curf_cphd_file* file,
                                                    const DLTensor* output,
                                                    int64_t channel,
                                                    int64_t first,
                                                    int64_t count,
                                                    cudaStream_t stream,
                                                    curf_error* error) {
  return curf::detail::guard_call("curf_cphd_read_signal_device", error, [&] {
    required(file).read_device(output, channel, first, count, stream);
  });
}

extern "C" curf_status curf_cphd_get_product_metadata(const curf_cphd_file* file,
                                                      const curf_cphd_metadata_entry** entries,
                                                      uint64_t* count,
                                                      curf_error* error) {
  return curf::detail::guard_call("curf_cphd_get_product_metadata", error, [&] {
    required(entries);
    required(count);
    if (reinterpret_cast<const void*>(entries) == reinterpret_cast<const void*>(count))
      throw std::invalid_argument("CPHD metadata query outputs must be disjoint");
    const auto& values = required(file).product_metadata();
    *entries = values.data();
    *count = values.size();
  });
}

extern "C" curf_status curf_cphd_get_support_array(const curf_cphd_file* file,
                                                   curf_cphd_support_info* output,
                                                   uint64_t index,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_cphd_get_support_array", error, [&] {
    required(output) = required(file).support(index);
  });
}

extern "C" curf_status curf_cphd_support_array_count(const curf_cphd_file* file,
                                                     uint64_t* count,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_cphd_support_array_count", error, [&] {
    required(count) = required(file).support_count();
  });
}

extern "C" curf_status curf_cphd_read_support_array(const curf_cphd_file* file,
                                                    void* output,
                                                    uint64_t capacity,
                                                    uint64_t index,
                                                    uint64_t first,
                                                    uint64_t count,
                                                    curf_error* error) {
  return curf::detail::guard_call("curf_cphd_read_support_array", error, [&] {
    required(file).read_support(output, capacity, index, first, count);
  });
}

extern "C" curf_status curf_cphd_signal_read_requirements(const curf_cphd_file* file,
                                                          curf_cphd_read_requirements* output,
                                                          int64_t channel,
                                                          int64_t count,
                                                          curf_precision precision,
                                                          curf_error* error) {
  return curf::detail::guard_call("curf_cphd_signal_read_requirements", error, [&] {
    required(output) = required(file).requirements(channel, count, precision);
  });
}

extern "C" curf_status curf_cphd_encode_pvp_field(const DLTensor* input,
                                                  const curf_cphd_pvp_field* field,
                                                  void* records,
                                                  uint64_t capacity,
                                                  uint64_t stride,
                                                  int64_t vectors,
                                                  curf_error* error) {
  return curf::detail::guard_call("curf_cphd_encode_pvp_field", error, [&] {
    impl::encode_field(input, required(field), records, capacity, stride, vectors);
  });
}
