// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_CPHD_WRITER_HPP_
#define CURF_SRC_DETAIL_CPHD_WRITER_HPP_
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <string>

#include "curf/io/cphd_writer.h"
#include "io/cphd/reader.hpp"

namespace curf::detail::cphd {
  /** @brief Own unpublished file/layout and compact interval ledgers, without collection payloads.
   */
  class Writer {
   public:
    Writer(std::string path,
           const curf_cphd_metadata_entry* entries,
           std::uint64_t count,
           curf_cphd_create_mode mode);
    ~Writer();
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;
    void close();
    void finalize();
    curf_cphd_metadata metadata() const;
    curf_cphd_writer_status status() const;
    void write(const void* bytes,
               std::uint64_t size,
               std::int64_t channel,
               std::int64_t first,
               std::int64_t count,
               bool pvp);
    void write_support(const void* bytes,
                       std::uint64_t size,
                       std::uint64_t index,
                       std::uint64_t first,
                       std::uint64_t count);
    void write_host(const DLTensor* samples,
                    const DLTensor* amp_sf,
                    std::int64_t channel,
                    std::int64_t first,
                    std::int64_t count,
                    curf_cphd_conversion conversion);
    void write_device(const DLTensor* samples,
                      const DLTensor* amp_sf,
                      std::int64_t channel,
                      std::int64_t first,
                      std::int64_t count,
                      curf_cphd_conversion conversion,
                      cudaStream_t stream);

   private:
    /** @brief Refuse invalid host controls before either numerical encoding or device submission.
     */
    void validate_signal(std::int64_t channel,
                         std::int64_t first,
                         std::int64_t count,
                         std::int64_t samples,
                         int bits,
                         bool supplied_scales,
                         curf_cphd_conversion conversion) const;
    struct State;
    std::unique_ptr<State> state_;
  };
}  // namespace curf::detail::cphd
#endif  // CURF_SRC_DETAIL_CPHD_WRITER_HPP_
