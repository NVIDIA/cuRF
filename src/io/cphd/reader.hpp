// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_CPHD_READER_HPP_
#define CURF_SRC_DETAIL_CPHD_READER_HPP_
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "curf/io/cphd.h"
#include "curf/io/cphd_device.h"

namespace curf::detail::cphd {

  /** @brief Report a malformed file or native I/O failure through the common diagnostic contract.
   */
  [[noreturn]] void io_failure(std::string_view message, int native = 0);

  /** @brief Construct a checked borrowed string, permitting null only for empty input. */
  std::string_view text(const char* data, std::uint64_t bytes);

  /** @brief Construct a view into stable private string storage. */
  curf_cphd_string borrowed(const std::string& value);

  /** @brief Hide retained CUDA staging while keeping metadata-only files free of CUDA work. */
  class DeviceStaging {
   public:
    DeviceStaging();
    ~DeviceStaging();
    DeviceStaging(const DeviceStaging&) = delete;
    DeviceStaging& operator=(const DeviceStaging&) = delete;
    void read(class Reader& file,
              const DLTensor* output,
              std::int64_t channel,
              std::int64_t first,
              std::int64_t count,
              cudaStream_t stream);
    void finish();

   private:
    struct State;
    std::unique_ptr<State> state_;
  };

  /** @brief Own immutable metadata and one positional-read file descriptor, without GPU state. */
  class Reader {
   public:
    explicit Reader(std::string path);
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    /** @brief Consume the native descriptor and report errno, without retrying Linux close. */
    int close();
    void read_device(const DLTensor* output,
                     std::int64_t channel,
                     std::int64_t first,
                     std::int64_t count,
                     cudaStream_t stream);
    const std::string* joined_xml_text(std::uint64_t element) const {
      const auto found = joined_xml_text_.find(element);
      return found == joined_xml_text_.end() ? nullptr : &found->second;
    }
    curf_cphd_metadata metadata() const;
    curf_cphd_channel_info channel(std::int64_t index) const;
    curf_cphd_pvp_schema schema() const;
    const std::vector<curf_cphd_metadata_entry>& product_metadata() const;
    std::uint64_t support_count() const;
    curf_cphd_support_info support(std::uint64_t index) const;
    void read_support(void* output,
                      std::uint64_t capacity,
                      std::uint64_t index,
                      std::uint64_t first,
                      std::uint64_t count) const;
    curf_cphd_read_requirements requirements(std::int64_t channel,
                                             std::int64_t count,
                                             std::uint32_t precision) const;
    const curf_cphd_pvp_field& field(std::string_view name) const;
    std::uint64_t size(std::int64_t channel, std::int64_t count, bool pvp) const;
    void read(void* output,
              std::uint64_t capacity,
              std::int64_t channel,
              std::int64_t first,
              std::int64_t count,
              bool pvp) const;

   private:
    friend class DeviceStaging;

    /** @brief Parse ASCII/XML and validate every declared channel span before publication. */
    void parse();
    /** @brief Fill an exact requested interval, retrying interrupted/short positional reads. */
    void read_at(std::uint64_t offset, void* output, std::uint64_t bytes) const;
    void check_range(std::int64_t channel, std::int64_t first, std::int64_t count) const;

    struct Channel {
      std::string identifier;
      std::int64_t vectors, samples;
      std::uint64_t signal_offset, pvp_offset;
    };

    struct Field {
      std::string name, format;
      std::uint64_t offset, size;
    };

    struct Support {
      std::string identifier;
      std::uint64_t rows, columns, element_bytes, offset;
    };

    struct Entry {
      std::uint64_t parent;
      curf_cphd_metadata_kind kind;
      std::string name, value;
    };

    std::vector<Support> support_;
    std::vector<Entry> entries_;
    std::unordered_map<std::uint64_t, std::string> joined_xml_text_;
    std::vector<curf_cphd_metadata_entry> entry_views_;
    std::uint64_t support_offset_ = 0;
    std::mutex staging_mutex_;
    std::unique_ptr<DeviceStaging> staging_;
    int fd_ = -1;
    std::uint64_t file_bytes_ = 0, record_bytes_ = 0, signal_offset_ = 0, pvp_offset_ = 0;
    curf_cphd_sample_format sample_format_ = CURF_CPHD_CF8;
    curf_cphd_sample_domain sample_domain_ = CURF_CPHD_FX;
    int sign_ = 0;
    bool amp_sf_ = false;
    std::string xml_, version_;
    std::vector<Channel> channels_;
    std::vector<Field> fields_;
    std::vector<curf_cphd_pvp_field> schema_;
  };

  /** @brief Decode a declared native PVP word type without passing integer bits through double. */
  void decode_field(const void* records,
                    std::uint64_t bytes,
                    const curf_cphd_pvp_field& field,
                    std::uint64_t stride,
                    const DLTensor* output,
                    std::int64_t vectors);

  /** @brief Encode a checked native field without changing unrelated record bytes. */
  void encode_field(const DLTensor* values,
                    const curf_cphd_pvp_field& field,
                    void* records,
                    std::uint64_t capacity,
                    std::uint64_t stride,
                    std::int64_t vectors);

  /** @brief Decode stored signal into a validated CPU/pinned tensor, with explicit matching scale
   * input. */
  void decode_signal(const void* stored,
                     std::uint64_t bytes,
                     const DLTensor* scales,
                     const DLTensor* output,
                     curf_cphd_sample_format format,
                     std::int64_t vectors,
                     std::int64_t samples,
                     curf_cphd_amplitude_scaling scaling);

  /** @brief Validate and enqueue MatX encoded-signal interpretation without retained resources. */
  void decode_device(const DLTensor* stored,
                     const DLTensor* scales,
                     const DLTensor* output,
                     curf_cphd_sample_format format,
                     std::int64_t vectors,
                     std::int64_t samples,
                     curf_cphd_amplitude_scaling scaling,
                     cudaStream_t stream);

  /** @brief Read selected standard native SAR fields with shared bounded staging and no
   * conversions.
   */
  curf_cphd_spotlight_metadata read_spotlight(const Reader&,
                                              const curf_cphd_spotlight_outputs&,
                                              std::int64_t channel,
                                              std::int64_t first,
                                              std::int64_t count);
  void read_sar_metadata(const Reader& file,
                         const curf_cphd_sar_metadata_outputs& outputs,
                         std::int64_t channel,
                         std::int64_t first,
                         std::int64_t count);

  /** @brief Read one native field or scaled signal using request-local host staging. */
  void read_field(const Reader& file,
                  const DLTensor* output,
                  std::int64_t channel,
                  std::int64_t first,
                  std::int64_t count,
                  std::string_view name);
  void read_signal(const Reader& file,
                   const DLTensor* output,
                   std::int64_t channel,
                   std::int64_t first,
                   std::int64_t count);
}  // namespace curf::detail::cphd
#endif  // CURF_SRC_DETAIL_CPHD_READER_HPP_
