// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Owning CPHD metadata values without CUDA, DLPack or XML dependencies.
 */
#ifndef CURF_INCLUDE_CURF_IO_CPHD_METADATA_HPP_
#define CURF_INCLUDE_CURF_IO_CPHD_METADATA_HPP_
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "curf/io/cphd_metadata.h"

namespace curf::io::cphd {
  /** @brief Stored uncompressed encoding; numbers count bytes per complete complex sample. */
  enum class SampleFormat : std::uint32_t {
    cf8 = CURF_CPHD_CF8,
    ci4 = CURF_CPHD_CI4,
    ci2 = CURF_CPHD_CI2
  };
  /** @brief Declared domain without implicit transforms. */
  enum class SampleDomain : std::uint32_t { fx = CURF_CPHD_FX, toa = CURF_CPHD_TOA };
  /** @brief Explicit scaling for decoder-only calls; file-aware reads honor declared AmpSF. */
  enum class AmplitudeScaling : std::uint32_t {
    none = CURF_CPHD_SCALING_NONE,
    amp_sf = CURF_CPHD_SCALING_AMP_SF
  };

  /** @brief Deep-copyable native field description; no dependency on an open file or XML parser. */
  struct PvpField {
    std::string name, format;
    std::uint64_t offset_bytes, size_bytes;
  };

  /** @brief Deep-copyable record schema; suitable for decoding saved records after file close. */
  struct PvpSchema {
    std::uint64_t record_bytes;
    std::vector<PvpField> fields;
  };

  /** @brief Value snapshot of declared format/sign metadata and the preserved XML document. */
  struct Metadata {
    std::string version, xml;
    SampleFormat sample_format;
    SampleDomain sample_domain;
    std::int32_t fourier_sign;
    bool has_amp_sf;
    std::uint64_t channel_count;
  };

  /** @brief Value snapshot of one channel; serialized offsets are relative to their blocks. */
  struct ChannelInfo {
    std::string identifier;
    std::int64_t vectors, samples;
    std::uint64_t signal_byte_offset, pvp_byte_offset;
  };

  /** @brief Owned structured metadata entry, preserving native names, text and attributes. */
  struct MetadataEntry {
    std::uint64_t parent;
    curf_cphd_metadata_kind kind;
    std::string name, value;
  };

  /**
   * @brief Deep-copyable structured CPHD metadata, independent of files and XML parser objects.
   * Ordered entries preserve standard sections and extensions without a second incomplete schema.
   * Caller-supplied collection/scientific facts are never inferred. Creation checks parent
   * ordering; the writer additionally validates storage and required product metadata before
   * publication.
   */
  struct ProductMetadata {
    std::vector<MetadataEntry> entries;

    /** @brief Append an element and optional text; parent must refer to an earlier element. */
    std::uint64_t add_element(std::uint64_t parent, std::string name, std::string value = {}) {
      const auto index = entries.size();
      entries.push_back({parent, CURF_CPHD_METADATA_ELEMENT, std::move(name), {}});
      if (!value.empty()) entries.push_back({index, CURF_CPHD_METADATA_TEXT, {}, std::move(value)});
      return index;
    }

    /** @brief Append one attribute, including explicit namespace declarations. */
    void add_attribute(std::uint64_t parent, std::string name, std::string value) {
      entries.push_back({parent, CURF_CPHD_METADATA_ATTRIBUTE, std::move(name), std::move(value)});
    }
  };

  /** @brief Deep-copyable support-array identity and native byte layout. */
  struct SupportArrayInfo {
    std::string identifier;
    std::uint64_t rows, columns, bytes_per_element, byte_offset;
  };

  /** @brief Conservative current-request staging estimates; excludes retained capacity/history. */
  using ReadRequirements = curf_cphd_read_requirements;

}  // namespace curf::io::cphd
#endif  // CURF_INCLUDE_CURF_IO_CPHD_METADATA_HPP_
