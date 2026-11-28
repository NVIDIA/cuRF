// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "io/cphd/reader.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <tinyxml2.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/processing/diagnostics.hpp"
#include "curf/error.hpp"
#include "io/cphd/xml.hpp"

namespace curf::detail::cphd {
  namespace {
    using xml::child;
    using xml::integer;
    using xml::number;
    using xml::qualified;
    using xml::required;
    using xml::trim;
    using xml::xml_namespace;

    /// @brief Preserve the distinction between unsupported profiles and malformed files.
    [[noreturn]] void unsupported_profile(std::string_view message) {
      curf_error error = CURF_ERROR_INIT;
      write_error(&error, 0, 0, {}, message);
      throw Error(CURF_ERROR_NOT_SUPPORTED, error);
    }

    /// @brief Keep checked serialized arithmetic within Linux positional-read and host size limits.
    std::uint64_t product(std::uint64_t a, std::uint64_t b) {
      if (b && a > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / b)
        io_failure("CPHD size arithmetic overflows signed file offsets");
      return a * b;
    }

    /// @brief Check interval containment without adding untrusted offsets and sizes.
    void within(std::uint64_t offset, std::uint64_t bytes, std::uint64_t capacity) {
      if (bytes > capacity || offset > capacity - bytes)
        io_failure("Declared CPHD interval exceeds its containing block/file");
    }

    /// @brief Reject overlap of distinct serialized blocks or channel arrays.
    void disjoint(std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges) {
      std::sort(ranges.begin(), ranges.end());
      for (std::size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second)
          io_failure("Overlapping CPHD blocks, channels or PVP fields");
    }
  }  // namespace

  void io_failure(std::string_view message, int native) {
    curf_error diagnostic = CURF_ERROR_INIT;
    write_error(&diagnostic,
                native ? CURF_ERROR_DOMAIN_SYSTEM : CURF_ERROR_DOMAIN_NONE,
                native,
                {},
                message);
    throw Error(CURF_ERROR_IO, diagnostic);
  }

  std::string_view text(const char* data, std::uint64_t bytes) {
    if ((!data && bytes) ||
        bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      throw std::invalid_argument("Invalid counted CPHD string");
    return bytes ? std::string_view(data, static_cast<std::size_t>(bytes)) : std::string_view{};
  }

  curf_cphd_string borrowed(const std::string& value) { return {value.data(), value.size()}; }

  Reader::Reader(std::string path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) io_failure("Cannot open CPHD file", errno);
    try {
      struct stat info {};

      if (::fstat(fd_, &info) != 0) io_failure("Cannot inspect CPHD file", errno);
      if (!S_ISREG(info.st_mode) || info.st_size < 0)
        io_failure("CPHD input must be a regular file with a finite size");
      file_bytes_ = static_cast<std::uint64_t>(info.st_size);
      parse();
    } catch (...) {
      close();
      throw;
    }
  }

  Reader::~Reader() {
    try {
      close();
    } catch (...) {
      // Staging cleanup retains allocations if completion cannot be established.
    }
  }

  int Reader::close() {
    std::lock_guard lock(staging_mutex_);
    const int descriptor = std::exchange(fd_, -1);
    const int native = descriptor >= 0 && ::close(descriptor) != 0 ? errno : 0;
    if (staging_) staging_->finish();
    return native;
  }

  void Reader::read_device(const DLTensor* output,
                           std::int64_t channel,
                           std::int64_t first,
                           std::int64_t count,
                           cudaStream_t stream) {
    std::lock_guard lock(staging_mutex_);
    if (!staging_) staging_ = std::make_unique<DeviceStaging>();
    staging_->read(*this, output, channel, first, count, stream);
  }

  void Reader::read_at(std::uint64_t offset, void* output, std::uint64_t bytes) const {
    within(offset, bytes, file_bytes_);
    auto* next = static_cast<char*>(output);
    while (bytes) {
      const auto request = static_cast<std::size_t>(std::min<std::uint64_t>(bytes, 1U << 30));
      const auto received = ::pread(fd_, next, request, static_cast<off_t>(offset));
      if (received < 0 && errno == EINTR) continue;
      if (received < 0) io_failure("CPHD positional read failed", errno);
      if (received == 0) io_failure("Premature EOF while reading CPHD file");
      offset += static_cast<std::uint64_t>(received);
      bytes -= static_cast<std::uint64_t>(received);
      next += received;
    }
  }

  void Reader::parse() {
    // Read only the ASCII header here. A byte bound also limits a missing-newline header.
    std::string header;
    while (header.size() < (64U << 10)) {
      char byte = 0;
      read_at(header.size(), &byte, 1);
      header += byte;
      if (header.ends_with("\f\n")) break;
    }
    if (!header.ends_with("\f\n"))
      io_failure("CPHD ASCII header exceeds 64 KiB or lacks its terminator");
    const auto first_line = header.find('\n');
    if (trim(std::string_view(header).substr(0, first_line)) != "CPHD/1.1.0")
      unsupported_profile("Supported CPHD version is 1.1.0");
    version_ = "1.1.0";
    std::map<std::string, std::string> values;
    for (auto begin = first_line + 1; begin < header.size();) {
      const auto end = header.find('\n', begin);
      const auto line = std::string_view(header).substr(begin, end - begin);
      const auto separator = line.find(":=");
      if (separator != line.npos &&
          !values.emplace(trim(line.substr(0, separator)), trim(line.substr(separator + 2))).second)
        io_failure("Duplicate CPHD ASCII header key");
      begin = end + 1;
    }
    auto value = [&](const char* key) {
      const auto found = values.find(key);
      if (found == values.end()) io_failure("Missing required CPHD block size/offset");
      return number(found->second);
    };
    const auto xml_offset = value("XML_BLOCK_BYTE_OFFSET"), xml_bytes = value("XML_BLOCK_SIZE");
    pvp_offset_ = value("PVP_BLOCK_BYTE_OFFSET");
    signal_offset_ = value("SIGNAL_BLOCK_BYTE_OFFSET");
    const auto pvp_bytes = value("PVP_BLOCK_SIZE"), signal_bytes = value("SIGNAL_BLOCK_SIZE");
    std::vector<std::pair<std::uint64_t, std::uint64_t>> blocks{{0, header.size()}};
    auto block = [&](std::uint64_t offset, std::uint64_t bytes) {
      within(offset, bytes, file_bytes_);
      if (bytes) blocks.emplace_back(offset, offset + bytes);
    };
    block(xml_offset, xml_bytes);
    block(xml_offset + xml_bytes, 2);
    block(pvp_offset_, pvp_bytes);
    block(signal_offset_, signal_bytes);
    std::uint64_t support_bytes = 0;
    if (values.contains("SUPPORT_BLOCK_SIZE") || values.contains("SUPPORT_BLOCK_BYTE_OFFSET")) {
      support_offset_ = value("SUPPORT_BLOCK_BYTE_OFFSET");
      support_bytes = value("SUPPORT_BLOCK_SIZE");
      block(support_offset_, support_bytes);
    }
    disjoint(blocks);
    if (!xml_bytes) io_failure("Empty CPHD XML block");
    if (xml_bytes > (64ULL << 20)) {
      curf_error error = CURF_ERROR_INIT;
      write_error(&error, 0, 0, {}, "CPHD XML exceeds the initial 64 MiB metadata profile");
      throw Error(CURF_ERROR_NOT_SUPPORTED, error);
    }
    std::array<char, 2> separator{};
    read_at(xml_offset + xml_bytes, separator.data(), separator.size());
    if (separator != std::array<char, 2>{'\f', '\n'})
      io_failure("CPHD XML block lacks its form-feed/newline terminator");
    xml_.resize(static_cast<std::size_t>(xml_bytes));
    read_at(xml_offset, xml_.data(), xml_bytes);
    if (xml_.find('\0') != xml_.npos) io_failure("Embedded NUL in CPHD XML");
    tinyxml2::XMLDocument document;
    if (document.Parse(xml_.data(), xml_.size()) != tinyxml2::XML_SUCCESS)
      io_failure("Malformed CPHD XML");
    const auto* root = document.RootElement();
    if (!root || qualified(root) != std::make_pair(std::string_view("CPHD"), xml_namespace) ||
        root->NextSiblingElement())
      io_failure("Expected one CPHD 1.1.0 XML root in its declared namespace");
    // Snapshot ordered values independently of tinyxml2's document lifetime. All text, including
    // whitespace significant to extensions, namespace attributes and comments survives.
    std::function<void(const tinyxml2::XMLNode*, std::uint64_t)> snapshot;
    snapshot = [&](const tinyxml2::XMLNode* node, std::uint64_t parent) {
      if (entries_.size() >= 1000000)
        unsupported_profile("CPHD metadata exceeds one million structured entries");
      const auto index = entries_.size();
      if (const auto* element = node->ToElement()) {
        entries_.push_back({parent, CURF_CPHD_METADATA_ELEMENT, element->Name(), {}});
        for (const auto* attr = element->FirstAttribute(); attr; attr = attr->Next())
          entries_.push_back({index, CURF_CPHD_METADATA_ATTRIBUTE, attr->Name(), attr->Value()});
        const tinyxml2::XMLNode* first_text = nullptr;
        std::string* joined = nullptr;
        for (const auto* nested = element->FirstChild(); nested; nested = nested->NextSibling()) {
          if (nested->ToText()) {
            if (joined)
              joined->append(nested->Value());
            else if (first_text) {
              const auto entry = joined_xml_text_.try_emplace(index, first_text->Value()).first;
              joined = &entry->second;
              joined->append(nested->Value());
            } else {
              first_text = nested;
            }
          }
          snapshot(nested, index);
        }
      } else if (node->ToText()) {
        entries_.push_back({parent, CURF_CPHD_METADATA_TEXT, {}, node->Value()});
      } else if (node->ToComment()) {
        entries_.push_back({parent, CURF_CPHD_METADATA_COMMENT, {}, node->Value()});
      }
    };
    snapshot(root, CURF_CPHD_METADATA_ROOT);
    for (const auto& [key, content] : values)
      if (!xml::reserved_header_key(key))
        entries_.push_back({0, CURF_CPHD_METADATA_HEADER, key, content});
    for (const auto& entry : entries_)
      entry_views_.push_back(
          {entry.parent, entry.kind, borrowed(entry.name), borrowed(entry.value)});
    const auto* data = child(root, "Data");
    const auto encoding = required(data, "SignalArrayFormat");
    if (encoding == "CF8")
      sample_format_ = CURF_CPHD_CF8;
    else if (encoding == "CI4")
      sample_format_ = CURF_CPHD_CI4;
    else if (encoding == "CI2")
      sample_format_ = CURF_CPHD_CI2;
    else
      unsupported_profile("Unsupported CPHD signal encoding");
    const auto domain = required(child(root, "Global"), "DomainType");
    if (domain == "FX")
      sample_domain_ = CURF_CPHD_FX;
    else if (domain == "TOA")
      sample_domain_ = CURF_CPHD_TOA;
    else
      unsupported_profile("Unsupported CPHD sample domain");
    if (child(data, "SignalCompressionID"))
      unsupported_profile("Compressed CPHD is outside the supported profile");
    const auto sign = integer(required(child(root, "Global"), "SGN"));
    if (sign != -1 && sign != 1) io_failure("Invalid CPHD Fourier sign");
    sign_ = static_cast<int>(sign);
    record_bytes_ = number(required(data, "NumBytesPVP"));
    if (!record_bytes_ || record_bytes_ % 8)
      io_failure("CPHD PVP stride must be a positive multiple of eight");
    std::set<std::string> identifiers;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> signals, pvps;
    for (const auto* node = data->FirstChildElement(); node; node = node->NextSiblingElement()) {
      if (qualified(node).first != "Channel" || qualified(node).second != xml_namespace) continue;
      Channel channel{required(node, "Identifier"),
                      static_cast<std::int64_t>(number(required(node, "NumVectors"))),
                      static_cast<std::int64_t>(number(required(node, "NumSamples"))),
                      number(required(node, "SignalArrayByteOffset")),
                      number(required(node, "PVPArrayByteOffset"))};
      if (channel.vectors <= 0 || channel.samples <= 0 ||
          !identifiers.insert(channel.identifier).second)
        io_failure("Invalid or duplicate CPHD channel");
      const auto bytes = product(product(channel.vectors, channel.samples), sample_format_);
      const auto pbytes = product(channel.vectors, record_bytes_);
      within(channel.signal_offset, bytes, signal_bytes);
      within(channel.pvp_offset, pbytes, pvp_bytes);
      signals.emplace_back(channel.signal_offset, channel.signal_offset + bytes);
      pvps.emplace_back(channel.pvp_offset, channel.pvp_offset + pbytes);
      channels_.push_back(std::move(channel));
    }
    if (channels_.empty() || channels_.size() != number(required(data, "NumCPHDChannels")))
      io_failure("CPHD channel count does not match declared channels");
    identifiers.clear();
    std::vector<std::pair<std::uint64_t, std::uint64_t>> support_ranges;
    for (const auto* node = data->FirstChildElement(); node; node = node->NextSiblingElement()) {
      if (qualified(node) != std::make_pair(std::string_view("SupportArray"), xml_namespace))
        continue;
      Support array{required(node, "Identifier"),
                    number(required(node, "NumRows")),
                    number(required(node, "NumCols")),
                    number(required(node, "BytesPerElement")),
                    number(required(node, "ArrayByteOffset"))};
      if (!array.rows || !array.columns || !array.element_bytes ||
          !identifiers.insert(array.identifier).second)
        io_failure("Invalid or duplicate CPHD support array");
      const auto bytes = product(product(array.rows, array.columns), array.element_bytes);
      within(array.offset, bytes, support_bytes);
      support_ranges.emplace_back(array.offset, array.offset + bytes);
      support_.push_back(std::move(array));
    }
    if (const auto* declared = child(data, "NumSupportArrays")) {
      if (number(required(data, "NumSupportArrays")) != support_.size())
        io_failure("CPHD support-array count disagrees with Data");
    } else if (!support_.empty()) {
      io_failure("CPHD support-array count is missing");
    }
    disjoint(support_ranges);
    disjoint(signals);
    disjoint(pvps);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> field_ranges;
    identifiers.clear();
    const auto* pvp = child(root, "PVP");
    if (!pvp) io_failure("Missing CPHD PVP schema");
    // Paths are relative to the declared CPHD namespace. Escape AddedPVP names as one segment
    // so a literal slash/percent in a custom name cannot masquerade as a structural XML path.
    const auto segment = [](std::string_view name) {
      std::string result;
      constexpr char hex[] = "0123456789ABCDEF";
      for (unsigned char value : name) {
        if (value == '/' || value == '%') {
          result += '%';
          result += hex[value >> 4];
          result += hex[value & 15];
        } else {
          result += static_cast<char>(value);
        }
      }
      return result;
    };
    std::function<void(const tinyxml2::XMLElement*, const std::string&)> collect;
    collect = [&](const tinyxml2::XMLElement* parent, const std::string& prefix) {
      for (const auto* node = parent->FirstChildElement(); node;
           node = node->NextSiblingElement()) {
        if (qualified(node).second != xml_namespace) continue;
        const auto local = qualified(node).first;
        const std::string path = prefix + std::string(local);
        // A partial field is malformed, not a container. Otherwise a missing Offset could
        // silently remove a scientific control such as AmpSF from the validated schema.
        if (!child(node, "Offset") && !child(node, "Size") && !child(node, "Format") &&
            !child(node, "Name")) {
          const auto previous = fields_.size();
          collect(node, path + "/");
          if (fields_.size() == previous)
            io_failure("Empty CPHD PVP container or incomplete field");
          continue;
        }
        Field field{local == "AddedPVP" ? path + "/" + segment(required(node, "Name")) : path,
                    required(node, "Format"),
                    product(number(required(node, "Offset")), 8),
                    product(number(required(node, "Size")), 8)};
        within(field.offset, field.size, record_bytes_);
        if (!field.size || !identifiers.insert(field.name).second)
          io_failure("Empty or duplicate CPHD PVP field");
        field_ranges.emplace_back(field.offset, field.offset + field.size);
        fields_.push_back(std::move(field));
      }
    };
    collect(pvp, "");
    if (fields_.empty()) io_failure("Empty CPHD PVP schema");
    amp_sf_ = identifiers.contains("AmpSF");
    disjoint(field_ranges);
    for (const auto& field : fields_)
      schema_.push_back({borrowed(field.name), borrowed(field.format), field.offset, field.size});
  }

  curf_cphd_metadata Reader::metadata() const {
    return {borrowed(version_),
            borrowed(xml_),
            sample_format_,
            sample_domain_,
            sign_,
            static_cast<std::uint32_t>(amp_sf_),
            channels_.size()};
  }

  const std::vector<curf_cphd_metadata_entry>& Reader::product_metadata() const {
    return entry_views_;
  }

  std::uint64_t Reader::support_count() const { return support_.size(); }

  curf_cphd_support_info Reader::support(std::uint64_t index) const {
    if (index >= support_.size())
      throw std::invalid_argument("CPHD support-array index is out of bounds");
    const auto& array = support_[index];
    return {borrowed(array.identifier),
            array.rows,
            array.columns,
            array.element_bytes,
            array.offset};
  }

  void Reader::read_support(void* output,
                            std::uint64_t capacity,
                            std::uint64_t index,
                            std::uint64_t first,
                            std::uint64_t count) const {
    const auto array = support(index);
    if (first > array.rows || count > array.rows - first)
      throw std::invalid_argument("CPHD support row range is out of bounds");
    const auto stride = product(array.columns, array.bytes_per_element),
               bytes = product(count, stride);
    if (capacity < bytes || (bytes && !output))
      throw std::invalid_argument("CPHD support output capacity is insufficient");
    read_at(support_offset_ + array.byte_offset + product(first, stride), output, bytes);
  }

  curf_cphd_read_requirements Reader::requirements(std::int64_t channel_index,
                                                   std::int64_t count,
                                                   std::uint32_t precision) const {
    if (precision != 32 && precision != 64)
      throw std::invalid_argument("CPHD sample precision must be 32 or 64");
    const auto bytes = size(channel_index, count, false);
    const auto pvp = amp_sf_ ? size(channel_index, count, true) : 0;
    const auto factors = amp_sf_ ? product(count, 8) : 0;
    const auto aligned = bytes + (8 - bytes % 8) % 8;
    if (aligned > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) - factors ||
        aligned + factors >
            static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) - pvp)
      io_failure("CPHD staging size overflows signed extents");
    return {bytes,
            pvp,
            product(product(count, channel(channel_index).samples), precision / 4),
            count ? aligned + factors + pvp : 0,
            bytes,
            factors};
  }

  curf_cphd_channel_info Reader::channel(std::int64_t index) const {
    if (index < 0 || static_cast<std::uint64_t>(index) >= channels_.size())
      throw std::invalid_argument("CPHD channel index is out of range");
    const auto& c = channels_[index];
    return {borrowed(c.identifier), c.vectors, c.samples, c.signal_offset, c.pvp_offset};
  }

  curf_cphd_pvp_schema Reader::schema() const {
    return {record_bytes_, schema_.size(), schema_.data()};
  }

  const curf_cphd_pvp_field& Reader::field(std::string_view name) const {
    for (const auto& entry : schema_)
      if (text(entry.name.data, entry.name.size) == name) return entry;
    throw std::invalid_argument("Requested CPHD PVP field is absent");
  }

  void Reader::check_range(std::int64_t index, std::int64_t first, std::int64_t count) const {
    const auto info = channel(index);
    if (first < 0 || count < 0 || first > info.vectors || count > info.vectors - first)
      throw std::invalid_argument("CPHD vector range is out of bounds");
  }

  std::uint64_t Reader::size(std::int64_t index, std::int64_t count, bool pvp) const {
    check_range(index, 0, count);
    return product(count, pvp ? record_bytes_ : product(channel(index).samples, sample_format_));
  }

  void Reader::read(void* output,
                    std::uint64_t capacity,
                    std::int64_t index,
                    std::int64_t first,
                    std::int64_t count,
                    bool pvp) const {
    check_range(index, first, count);
    const auto bytes = size(index, count, pvp);
    if (bytes > capacity || (bytes && !output))
      throw std::invalid_argument("Insufficient CPHD raw output capacity");
    const auto info = channel(index);
    const auto stride = pvp ? record_bytes_ : product(info.samples, sample_format_);
    const auto offset =
        (pvp ? pvp_offset_ + info.pvp_byte_offset : signal_offset_ + info.signal_byte_offset);
    read_at(offset + product(first, stride), output, bytes);
  }
}  // namespace curf::detail::cphd
