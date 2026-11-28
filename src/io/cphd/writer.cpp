// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "io/cphd/writer.hpp"

#include <fcntl.h>
#include <linux/fs.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <tinyxml2.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cfenv>  // NOLINT(build/c++11): C++20 thread-local conversion rounding.
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/processing/cuda_tensor.hpp"
#include "common/processing/scalar_controls.hpp"
#include "io/cphd/xml.hpp"

namespace curf::detail::cphd {
  namespace {
    constexpr auto schema_namespace = xml::xml_namespace;
    using xml::qualified;
    using Interval = std::pair<std::uint64_t, std::uint64_t>;
    using Coverage = std::vector<Interval>;

    /** @brief Accumulate checked file offsets without wrapping Linux's signed off_t range. */
    std::uint64_t sum(std::uint64_t first, std::uint64_t second) {
      return checked_span_add(first, second);
    }

    /** @brief Align block beginnings without floating-point or unchecked integer arithmetic. */
    std::uint64_t aligned(std::uint64_t value) { return sum(value, (64 - value % 64) % 64); }

    /** @brief Reuse the reader's namespace and duplicate checks for mutable metadata editing. */
    tinyxml2::XMLElement* child(tinyxml2::XMLElement* parent, std::string_view name) {
      return const_cast<tinyxml2::XMLElement*>(xml::child(parent, name));
    }

    /** @brief Require caller-supplied metadata; never synthesize scientific product facts. */
    tinyxml2::XMLElement* required(tinyxml2::XMLElement* parent, std::string_view name) {
      auto* node = child(parent, name);
      if (!node) throw std::invalid_argument("Missing CPHD product metadata: " + std::string(name));
      return node;
    }

    /** @brief Parse an exact nonnegative XML count with the existing checked string-to-integer
     * rule. */
    std::uint64_t integer(tinyxml2::XMLElement* parent, std::string_view name) {
      return xml::number(xml::required(parent, name));
    }

    /** @brief Rewrite derived layout fields while preserving the surrounding scientific metadata.
     */
    void number(tinyxml2::XMLElement* parent, std::string_view name, std::uint64_t value) {
      required(parent, name)->SetText(std::to_string(value).c_str());
    }

    /** @brief Copy a counted input string, rejecting embedded NUL and XML-invalid control bytes. */
    std::string value(curf_cphd_string input) {
      const auto view = text(input.data, input.size);
      for (unsigned char byte : view)
        if (byte == 0 || (byte < 32 && byte != 9 && byte != 10 && byte != 13))
          throw std::invalid_argument("Invalid XML metadata character");
      return std::string(view);
    }

    /** @brief Bound XML names to the qualified ASCII profile used by native CPHD and extensions. */
    void name(const std::string& input) {
      auto initial = [](unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
      };
      if (input.empty() || !initial(input.front()) ||
          std::count(input.begin(), input.end(), ':') > 1 || input.back() == ':')
        throw std::invalid_argument("Invalid qualified metadata name");
      bool after_colon = false;
      for (unsigned char c : input) {
        if (after_colon && !initial(c))
          throw std::invalid_argument("Invalid namespace-qualified metadata name");
        if (!initial(c) && !(c >= '0' && c <= '9') && c != ':' && c != '-' && c != '.')
          throw std::invalid_argument("Metadata authoring currently requires ASCII XML names");
        after_colon = c == ':';
      }
    }

    /** @brief Build private XML from ordered values, retaining extension text and namespace
     * attributes.
     */
    void document(tinyxml2::XMLDocument& output,
                  const curf_cphd_metadata_entry* entries,
                  std::uint64_t count) {
      if (!entries || !count || count > 1000000)
        throw std::invalid_argument("CPHD authoring requires one to one million metadata entries");
      std::vector<tinyxml2::XMLElement*> parents(count, nullptr);
      std::uint64_t bytes = 0;
      for (std::uint64_t i = 0; i < count; ++i) {
        const auto& entry = entries[i];
        bytes = sum(bytes, sum(entry.name.size, entry.value.size));
        if (bytes > (64ULL << 20)) throw std::invalid_argument("CPHD metadata exceeds 64 MiB");
        const auto key = value(entry.name), content = value(entry.value);
        const bool root = entry.parent == CURF_CPHD_METADATA_ROOT;
        if ((root && i != 0) || (!root && (entry.parent >= i || !parents[entry.parent])))
          throw std::invalid_argument("Metadata parents must precede children of exactly one root");
        auto* parent = root ? nullptr : parents[entry.parent];
        if (entry.kind == CURF_CPHD_METADATA_HEADER && entry.parent == 0) {
          // Additional ASCII header fields are serialized separately from the XML tree.
          continue;
        }
        if (entry.kind == CURF_CPHD_METADATA_ELEMENT) {
          name(key);
          if (!content.empty())
            throw std::invalid_argument("Element content must use explicit text entries");
          auto* node = output.NewElement(key.c_str());
          if (parent)
            parent->InsertEndChild(node);
          else
            output.InsertEndChild(node);
          parents[i] = node;
        } else if (parent && entry.kind == CURF_CPHD_METADATA_ATTRIBUTE) {
          name(key);
          if (parent->Attribute(key.c_str()))
            throw std::invalid_argument("Duplicate metadata attribute");
          parent->SetAttribute(key.c_str(), content.c_str());
        } else if (parent && entry.kind == CURF_CPHD_METADATA_TEXT && key.empty()) {
          parent->InsertEndChild(output.NewText(content.c_str()));
        } else if (parent && entry.kind == CURF_CPHD_METADATA_COMMENT && key.empty()) {
          if (content.find("--") != content.npos || (!content.empty() && content.back() == '-'))
            throw std::invalid_argument("Invalid XML comment");
          parent->InsertEndChild(output.NewComment(content.c_str()));
        } else {
          throw std::invalid_argument("Invalid metadata entry kind or parent");
        }
      }
      auto* root = output.RootElement();
      if (!root || qualified(root) != std::make_pair(std::string_view("CPHD"), schema_namespace))
        throw std::invalid_argument("Expected CPHD 1.1.0 metadata root and namespace");
      for (const char* section : {"CollectionID",
                                  "Global",
                                  "SceneCoordinates",
                                  "Data",
                                  "Channel",
                                  "PVP",
                                  "Dwell",
                                  "ReferenceGeometry"})
        required(root, section);
    }

    /** @brief Own a same-directory temporary even when writer construction throws. */
    struct Temporary {
      int fd = -1;
      std::string path;

      explicit Temporary(const std::string& destination) {
        const auto slash = destination.find_last_of('/');
        path = (slash == destination.npos ? std::string{} : destination.substr(0, slash + 1)) +
               ".curf-XXXXXX";
        fd = mkostemp(path.data(), O_CLOEXEC);
        if (fd < 0) io_failure("Creating CPHD temporary failed", errno);
      }

      ~Temporary() {
        if (fd >= 0) static_cast<void>(::close(fd));
        if (!path.empty()) static_cast<void>(unlink(path.c_str()));
      }
    };

    /** @brief Complete a positional write, retrying interruptions and never hiding short writes. */
    void write_at(int fd, std::uint64_t offset, const void* data, std::uint64_t bytes) {
      const auto* source = static_cast<const std::byte*>(data);
      while (bytes) {
        const auto amount = std::min<std::uint64_t>(bytes, 1U << 30);
        const auto written = pwrite(fd, source, amount, static_cast<off_t>(offset));
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) io_failure("Writing CPHD temporary failed", written < 0 ? errno : EIO);
        bytes -= static_cast<std::uint64_t>(written);
        offset += static_cast<std::uint64_t>(written);
        source += written;
      }
    }

    /** @brief Refuse overlapping regions without allocating or changing completed coverage. */
    void check_new_range(const Coverage& regions, std::uint64_t first, std::uint64_t count) {
      if (!count) return;
      const auto end = sum(first, count);
      for (const auto& region : regions)
        if (first < region.second && region.first < end)
          throw std::invalid_argument("Overlapping CPHD writes are prohibited");
    }

    /** @brief Precompute a merged ledger before I/O so allocation failure cannot follow a file
     * write.
     */
    Coverage inserted(const Coverage& old, std::uint64_t first, std::uint64_t count) {
      check_new_range(old, first, count);
      Coverage next = old;
      if (!count) return next;
      next.emplace_back(first, sum(first, count));
      std::sort(next.begin(), next.end());
      Coverage merged;
      merged.reserve(next.size());
      for (const auto& region : next) {
        if (!merged.empty() && merged.back().second == region.first)
          merged.back().second = region.second;
        else
          merged.push_back(region);
      }
      return merged;
    }

    /** @brief Require complete dependent PVP coverage, including previously merged adjacent writes.
     */
    bool covered(const Coverage& regions, std::uint64_t first, std::uint64_t count) {
      if (!count) return true;
      for (const auto& region : regions)
        if (region.first <= first && sum(first, count) <= region.second) return true;
      return false;
    }

    /** @brief Report remaining units rather than relying on preallocated/sparse file length. */
    std::uint64_t pending(const Coverage& regions, std::uint64_t total) {
      for (const auto& region : regions) total -= region.second - region.first;
      return total;
    }

    /** @brief Restore the caller's thread-local rounding mode on all exits. */
    struct Nearest {
      int previous = std::fegetround();

      Nearest() {
        if (previous < 0 || std::fesetround(FE_TONEAREST) != 0)
          throw std::runtime_error("Cannot establish numerical write rounding mode");
      }

      ~Nearest() { static_cast<void>(std::fesetround(previous)); }
    };

    /** @brief Store a component's big-endian bits without alignment assumptions. */
    void big_endian(std::byte* output, std::uint64_t bits, std::uint32_t bytes) {
      for (std::uint32_t i = 0; i < bytes; ++i)
        output[i] = static_cast<std::byte>(bits >> ((bytes - i - 1) * 8));
    }

    /** @brief Quantize only when requested; range checks occur after rounding, without clipping. */
    void component(std::byte* output,
                   double input,
                   curf_cphd_sample_format format,
                   curf_cphd_conversion conversion) {
      if (!std::isfinite(input))
        throw std::invalid_argument("Numerical CPHD writes require finite components");
      if (format == CURF_CPHD_CF8) {
        const auto narrowed = convert_control<float>(input, [](double) { return true; });
        if (!(conversion & CURF_CPHD_ALLOW_FLOAT_NARROWING) &&
            static_cast<double>(narrowed) != input)
          throw std::invalid_argument("CF8 conversion needs explicit narrowing permission");
        big_endian(output, std::bit_cast<std::uint32_t>(narrowed), 4);
        return;
      }
      double rounded = std::floor(input);
      const auto fraction = input - rounded;
      if (fraction > 0.5 || (fraction == 0.5 && std::fmod(rounded, 2) != 0)) rounded += 1;
      if (!(conversion & CURF_CPHD_ALLOW_INTEGER_ROUNDING) && rounded != input)
        throw std::invalid_argument("Integer CPHD conversion needs explicit rounding permission");
      const double maximum = format == CURF_CPHD_CI4 ? 32767 : 127;
      if (rounded < -maximum - 1 || rounded > maximum)
        throw std::invalid_argument("Integer CPHD conversion exceeds stored range");
      big_endian(output,
                 static_cast<std::uint64_t>(static_cast<std::int64_t>(rounded)),
                 format / 2);
    }
  }  // namespace

  /** @brief Retain metadata/layout and one interval per completed contiguous region, never samples.
   */
  struct Writer::State {
    std::string destination;
    curf_cphd_create_mode mode;
    std::unique_ptr<Temporary> temporary;
    std::unique_ptr<Reader> reader;
    std::uint64_t pvp_offset = 0, signal_offset = 0, support_offset = 0;
    std::vector<Coverage> signal, pvp, support;
    bool finalized = false, poisoned = false;

    /** @brief Admit only writable, unpublished, non-poisoned products. */
    void writable() const {
      if (finalized || poisoned || !temporary || temporary->fd < 0)
        throw std::invalid_argument("CPHD writer is finalized, closed or poisoned");
    }

    /** @brief Commit coverage only after the complete write; poison on any I/O failure. */
    void publish_write(Coverage& coverage,
                       Coverage next,
                       std::uint64_t offset,
                       const void* bytes,
                       std::uint64_t size) {
      try {
        write_at(temporary->fd, offset, bytes, size);
      } catch (...) {
        poisoned = true;
        throw;
      }
      coverage = std::move(next);
    }
  };

  Writer::Writer(std::string path,
                 const curf_cphd_metadata_entry* entries,
                 std::uint64_t count,
                 curf_cphd_create_mode mode)
      : state_(std::make_unique<State>()) {
    if (path.empty() || path.find('\0') != path.npos ||
        (mode != CURF_CPHD_CREATE_EXCLUSIVE && mode != CURF_CPHD_CREATE_REPLACE))
      throw std::invalid_argument("Invalid CPHD destination or creation mode");
    if (mode == CURF_CPHD_CREATE_EXCLUSIVE) {
      struct stat info {};

      if (lstat(path.c_str(), &info) == 0)
        io_failure("Exclusive CPHD destination already exists", EEXIST);
      if (errno != ENOENT) io_failure("Inspecting CPHD destination failed", errno);
    }
    tinyxml2::XMLDocument xml;
    document(xml, entries, count);
    auto* root = xml.RootElement();
    auto* data = required(root, "Data");
    auto* collection = required(root, "CollectionID");
    const auto header_text = [&](std::string_view key, bool allow_empty = false) {
      const std::string result = xml::required(collection, key, allow_empty);
      if (result.find_first_of("\r\n\f") != result.npos)
        throw std::invalid_argument("Invalid CPHD classification/release header text");
      return result;
    };
    // CPHD requires ReleaseInfo to be present, but its string value may legitimately be empty.
    const auto classification = header_text("Classification"),
               release = header_text("ReleaseInfo", true);
    const std::string format = xml::required(data, "SignalArrayFormat");
    const std::uint64_t width = format == "CF8" ? 8 : format == "CI4" ? 4 : format == "CI2" ? 2 : 0;
    if (!width || child(data, "SignalCompressionID"))
      throw std::invalid_argument("Writer supports uncompressed CF8, CI4 and CI2 only");
    const auto stride = integer(data, "NumBytesPVP");
    std::uint64_t signals = 0, pvps = 0, supports = 0, channels = 0, arrays = 0;
    for (auto* node = data->FirstChildElement(); node; node = node->NextSiblingElement()) {
      if (qualified(node) == std::make_pair(std::string_view("Channel"), schema_namespace)) {
        const auto vectors = integer(node, "NumVectors"), samples = integer(node, "NumSamples");
        number(node, "SignalArrayByteOffset", signals);
        number(node, "PVPArrayByteOffset", pvps);
        signals =
            sum(signals, checked_span_multiply(checked_span_multiply(vectors, samples), width));
        pvps = sum(pvps, checked_span_multiply(vectors, stride));
        ++channels;
      } else if (qualified(node) ==
                 std::make_pair(std::string_view("SupportArray"), schema_namespace)) {
        number(node, "ArrayByteOffset", supports);
        supports = sum(supports,
                       checked_span_multiply(checked_span_multiply(integer(node, "NumRows"),
                                                                   integer(node, "NumCols")),
                                             integer(node, "BytesPerElement")));
        ++arrays;
      }
    }
    number(data, "NumCPHDChannels", channels);
    number(data, "NumSupportArrays", arrays);
    if (!channels) throw std::invalid_argument("CPHD writer requires at least one channel");
    tinyxml2::XMLPrinter printer(nullptr, true);
    xml.Print(&printer);
    const std::string serialized(printer.CStr(), printer.CStrSize() - 1);
    if (serialized.size() > (64ULL << 20))
      throw std::invalid_argument("Serialized CPHD metadata exceeds 64 MiB");
    auto& state = *state_;
    state.destination = std::move(path);
    state.mode = mode;
    state.support_offset = aligned(sum(4096, sum(serialized.size(), 2)));
    state.pvp_offset = aligned(sum(state.support_offset, supports));
    state.signal_offset = aligned(sum(state.pvp_offset, pvps));
    std::string header = "CPHD/1.1.0\n";
    const auto field = [&](const char* key, std::uint64_t value) {
      header += std::string(key) + " := " + std::to_string(value) + "\n";
    };
    field("XML_BLOCK_SIZE", serialized.size());
    field("XML_BLOCK_BYTE_OFFSET", 4096);
    if (supports) {
      field("SUPPORT_BLOCK_SIZE", supports);
      field("SUPPORT_BLOCK_BYTE_OFFSET", state.support_offset);
    }
    field("PVP_BLOCK_SIZE", pvps);
    field("PVP_BLOCK_BYTE_OFFSET", state.pvp_offset);
    field("SIGNAL_BLOCK_SIZE", signals);
    field("SIGNAL_BLOCK_BYTE_OFFSET", state.signal_offset);
    header += "CLASSIFICATION := " + classification + "\nRELEASE_INFO := " + release + "\n";
    std::vector<std::string> header_keys;
    for (std::uint64_t i = 0; i < count; ++i) {
      if (entries[i].kind != CURF_CPHD_METADATA_HEADER) continue;
      const auto key = value(entries[i].name), content = value(entries[i].value);
      if (key.empty() || key.find_first_of(" :=\t\r\n\f") != key.npos ||
          content.find_first_of("\r\n\f") != content.npos || xml::reserved_header_key(key) ||
          std::find(header_keys.begin(), header_keys.end(), key) != header_keys.end())
        throw std::invalid_argument("Invalid, duplicate or reserved additional CPHD header key");
      header_keys.push_back(key);
      header += key + " := " + content + "\n";
    }
    header += "\f\n";
    if (header.size() > 4096)
      throw std::invalid_argument("CPHD ASCII header exceeds reserved layout");
    state.temporary = std::make_unique<Temporary>(state.destination);
    if (ftruncate(state.temporary->fd, static_cast<off_t>(sum(state.signal_offset, signals))) != 0)
      io_failure("Sizing CPHD temporary failed", errno);
    write_at(state.temporary->fd, 0, header.data(), header.size());
    write_at(state.temporary->fd, 4096, serialized.data(), serialized.size());
    write_at(state.temporary->fd, 4096 + serialized.size(), "\f\n", 2);
    state.reader = std::make_unique<Reader>(state.temporary->path);
    state.signal.resize(channels);
    state.pvp.resize(channels);
    state.support.resize(arrays);
  }

  Writer::~Writer() = default;

  void Writer::close() {
    if (!state_ || !state_->temporary) return;
    if (const auto code = state_->reader->close())
      io_failure("Closing CPHD validation reader failed", code);
    auto& temporary = *state_->temporary;
    const int descriptor = std::exchange(temporary.fd, -1);
    if (descriptor >= 0 && ::close(descriptor) != 0)
      io_failure("Closing CPHD temporary failed", errno);
    if (!temporary.path.empty()) {
      if (unlink(temporary.path.c_str()) != 0 && errno != ENOENT)
        io_failure("Removing unpublished CPHD temporary failed", errno);
      temporary.path.clear();
    }
  }

  curf_cphd_metadata Writer::metadata() const { return state_->reader->metadata(); }

  curf_cphd_writer_status Writer::status() const {
    curf_cphd_writer_status result{};
    const auto& state = *state_;
    result.coverage_capacity_bytes =
        (state.signal.capacity() + state.pvp.capacity() + state.support.capacity()) *
        sizeof(Coverage);
    const auto ledger = [&](const Coverage& regions) {
      result.coverage_intervals += regions.size();
      result.coverage_capacity_bytes += regions.capacity() * sizeof(Interval);
    };
    for (std::size_t i = 0; i < state.signal.size(); ++i) {
      const auto count = state.reader->channel(i).vectors;
      result.pending_signal_vectors += pending(state.signal[i], count);
      result.pending_pvp_vectors += pending(state.pvp[i], count);
      ledger(state.signal[i]);
      ledger(state.pvp[i]);
    }
    for (std::size_t i = 0; i < state.support.size(); ++i) {
      result.pending_support_rows += pending(state.support[i], state.reader->support(i).rows);
      ledger(state.support[i]);
    }
    result.finalized = state.finalized;
    result.poisoned = state.poisoned;
    return result;
  }

  void Writer::write(const void* bytes,
                     std::uint64_t size,
                     std::int64_t channel,
                     std::int64_t first,
                     std::int64_t count,
                     bool pvp) {
    auto& state = *state_;
    state.writable();
    const auto info = state.reader->channel(channel);
    if (first < 0 || count < 0 || first > info.vectors || count > info.vectors - first)
      throw std::invalid_argument("CPHD write vector range is invalid");
    const auto expected = state.reader->size(channel, count, pvp);
    if (size != expected || (size && !bytes))
      throw std::invalid_argument("CPHD write requires the exact selected byte span");
    auto& coverage = pvp ? state.pvp[channel] : state.signal[channel];
    if (!count) return;
    auto next = inserted(coverage, first, count);
    const auto stride =
        pvp ? state.reader->schema().record_bytes
            : checked_span_multiply(info.samples, state.reader->metadata().sample_format);
    const auto offset = pvp ? sum(state.pvp_offset, info.pvp_byte_offset)
                            : sum(state.signal_offset, info.signal_byte_offset);
    state.publish_write(coverage,
                        std::move(next),
                        sum(offset, checked_span_multiply(first, stride)),
                        bytes,
                        size);
  }

  void Writer::write_support(const void* bytes,
                             std::uint64_t size,
                             std::uint64_t index,
                             std::uint64_t first,
                             std::uint64_t count) {
    auto& state = *state_;
    state.writable();
    const auto info = state.reader->support(index);
    if (first > info.rows || count > info.rows - first)
      throw std::invalid_argument("CPHD support write range is invalid");
    const auto stride = checked_span_multiply(info.columns, info.bytes_per_element);
    if (size != checked_span_multiply(count, stride) || (size && !bytes))
      throw std::invalid_argument("CPHD support write requires the exact selected byte span");
    auto& coverage = state.support[index];
    if (!count) return;
    auto next = inserted(coverage, first, count);
    const auto offset =
        sum(sum(state.support_offset, info.byte_offset), checked_span_multiply(first, stride));
    state.publish_write(coverage, std::move(next), offset, bytes, size);
  }

  void Writer::validate_signal(std::int64_t channel,
                               std::int64_t first,
                               std::int64_t count,
                               std::int64_t samples,
                               int bits,
                               bool supplied_scales,
                               curf_cphd_conversion conversion) const {
    const auto& state = *state_;
    state.writable();
    if (conversion & ~(CURF_CPHD_ALLOW_FLOAT_NARROWING | CURF_CPHD_ALLOW_INTEGER_ROUNDING))
      throw std::invalid_argument("Unknown CPHD conversion permission");
    const auto info = state.reader->channel(channel);
    if (first < 0 || count < 0 || first > info.vectors || count > info.vectors - first ||
        samples != info.samples)
      throw std::invalid_argument("Numerical CPHD write shape/range is invalid");
    check_new_range(state.signal[channel], first, count);
    const auto meta = state.reader->metadata();
    if (meta.sample_format == CURF_CPHD_CF8 && bits == 128 &&
        !(conversion & CURF_CPHD_ALLOW_FLOAT_NARROWING))
      throw std::invalid_argument("Double samples require explicit CF8 narrowing permission");
    if (!meta.has_amp_sf && supplied_scales)
      throw std::invalid_argument("Scale tensor supplied without declared AmpSF");
    if (meta.has_amp_sf && !covered(state.pvp[channel], first, count))
      throw std::invalid_argument("Scaled numerical writes require PVP-first ordering");
  }

  void Writer::write_host(const DLTensor* samples,
                          const DLTensor* supplied_scales,
                          std::int64_t channel,
                          std::int64_t first,
                          std::int64_t count,
                          curf_cphd_conversion conversion) {
    auto& state = *state_;
    state.writable();
    if (!samples || samples->dtype.code != kDLComplex ||
        (samples->dtype.bits != 64 && samples->dtype.bits != 128))
      throw std::invalid_argument("Numerical writes require complex64 or complex128");
    const auto input = tensor_view(samples, 2, kDLComplex, samples->dtype.bits, true);
    if (input.n0 != count)
      throw std::invalid_argument("Numerical CPHD vector count differs from the tensor");
    validate_signal(channel,
                    first,
                    count,
                    input.n1,
                    samples->dtype.bits,
                    supplied_scales != nullptr,
                    conversion);
    const auto meta = state.reader->metadata();
    const auto info = state.reader->channel(channel);
    TensorView scale_input;
    if (supplied_scales) {
      scale_input = tensor_view(supplied_scales, 1, kDLFloat, 64, true);
      if (scale_input.n0 != count)
        throw std::invalid_argument("Supplied AmpSF count differs from the selection");
    }
    std::vector<double> scales;
    if (meta.has_amp_sf) {
      const auto& field = state.reader->field("AmpSF");
      if (field.size_bytes != 8 || text(field.format.data, field.format.size) != "F8")
        throw std::invalid_argument("AmpSF requires native F8");
      scales.resize(count);
      std::int64_t extent = count;
      DLTensor output{};
      output.data = scales.data();
      output.device = {kDLCPU, 0};
      output.ndim = 1;
      output.dtype = {kDLFloat, 64, 1};
      output.shape = &extent;
      read_field(*state.reader, &output, channel, first, count, "AmpSF");
      for (std::int64_t row = 0; row < count; ++row) {
        if (!std::isfinite(scales[row]) || scales[row] == 0)
          throw std::invalid_argument("Numerical writes require finite nonzero native AmpSF");
        if (supplied_scales &&
            scales[row] != static_cast<const double*>(scale_input.data)[row * scale_input.s0])
          throw std::invalid_argument("Supplied AmpSF differs from authoritative native PVP");
      }
    }
    std::vector<std::byte> encoded(state.reader->size(channel, count, false));
    const Nearest nearest;
    for (std::int64_t row = 0; row < count; ++row)
      for (std::int64_t column = 0; column < info.samples; ++column) {
        const auto index = row * input.s0 + column * input.s1;
        const auto sample = samples->dtype.bits == 64
                                ? static_cast<std::complex<double>>(
                                      static_cast<const std::complex<float>*>(input.data)[index])
                                : static_cast<const std::complex<double>*>(input.data)[index];
        const auto factor = meta.has_amp_sf ? scales[row] : 1.0;
        auto* destination = encoded.data() + (row * info.samples + column) * meta.sample_format;
        const double real = sample.real() / factor, imag = sample.imag() / factor;
        const auto loss_permission = meta.sample_format == CURF_CPHD_CF8
                                         ? CURF_CPHD_ALLOW_FLOAT_NARROWING
                                         : CURF_CPHD_ALLOW_INTEGER_ROUNDING;
        if (!(conversion & loss_permission) &&
            ((sample.real() != 0 && real == 0) || (sample.imag() != 0 && imag == 0)))
          throw std::invalid_argument(
              "Scale inversion underflow needs explicit conversion permission");
        component(destination, real, meta.sample_format, conversion);
        component(destination + meta.sample_format / 2, imag, meta.sample_format, conversion);
      }
    write(encoded.data(), encoded.size(), channel, first, count, false);
  }

  void Writer::finalize() {
    auto& state = *state_;
    if (state.finalized) return;
    state.writable();
    const auto missing = status();
    if (missing.pending_signal_vectors || missing.pending_pvp_vectors ||
        missing.pending_support_rows)
      throw std::invalid_argument("Cannot finalize an incomplete CPHD product");
    try {
      // Closing is a reportable boundary. The completed file is published only after close
      // succeeds.
      if (const auto code = state.reader->close())
        io_failure("Closing CPHD validation reader failed", code);
      const auto descriptor = std::exchange(state.temporary->fd, -1);
      if (::close(descriptor) != 0) io_failure("Closing completed CPHD temporary failed", errno);
      const auto flags = state.mode == CURF_CPHD_CREATE_EXCLUSIVE ? RENAME_NOREPLACE : 0;
      if (syscall(SYS_renameat2,
                  AT_FDCWD,
                  state.temporary->path.c_str(),
                  AT_FDCWD,
                  state.destination.c_str(),
                  flags) != 0)
        io_failure("Publishing completed CPHD product failed", errno);
      state.temporary->path.clear();
      state.finalized = true;
    } catch (...) {
      state.poisoned = true;
      throw;
    }
  }
}  // namespace curf::detail::cphd
