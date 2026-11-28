// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "common/processing/cuda_tensor.hpp"
#include "io/cphd/reader.hpp"

namespace curf::detail::cphd {
  namespace {

    /// @brief Resolve standard schema identity and exact component order before reading any
    /// payload.
    const curf_cphd_pvp_field& standard_field(const Reader& file,
                                              std::string_view name,
                                              std::string_view format,
                                              std::uint64_t bytes) {
      const auto schema = file.schema();
      for (std::uint64_t i = 0; i < schema.field_count; ++i) {
        const auto& field = schema.fields[i];
        if (text(field.name.data, field.name.size) != name) continue;
        if (field.size_bytes != bytes || text(field.format.data, field.format.size) != format)
          io_failure("Standard SAR PVP field " + std::string(name) +
                     " has an invalid native format or component order");
        return field;
      }
      const auto message = "Requested standard SAR PVP field " + std::string(name) + " is absent";
      unsupported(message.c_str());
    }

    void read_fields(const Reader& file,
                     const curf_cphd_spotlight_outputs& outputs,
                     bool spotlight,
                     std::int64_t channel,
                     std::int64_t first,
                     std::int64_t count) {
      const auto info = file.channel(channel);
      if (first < 0 || count < 0 || first > info.vectors || count > info.vectors - first)
        throw std::invalid_argument("SAR metadata vector selection is outside the CPHD channel");
      if (file.metadata().sample_domain != CURF_CPHD_FX)
        unsupported("SAR frequency metadata requires an FX-domain CPHD file");
      struct OutputField {
        const DLTensor* tensor;
        const char* name;
        int rank = 1;
        std::uint8_t dtype = kDLFloat;

        const char* format() const {
          return rank == 2 ? "X=F8;Y=F8;Z=F8;" : dtype == kDLInt ? "I8" : "F8";
        }
      };
      const auto& sar = outputs.sar;
      const std::array fields{
          OutputField{sar.transmit_position_m, "TxPos", 2},
          OutputField{sar.receive_position_m, "RcvPos", 2},
          OutputField{sar.reference_position_m, "SRPPos", 2},
          OutputField{sar.frequency_origin_hz, "SC0"},
          OutputField{sar.frequency_step_hz, "SCSS"},
          OutputField{sar.signal, "SIGNAL", 1, kDLInt},
          OutputField{spotlight ? outputs.tx_time_s : nullptr, "TxTime"},
          OutputField{spotlight ? outputs.rx_time_s : nullptr, "RcvTime"},
          OutputField{spotlight ? outputs.fx_min_hz : nullptr, "FX1"},
          OutputField{spotlight ? outputs.fx_max_hz : nullptr, "FX2"},
          OutputField{spotlight ? outputs.tx_velocity_mps : nullptr, "TxVel", 2},
          OutputField{spotlight ? outputs.rx_velocity_mps : nullptr, "RcvVel", 2}};
      std::array<const curf_cphd_pvp_field*, fields.size()> schema{};
      std::array<TensorView, fields.size()> views{};
      bool requested = false;
      // Validate the entire request before modifying any caller payload, including cross-output
      // aliasing.
      for (std::size_t i = 0; i < fields.size(); ++i) {
        const OutputField& field = fields[i];
        if (!field.tensor) continue;
        requested = true;
        const bool vector = field.rank == 2;
        schema[i] = &standard_field(file, field.name, field.format(), vector ? 24 : 8);
        views[i] = tensor_view(field.tensor, field.rank, field.dtype, 64, true);
        if (views[i].n0 != count || (vector && views[i].n1 != 3))
          throw std::invalid_argument("SAR metadata output shape differs from its standard field");
        for (std::size_t j = 0; j < i; ++j)
          if (fields[j].tensor) require_disjoint_metadata(views[i].region, views[j].region);
      }
      if (!requested)
        throw std::invalid_argument("At least one SAR metadata output must be requested");
      if (!count) return;

      const auto record_bytes = file.schema().record_bytes;
      if (record_bytes > (64ULL << 20))
        unsupported("SAR metadata record exceeds the bounded 64 MiB staging profile");
      const auto batch =
          std::min<std::uint64_t>(count, std::max<std::uint64_t>(1, (1ULL << 20) / record_bytes));
      const auto capacity = checked_span_multiply(batch, record_bytes);
      auto records = std::make_unique_for_overwrite<std::byte[]>(capacity);
      for (std::int64_t offset = 0; offset < count;) {
        const auto rows = std::min<std::int64_t>(batch, count - offset);
        const auto bytes = checked_span_multiply(rows, record_bytes);
        file.read(records.get(), bytes, channel, first + offset, rows, true);
        for (std::size_t i = 0; i < fields.size(); ++i) {
          if (!fields[i].tensor) continue;
          // Reuse the generic endian/native decoder over a slice of the prevalidated caller view.
          const auto& view = views[i];
          std::int64_t shape[]{rows, view.n1}, strides[]{view.s0, view.s1};
          DLTensor slice{};
          slice.data = static_cast<std::byte*>(view.data) + offset * view.s0 * 8;
          slice.device = {kDLCPU, 0};
          slice.ndim = fields[i].rank;
          slice.dtype = {fields[i].dtype, 64, 1};
          slice.shape = shape;
          slice.strides = strides;
          decode_field(records.get(), bytes, *schema[i], record_bytes, &slice, rows);
        }
        offset += rows;
      }
    }
    class XmlEntries {
     public:
      explicit XmlEntries(const Reader& file) : file_(file), entries_(file.product_metadata()) {}

      std::uint64_t child(std::uint64_t index, std::string_view key) const {
        for (std::size_t i = 0; i < entries_.size(); ++i) {
          const auto& entry = entries_[i];
          if (entry.parent == index && entry.kind == CURF_CPHD_METADATA_ELEMENT &&
              local_name(view(entry.name)) == key)
            return i;
        }
        throw std::invalid_argument("Missing CPHD spotlight metadata " + std::string(key));
      }

      std::string_view text(std::uint64_t index) const {
        if (const auto* joined = file_.joined_xml_text(index)) return trim(*joined);
        for (const auto& entry : entries_)
          if (entry.parent == index && entry.kind == CURF_CPHD_METADATA_TEXT)
            return trim(view(entry.value));
        return {};
      }

      std::string_view text(std::uint64_t index,
                            std::initializer_list<std::string_view> path) const {
        for (const std::string_view name : path) index = child(index, name);
        return text(index);
      }

      double number(std::uint64_t index, std::initializer_list<std::string_view> path) const {
        std::string_view value = text(index, path);
        if (value.starts_with('+')) value.remove_prefix(1);
        if (value.empty()) throw std::invalid_argument("Missing CPHD spotlight number");
        double result{};
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
            !std::isfinite(result))
          throw std::invalid_argument("Invalid CPHD spotlight numeric metadata");
        return result;
      }

      std::uint64_t channel(std::uint64_t root, std::string_view identifier) const {
        const std::uint64_t section = child(root, "Channel");
        for (std::size_t i = section + 1; i < entries_.size(); ++i) {
          const auto& entry = entries_[i];
          if (entry.parent == section && entry.kind == CURF_CPHD_METADATA_ELEMENT &&
              local_name(view(entry.name)) == "Parameters" && text(i, {"Identifier"}) == identifier)
            return i;
        }
        throw std::invalid_argument("Selected CPHD channel has no scientific metadata");
      }

     private:
      static std::string_view view(curf_cphd_string value) {
        return cphd::text(value.data, value.size);
      }
      static std::string_view trim(std::string_view value) {
        const std::size_t first = value.find_first_not_of(" \t\r\n");
        if (first == value.npos) return {};
        return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
      }
      static std::string_view local_name(std::string_view name) {
        const std::size_t colon = name.find(':');
        return colon == name.npos ? name : name.substr(colon + 1);
      }

      const Reader& file_;
      const std::vector<curf_cphd_metadata_entry>& entries_;
    };

  }  // namespace

  void read_sar_metadata(const Reader& file,
                         const curf_cphd_sar_metadata_outputs& outputs,
                         std::int64_t channel,
                         std::int64_t first,
                         std::int64_t count) {
    curf_cphd_spotlight_outputs fields{};
    fields.sar = outputs;
    read_fields(file, fields, false, channel, first, count);
  }

  curf_cphd_spotlight_metadata read_spotlight(const Reader& file,
                                              const curf_cphd_spotlight_outputs& outputs,
                                              std::int64_t channel,
                                              std::int64_t first,
                                              std::int64_t count) {
    const auto selected = file.channel(channel);
    const auto metadata = file.metadata();
    if (count <= 0 || first < 0 || first > selected.vectors || count > selected.vectors - first)
      throw std::invalid_argument("Invalid CPHD spotlight pulse window");
    if (metadata.sample_domain != CURF_CPHD_FX || metadata.fourier_sign != -1)
      unsupported("SICD authoring requires CPHD 1.1.0 FX with SGN=-1");
    const XmlEntries xml(file);
    const std::uint64_t root = xml.child(CURF_CPHD_METADATA_ROOT, "CPHD");
    const std::uint64_t collection = xml.child(root, "CollectionID");
    if (xml.text(collection, {"CollectType"}) != "MONOSTATIC" ||
        xml.text(collection, {"RadarMode", "ModeType"}) != "SPOTLIGHT")
      unsupported("SICD authoring requires a monostatic spotlight collection");
    const std::uint64_t parameters =
        xml.channel(root, text(selected.identifier.data, selected.identifier.size));
    const std::string_view fixed = xml.text(parameters, {"SRPFixed"});
    if (fixed != "true" && fixed != "1") unsupported("SICD authoring requires a fixed SRP");
    const std::uint64_t srp =
        xml.child(xml.child(xml.child(root, "ReferenceGeometry"), "SRP"), "ECF");
    const std::uint64_t global = xml.child(root, "Global");
    const auto borrow = [](std::string_view value) -> curf_cphd_string {
      return {value.data(), value.size()};
    };
    curf_cphd_spotlight_metadata result{};
    result.collector = borrow(xml.text(collection, {"CollectorName"}));
    result.core_name = borrow(xml.text(collection, {"CoreName"}));
    result.classification = borrow(xml.text(collection, {"Classification"}));
    result.collect_start = borrow(xml.text(global, {"Timeline", "CollectionStart"}));
    result.tx_polarization = borrow(xml.text(parameters, {"Polarization", "TxPol"}));
    result.rx_polarization = borrow(xml.text(parameters, {"Polarization", "RcvPol"}));
    result.srp_m[0] = xml.number(srp, {"X"});
    result.srp_m[1] = xml.number(srp, {"Y"});
    result.srp_m[2] = xml.number(srp, {"Z"});
    result.collected_min_hz = xml.number(global, {"FxBand", "FxMin"});
    result.collected_max_hz = xml.number(global, {"FxBand", "FxMax"});
    result.collect_duration_s = xml.number(global, {"Timeline", "TxTime2"});
    const auto rx_field = standard_field(file, "RcvTime", "F8", 8);
    const std::uint64_t record_bytes = file.schema().record_bytes;
    if (record_bytes > (64ULL << 20))
      unsupported("Spotlight endpoint record exceeds the bounded staging profile");
    auto record = std::make_unique_for_overwrite<std::byte[]>(record_bytes);
    std::int64_t one = 1;
    double end_time{};
    const DLTensor end{&end_time, {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, &one, nullptr, 0};
    for (std::uint64_t index = 0; index < metadata.channel_count; ++index) {
      const auto info = file.channel(index);
      file.read(record.get(), record_bytes, index, info.vectors - 1, 1, true);
      decode_field(record.get(), record_bytes, rx_field, record_bytes, &end, 1);
      if (!std::isfinite(end_time) || end_time < 0)
        throw std::invalid_argument("Invalid collection receive extent");
      result.collect_duration_s = std::max(result.collect_duration_s, end_time);
    }
    read_fields(file, outputs, true, channel, first, count);
    return result;
  }
}  // namespace curf::detail::cphd
