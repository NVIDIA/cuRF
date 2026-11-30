// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The terrain layer format on the host (docs/explanation/simulation/physics/terrain.md): an
// independent JSON reader and writer, the manifest, the raw little-endian layer files and the
// instance table. The tests read what the model exports and write the crafted directories they
// import; nothing here calls the plug-in.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "check_log.hpp"
#include "host_numerics.hpp"

namespace terrain_test {

  // ---- A minimal JSON value, reader and writer ----

  struct Json {
    enum class Kind { null, boolean, number, string, array, object };
    Kind kind = Kind::null;
    bool boolean = false;
    double number = 0.0;
    std::string text;  // string value, or the number's literal text
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> members;  // in document order

    bool is(Kind other) const { return kind == other; }

    const Json* find(const std::string& key) const {
      if (kind != Kind::object) {
        return nullptr;
      }
      for (const auto& member : members) {
        if (member.first == key) {
          return &member.second;
        }
      }
      return nullptr;
    }

    // An unsigned integer literal read exactly (seeds are 64-bit).
    bool as_u64(std::uint64_t& value) const {
      if (kind != Kind::number || text.empty() ||
          text.find_first_not_of("0123456789") != std::string::npos) {
        return false;
      }
      value = std::stoull(text);
      return true;
    }
  };

  class JsonReader {
   public:
    explicit JsonReader(std::string source) : source_(std::move(source)) {}

    bool parse(Json& value, std::string& error) {
      position_ = 0;
      if (!parse_value(value, error)) {
        return false;
      }
      skip_space();
      if (position_ != source_.size()) {
        error = "trailing text at " + std::to_string(position_);
        return false;
      }
      return true;
    }

   private:
    void skip_space() {
      while (position_ < source_.size() &&
             (source_[position_] == ' ' || source_[position_] == '\n' ||
              source_[position_] == '\r' || source_[position_] == '\t')) {
        ++position_;
      }
    }

    bool literal(const char* word) {
      const std::size_t length = std::strlen(word);
      if (source_.compare(position_, length, word) == 0) {
        position_ += length;
        return true;
      }
      return false;
    }

    bool parse_string(std::string& out, std::string& error) {
      if (position_ >= source_.size() || source_[position_] != '"') {
        error = "expected a string at " + std::to_string(position_);
        return false;
      }
      ++position_;
      out.clear();
      while (position_ < source_.size() && source_[position_] != '"') {
        char character = source_[position_++];
        if (character == '\\') {
          if (position_ >= source_.size()) {
            break;
          }
          const char escaped = source_[position_++];
          switch (escaped) {
            case 'n':
              character = '\n';
              break;
            case 't':
              character = '\t';
              break;
            case 'r':
              character = '\r';
              break;
            case 'b':
              character = '\b';
              break;
            case 'f':
              character = '\f';
              break;
            case 'u': {
              if (position_ + 4 > source_.size()) {
                error = "short \\u escape";
                return false;
              }
              const unsigned code =
                  static_cast<unsigned>(std::stoul(source_.substr(position_, 4), nullptr, 16));
              position_ += 4;
              if (code >= 0x80) {
                error = "non-ASCII \\u escape (not used by the format)";
                return false;
              }
              character = static_cast<char>(code);
              break;
            }
            default:
              character = escaped;  // '"', '\\', '/'
          }
        }
        out.push_back(character);
      }
      if (position_ >= source_.size()) {
        error = "unterminated string";
        return false;
      }
      ++position_;
      return true;
    }

    bool parse_value(Json& value, std::string& error) {
      skip_space();
      if (position_ >= source_.size()) {
        error = "unexpected end";
        return false;
      }
      const char first = source_[position_];
      if (first == '{') {
        ++position_;
        value.kind = Json::Kind::object;
        skip_space();
        if (position_ < source_.size() && source_[position_] == '}') {
          ++position_;
          return true;
        }
        while (true) {
          skip_space();
          std::string key;
          if (!parse_string(key, error)) {
            return false;
          }
          skip_space();
          if (position_ >= source_.size() || source_[position_] != ':') {
            error = "expected ':' at " + std::to_string(position_);
            return false;
          }
          ++position_;
          Json member;
          if (!parse_value(member, error)) {
            return false;
          }
          value.members.emplace_back(std::move(key), std::move(member));
          skip_space();
          if (position_ < source_.size() && source_[position_] == ',') {
            ++position_;
            continue;
          }
          if (position_ < source_.size() && source_[position_] == '}') {
            ++position_;
            return true;
          }
          error = "expected ',' or '}' at " + std::to_string(position_);
          return false;
        }
      }
      if (first == '[') {
        ++position_;
        value.kind = Json::Kind::array;
        skip_space();
        if (position_ < source_.size() && source_[position_] == ']') {
          ++position_;
          return true;
        }
        while (true) {
          Json item;
          if (!parse_value(item, error)) {
            return false;
          }
          value.items.push_back(std::move(item));
          skip_space();
          if (position_ < source_.size() && source_[position_] == ',') {
            ++position_;
            continue;
          }
          if (position_ < source_.size() && source_[position_] == ']') {
            ++position_;
            return true;
          }
          error = "expected ',' or ']' at " + std::to_string(position_);
          return false;
        }
      }
      if (first == '"') {
        value.kind = Json::Kind::string;
        return parse_string(value.text, error);
      }
      if (literal("true")) {
        value.kind = Json::Kind::boolean;
        value.boolean = true;
        return true;
      }
      if (literal("false")) {
        value.kind = Json::Kind::boolean;
        value.boolean = false;
        return true;
      }
      if (literal("null")) {
        value.kind = Json::Kind::null;
        return true;
      }
      const std::size_t start = position_;
      while (position_ < source_.size() &&
             std::strchr("+-0123456789.eE", source_[position_]) != nullptr) {
        ++position_;
      }
      if (position_ == start) {
        error = "unexpected character at " + std::to_string(position_);
        return false;
      }
      value.kind = Json::Kind::number;
      value.text = source_.substr(start, position_ - start);
      // strtod is correctly rounded, so decimal literals round-trip to the same double.
      char* end = nullptr;
      value.number = std::strtod(value.text.c_str(), &end);
      if (end != value.text.c_str() + value.text.size()) {
        error = "bad number '" + value.text + "'";
        return false;
      }
      return true;
    }

    std::string source_;
    std::size_t position_ = 0;
  };

  // Shortest round-trip decimal text of a double.
  inline std::string json_number(double value) {
    std::ostringstream text;
    text << std::setprecision(17) << value;
    return text.str();
  }

  inline std::string json_string(const std::string& value) {
    std::string out = "\"";
    for (const char character : value) {
      if (character == '"' || character == '\\') {
        out.push_back('\\');
      }
      out.push_back(character);
    }
    return out + "\"";
  }

  inline std::string json_text(const Json& value) {
    switch (value.kind) {
      case Json::Kind::null:
        return "null";
      case Json::Kind::boolean:
        return value.boolean ? "true" : "false";
      case Json::Kind::number:
        return value.text.empty() ? json_number(value.number) : value.text;
      case Json::Kind::string:
        return json_string(value.text);
      case Json::Kind::array: {
        std::string out = "[";
        for (std::size_t index = 0; index < value.items.size(); ++index) {
          out += (index == 0 ? "" : ", ") + json_text(value.items[index]);
        }
        return out + "]";
      }
      case Json::Kind::object: {
        std::string out = "{";
        for (std::size_t index = 0; index < value.members.size(); ++index) {
          out += (index == 0 ? "" : ", ") + json_string(value.members[index].first) + ": " +
                 json_text(value.members[index].second);
        }
        return out + "}";
      }
    }
    return "null";
  }

  // Structural equality (numbers by value, objects by member set).
  inline bool json_equal(const Json& a, const Json& b) {
    if (a.kind != b.kind) {
      return false;
    }
    switch (a.kind) {
      case Json::Kind::null:
        return true;
      case Json::Kind::boolean:
        return a.boolean == b.boolean;
      case Json::Kind::number:
        // Integer literals by text (64-bit seeds exceed a double's 53 bits), others by value.
        if (a.text.find_first_not_of("0123456789-") == std::string::npos &&
            b.text.find_first_not_of("0123456789-") == std::string::npos) {
          return a.text == b.text;
        }
        return a.number == b.number;
      case Json::Kind::string:
        return a.text == b.text;
      case Json::Kind::array:
        if (a.items.size() != b.items.size()) {
          return false;
        }
        for (std::size_t index = 0; index < a.items.size(); ++index) {
          if (!json_equal(a.items[index], b.items[index])) {
            return false;
          }
        }
        return true;
      case Json::Kind::object:
        if (a.members.size() != b.members.size()) {
          return false;
        }
        for (const auto& member : a.members) {
          const Json* other = b.find(member.first);
          if (other == nullptr || !json_equal(member.second, *other)) {
            return false;
          }
        }
        return true;
    }
    return false;
  }

  inline Json json_of_number(double value) {
    Json out;
    out.kind = Json::Kind::number;
    out.number = value;
    out.text = json_number(value);
    return out;
  }

  inline Json json_of_string(const std::string& value) {
    Json out;
    out.kind = Json::Kind::string;
    out.text = value;
    return out;
  }

  // ---- Files ----

  inline bool read_file(const std::filesystem::path& path, std::vector<std::uint8_t>& bytes) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
      return false;
    }
    stream.seekg(0, std::ios::end);
    const std::streamoff size = stream.tellg();
    stream.seekg(0, std::ios::beg);
    bytes.resize(static_cast<std::size_t>(size));
    if (size > 0) {
      stream.read(reinterpret_cast<char*>(bytes.data()), size);
    }
    return static_cast<bool>(stream);
  }

  inline bool write_file(const std::filesystem::path& path, const void* data, std::size_t size) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    return static_cast<bool>(stream);
  }

  inline bool write_text(const std::filesystem::path& path, const std::string& text) {
    return write_file(path, text.data(), text.size());
  }

  // ---- The layer set ----

  struct LayerSpec {
    const char* name;
    const char* dtype;
    const char* units;  // the manifest's unit text, frozen by the tests
  };

  inline constexpr std::array<LayerSpec, 11> kLayerSpecs{{
      {"elevation", "f32", "m"},
      {"land_cover", "u8", "class"},
      {"canopy_top", "f32", "m"},
      {"canopy_base", "f32", "m"},
      {"canopy_density", "f32", "1"},
      {"canopy_template", "u8", "template"},
      {"soil_moisture", "f32", "m3/m3"},
      {"soil_rms_height", "f32", "m"},
      {"soil_correlation_length", "f32", "m"},
      {"row_direction", "f32", "rad"},
      {"canopy_gain", "f32", "1"},  // unit-mean canopy brightness factor, nearest cell
  }};

  inline const LayerSpec* layer_spec(const std::string& name) {
    for (const LayerSpec& spec : kLayerSpecs) {
      if (name == spec.name) {
        return &spec;
      }
    }
    return nullptr;
  }

  // Land-cover classes.
  enum LandClass : std::uint8_t {
    kBareSoil = 0,
    kGrass = 1,
    kCrop = 2,
    kShrub = 3,
    kForestBroadleaf = 4,
    kForestConifer = 5,
    kWater = 6,
    kRoad = 7,
  };
  inline constexpr int kClassCount = 8;
  inline constexpr std::array<const char*, kClassCount> kClassKeys{"bare_soil",
                                                                   "grass",
                                                                   "crop",
                                                                   "shrub",
                                                                   "forest_broadleaf",
                                                                   "forest_conifer",
                                                                   "water",
                                                                   "road"};

  inline bool is_forest(std::uint8_t land_class) {
    return land_class == kForestBroadleaf || land_class == kForestConifer;
  }

  // Template ids; 255 = none in the canopy_template layer.
  enum TemplateId : std::uint8_t {
    kBroadleaf = 0,
    kConifer = 1,
    kShrubTemplate = 2,
    kHedgerow = 3
  };
  inline constexpr std::uint8_t kNoTemplate = 255;

  // Instance placement processes (process_id column).
  enum ProcessId : std::uint8_t {
    kStand = 0,
    kStandEdge = 1,
    kHedgerowProcess = 2,
    kIsolated = 3,
    kRiparian = 4,
  };

  // The instance columns the tests read.
  inline constexpr std::array<const char*, 14> kInstanceColumns{
      "x_m",
      "y_m",
      "ground_elevation_m",
      "height_m",
      "crown_semi_major_m",
      "crown_semi_minor_m",
      "crown_rotation_rad",
      "crown_base_m",
      "lean_azimuth_rad",
      "lean_angle_rad",
      "trunk_diameter_m",
      "template_id",
      "process_id",
      "instance_id",
  };

  inline std::size_t dtype_bytes(const std::string& dtype) {
    if (dtype == "f32" || dtype == "u32" || dtype == "i32") {
      return 4;
    }
    if (dtype == "f64" || dtype == "u64" || dtype == "i64") {
      return 8;
    }
    if (dtype == "u8" || dtype == "i8") {
      return 1;
    }
    if (dtype == "u16" || dtype == "i16") {
      return 2;
    }
    return 0;
  }

  // ---- Manifest ----

  struct LayerEntry {
    std::string name;
    std::string dtype;
    std::string units;
    std::string file;
  };

  struct InstanceColumn {
    std::string name;
    std::string dtype;
  };

  struct LayerGrid {
    double x0 = 0.0;  // lower-left corner, m
    double y0 = 0.0;
    double spacing = 1.0;
    int nx = 0;
    int ny = 0;

    std::size_t cells() const {
      return static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
    }
    double area_m2() const { return static_cast<double>(cells()) * spacing * spacing; }
  };

  struct Manifest {
    std::string format;
    std::int64_t version = 0;
    double latitude_deg = kNaN;
    double longitude_deg = kNaN;
    double height_m = kNaN;
    std::string crs;
    LayerGrid grid;
    std::vector<LayerEntry> layers;
    bool has_instances = false;
    std::string instances_file;
    std::int64_t instances_count = 0;
    std::vector<InstanceColumn> columns;
    Json generator;
    Json document;
  };

  inline bool number_at(const Json* value, double& out) {
    if (value == nullptr || !value->is(Json::Kind::number)) {
      return false;
    }
    out = value->number;
    return true;
  }

  inline bool string_at(const Json* value, std::string& out) {
    if (value == nullptr || !value->is(Json::Kind::string)) {
      return false;
    }
    out = value->text;
    return true;
  }

  // Reads layers.json; returns false with `error` on a missing or malformed key.
  inline bool read_manifest(const std::filesystem::path& directory,
                            Manifest& manifest,
                            std::string& error) {
    std::vector<std::uint8_t> bytes;
    if (!read_file(directory / "layers.json", bytes)) {
      error = "cannot read " + (directory / "layers.json").string();
      return false;
    }
    JsonReader reader(std::string(bytes.begin(), bytes.end()));
    if (!reader.parse(manifest.document, error)) {
      return false;
    }
    const Json& root = manifest.document;
    double number = 0.0;
    if (!string_at(root.find("format"), manifest.format) ||
        !number_at(root.find("version"), number)) {
      error = "format or version missing";
      return false;
    }
    manifest.version = static_cast<std::int64_t>(number);
    const Json* georeference = root.find("georeference");
    if (georeference == nullptr ||
        !number_at(georeference->find("latitude_deg"), manifest.latitude_deg) ||
        !number_at(georeference->find("longitude_deg"), manifest.longitude_deg) ||
        !number_at(georeference->find("height_m"), manifest.height_m) ||
        !string_at(georeference->find("crs"), manifest.crs)) {
      error = "georeference missing or incomplete";
      return false;
    }
    const Json* origin = root.find("origin_m");
    double nx = 0.0;
    double ny = 0.0;
    if (origin == nullptr || !origin->is(Json::Kind::array) || origin->items.size() != 2 ||
        !number_at(&origin->items[0], manifest.grid.x0) ||
        !number_at(&origin->items[1], manifest.grid.y0) ||
        !number_at(root.find("spacing_m"), manifest.grid.spacing) ||
        !number_at(root.find("nx"), nx) || !number_at(root.find("ny"), ny)) {
      error = "origin_m, spacing_m, nx or ny missing";
      return false;
    }
    manifest.grid.nx = static_cast<int>(nx);
    manifest.grid.ny = static_cast<int>(ny);
    const Json* layers = root.find("layers");
    if (layers == nullptr || !layers->is(Json::Kind::array)) {
      error = "layers missing";
      return false;
    }
    for (const Json& item : layers->items) {
      LayerEntry entry;
      if (!string_at(item.find("name"), entry.name) ||
          !string_at(item.find("dtype"), entry.dtype) ||
          !string_at(item.find("units"), entry.units) ||
          !string_at(item.find("file"), entry.file)) {
        error = "a layer entry lacks name, dtype, units or file";
        return false;
      }
      manifest.layers.push_back(entry);
    }
    const Json* instances = root.find("instances");
    if (instances != nullptr && !instances->is(Json::Kind::null)) {
      double count = 0.0;
      const Json* columns = instances->find("columns");
      if (!string_at(instances->find("file"), manifest.instances_file) ||
          !number_at(instances->find("count"), count) || columns == nullptr ||
          !columns->is(Json::Kind::array)) {
        error = "instances lacks file, count or columns";
        return false;
      }
      manifest.has_instances = true;
      manifest.instances_count = static_cast<std::int64_t>(count);
      for (const Json& item : columns->items) {
        InstanceColumn column;
        if (!string_at(item.find("name"), column.name) ||
            !string_at(item.find("dtype"), column.dtype)) {
          error = "an instance column lacks name or dtype";
          return false;
        }
        manifest.columns.push_back(column);
      }
    }
    const Json* generator = root.find("generator");
    if (generator != nullptr) {
      manifest.generator = *generator;
    }
    return true;
  }

  // ---- Layers and instances on the host ----

  struct Instances {
    std::size_t count = 0;
    std::map<std::string, std::vector<double>> columns;  // every column as double
    std::vector<std::uint64_t> instance_id;              // exact

    const std::vector<double>& at(const std::string& name) const {
      static const std::vector<double> empty;
      const auto found = columns.find(name);
      return found == columns.end() ? empty : found->second;
    }
  };

  struct HostLayers {
    Manifest manifest;
    std::map<std::string, std::vector<float>> f32;
    std::map<std::string, std::vector<std::uint8_t>> u8;
    std::map<std::string, std::vector<std::uint8_t>> raw;  // file bytes by layer name
    std::vector<std::uint8_t> instances_raw;
    Instances instances;

    const LayerGrid& grid() const { return manifest.grid; }
    const std::vector<float>& layer(const std::string& name) const { return f32.at(name); }
    const std::vector<std::uint8_t>& classes() const { return u8.at("land_cover"); }
    const std::vector<std::uint8_t>& templates() const { return u8.at("canopy_template"); }
  };

  inline double decode_value(const std::uint8_t* bytes, const std::string& dtype) {
    if (dtype == "f32") {
      float value = 0.0F;
      std::memcpy(&value, bytes, 4);
      return value;
    }
    if (dtype == "f64") {
      double value = 0.0;
      std::memcpy(&value, bytes, 8);
      return value;
    }
    if (dtype == "u8") {
      return bytes[0];
    }
    if (dtype == "u16") {
      std::uint16_t value = 0;
      std::memcpy(&value, bytes, 2);
      return value;
    }
    if (dtype == "u32") {
      std::uint32_t value = 0;
      std::memcpy(&value, bytes, 4);
      return value;
    }
    if (dtype == "u64") {
      std::uint64_t value = 0;
      std::memcpy(&value, bytes, 8);
      return static_cast<double>(value);
    }
    if (dtype == "i32") {
      std::int32_t value = 0;
      std::memcpy(&value, bytes, 4);
      return value;
    }
    return kNaN;
  }

  // Reads every layer and the instance table of an exported directory (host little-endian).
  inline bool read_layers(CheckLog& log, const std::filesystem::path& directory, HostLayers& out) {
    std::string error;
    if (!read_manifest(directory, out.manifest, error)) {
      return log.is_true("read the manifest in " + directory.string(), false, error);
    }
    const std::size_t cells = out.manifest.grid.cells();
    for (const LayerEntry& entry : out.manifest.layers) {
      std::vector<std::uint8_t> bytes;
      if (!read_file(directory / entry.file, bytes)) {
        return log.is_true("read layer " + entry.name, false, entry.file);
      }
      const std::size_t width = dtype_bytes(entry.dtype);
      if (width == 0 || bytes.size() != cells * width) {
        return log.is_true("layer " + entry.name + " size",
                           false,
                           std::to_string(bytes.size()) + " bytes for " + std::to_string(cells) +
                               " cells of " + entry.dtype);
      }
      if (entry.dtype == "f32") {
        std::vector<float> values(cells);
        std::memcpy(values.data(), bytes.data(), bytes.size());
        out.f32[entry.name] = std::move(values);
      } else if (entry.dtype == "u8") {
        out.u8[entry.name] = bytes;
      }
      out.raw[entry.name] = std::move(bytes);
    }
    if (out.manifest.has_instances) {
      if (!read_file(directory / out.manifest.instances_file, out.instances_raw)) {
        return log.is_true("read the instance table", false, out.manifest.instances_file);
      }
      std::size_t row_bytes = 0;
      for (const InstanceColumn& column : out.manifest.columns) {
        row_bytes += dtype_bytes(column.dtype);
      }
      const std::size_t count = out.manifest.instances_count < 0
                                    ? 0
                                    : static_cast<std::size_t>(out.manifest.instances_count);
      if (row_bytes == 0 || out.instances_raw.size() != count * row_bytes) {
        return log.is_true("instance table size",
                           false,
                           std::to_string(out.instances_raw.size()) + " bytes for " +
                               std::to_string(count) + " rows of " + std::to_string(row_bytes));
      }
      out.instances.count = count;
      std::size_t offset = 0;
      for (const InstanceColumn& column : out.manifest.columns) {
        std::vector<double> values(count);
        const std::size_t width = dtype_bytes(column.dtype);
        for (std::size_t row = 0; row < count; ++row) {
          const std::uint8_t* at = out.instances_raw.data() + row * row_bytes + offset;
          values[row] = decode_value(at, column.dtype);
          if (column.name == "instance_id") {
            std::uint64_t id = 0;
            std::memcpy(&id, at, std::min<std::size_t>(width, 8));
            out.instances.instance_id.push_back(id);
          }
        }
        out.instances.columns[column.name] = std::move(values);
        offset += width;
      }
    }
    return true;
  }

  // ---- Crafted directories for the import checks ----

  struct CraftedLayer {
    std::string name;
    std::string dtype;
    std::string units;
    std::vector<std::uint8_t> bytes;
  };

  struct CraftedDirectory {
    std::string format = "curf.terrain.layers";
    std::int64_t version = 1;
    double latitude_deg = 0.0;
    double longitude_deg = 0.0;
    double height_m = 0.0;
    std::string crs = "EPSG:4326";
    LayerGrid grid;
    std::vector<CraftedLayer> layers;
  };

  template <typename Value>
  std::vector<std::uint8_t> bytes_of(const std::vector<Value>& values) {
    std::vector<std::uint8_t> bytes(values.size() * sizeof(Value));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
  }

  // Writes layers.json and one <name>.bin per layer; no instance table; generator "imported".
  inline bool write_crafted(const std::filesystem::path& directory,
                            const CraftedDirectory& crafted) {
    std::filesystem::create_directories(directory);
    std::string layers;
    for (std::size_t index = 0; index < crafted.layers.size(); ++index) {
      const CraftedLayer& layer = crafted.layers[index];
      const std::string file = layer.name + ".bin";
      if (!write_file(directory / file, layer.bytes.data(), layer.bytes.size())) {
        return false;
      }
      layers += std::string(index == 0 ? "" : ", ") + "{\"name\": " + json_string(layer.name) +
                ", \"dtype\": " + json_string(layer.dtype) +
                ", \"units\": " + json_string(layer.units) + ", \"file\": " + json_string(file) +
                "}";
    }
    const std::string manifest =
        "{\"format\": " + json_string(crafted.format) +
        ", \"version\": " + std::to_string(crafted.version) +
        ", \"georeference\": {\"latitude_deg\": " + json_number(crafted.latitude_deg) +
        ", \"longitude_deg\": " + json_number(crafted.longitude_deg) +
        ", \"height_m\": " + json_number(crafted.height_m) +
        ", \"crs\": " + json_string(crafted.crs) + "}, \"origin_m\": [" +
        json_number(crafted.grid.x0) + ", " + json_number(crafted.grid.y0) +
        "], \"spacing_m\": " + json_number(crafted.grid.spacing) +
        ", \"nx\": " + std::to_string(crafted.grid.nx) +
        ", \"ny\": " + std::to_string(crafted.grid.ny) + ", \"layers\": [" + layers +
        "], \"generator\": \"imported\"}\n";
    return write_text(directory / "layers.json", manifest);
  }

  // A copy of an exported directory whose manifest lists only `keep` (and the instance table
  // only when keep_instances), the other files left out.
  inline bool write_subset(CheckLog& log,
                           const std::filesystem::path& source,
                           const std::filesystem::path& target,
                           const std::vector<std::string>& keep,
                           bool keep_instances) {
    Manifest manifest;
    std::string error;
    if (!read_manifest(source, manifest, error)) {
      return log.is_true("read the source manifest", false, error);
    }
    std::filesystem::create_directories(target);
    Json document = manifest.document;
    Json kept_layers;
    kept_layers.kind = Json::Kind::array;
    for (const Json& item : document.find("layers")->items) {
      const Json* name = item.find("name");
      const Json* file = item.find("file");
      if (name == nullptr || file == nullptr) {
        continue;
      }
      if (std::find(keep.begin(), keep.end(), name->text) != keep.end()) {
        kept_layers.items.push_back(item);
        std::filesystem::copy_file(source / file->text,
                                   target / file->text,
                                   std::filesystem::copy_options::overwrite_existing);
      }
    }
    for (auto& member : document.members) {
      if (member.first == "layers") {
        member.second = kept_layers;
      }
    }
    if (keep_instances && manifest.has_instances) {
      std::filesystem::copy_file(source / manifest.instances_file,
                                 target / manifest.instances_file,
                                 std::filesystem::copy_options::overwrite_existing);
    } else {
      std::vector<std::pair<std::string, Json>> members;
      for (auto& member : document.members) {
        if (member.first != "instances") {
          members.push_back(member);
        }
      }
      document.members = members;
    }
    return log.is_true("write the subset manifest",
                       write_text(target / "layers.json", json_text(document) + "\n"));
  }

  // ---- Grid helpers ----

  inline std::size_t cell_index(const LayerGrid& grid, int i, int j) {
    return static_cast<std::size_t>(j) * static_cast<std::size_t>(grid.nx) +
           static_cast<std::size_t>(i);
  }

  // The cell containing (x, y), clamped to the grid (the nearest-cell rule).
  inline std::pair<int, int> nearest_cell(const LayerGrid& grid, double x, double y) {
    const int i =
        std::clamp(static_cast<int>(std::floor((x - grid.x0) / grid.spacing)), 0, grid.nx - 1);
    const int j =
        std::clamp(static_cast<int>(std::floor((y - grid.y0) / grid.spacing)), 0, grid.ny - 1);
    return {i, j};
  }

  inline bool inside_rectangle(const LayerGrid& grid, double x, double y) {
    return x >= grid.x0 && x <= grid.x0 + grid.nx * grid.spacing && y >= grid.y0 &&
           y <= grid.y0 + grid.ny * grid.spacing;
  }

}  // namespace terrain_test
