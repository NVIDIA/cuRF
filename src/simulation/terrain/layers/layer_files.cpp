// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Import and export of the terrain layer directory: manifest checks, raw file reads and
 * writes, and the host-device copies. Refusals log their detail and return a static message.
 */
#include "layers/layer_files.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <curf/core/diagnostics.hpp>
#include <filesystem>
#include <fstream>
#include <new>
#include <string_view>
#include <vector>

#include "layers/layer_checks.hpp"

namespace curf::terrain {
  namespace {
    // Arrays and objects in a manifest nest at most this deep.
    constexpr int kManifestMaxDepth = 64;

    static_assert(std::endian::native == std::endian::little,
                  "the layer files are little-endian and copied as is");

    struct InstanceColumn {
      const char* name;
      const char* dtype;
      std::size_t bytes;
      std::size_t offset;  // in VegetationInstance
    };

    // The columns of instances.bin, in the order export writes them.
    constexpr std::array<InstanceColumn, 14> kInstanceColumns{{
        {"instance_id", "u64", 8, offsetof(VegetationInstance, instance_id)},
        {"x_m", "f64", 8, offsetof(VegetationInstance, x_m)},
        {"y_m", "f64", 8, offsetof(VegetationInstance, y_m)},
        {"ground_elevation_m", "f32", 4, offsetof(VegetationInstance, ground_elevation_m)},
        {"height_m", "f32", 4, offsetof(VegetationInstance, height_m)},
        {"crown_semi_major_m", "f32", 4, offsetof(VegetationInstance, crown_semi_major_m)},
        {"crown_semi_minor_m", "f32", 4, offsetof(VegetationInstance, crown_semi_minor_m)},
        {"crown_rotation_rad", "f32", 4, offsetof(VegetationInstance, crown_rotation_rad)},
        {"crown_base_m", "f32", 4, offsetof(VegetationInstance, crown_base_m)},
        {"lean_azimuth_rad", "f32", 4, offsetof(VegetationInstance, lean_azimuth_rad)},
        {"lean_angle_rad", "f32", 4, offsetof(VegetationInstance, lean_angle_rad)},
        {"trunk_diameter_m", "f32", 4, offsetof(VegetationInstance, trunk_diameter_m)},
        {"template_id", "u8", 1, offsetof(VegetationInstance, template_id)},
        {"process_id", "u8", 1, offsetof(VegetationInstance, process_id)},
    }};

    // Far above any 2 km scene, and exact in a double.
    constexpr double kMaximumInstanceCount = 1.0e12;

    constexpr std::size_t instance_row_bytes() noexcept {
      std::size_t bytes = 0;
      for (const InstanceColumn& column : kInstanceColumns) bytes += column.bytes;
      return bytes;
    }

    Status refuse(const std::string& directory,
                  const std::string& detail,
                  const char* message,
                  StatusCode code = StatusCode::invalid_argument) {
      log(LogLevel::error, "curf.terrain.surface: layers_import " + directory + ": " + detail);
      return failure(code, message);
    }

    bool read_file(const std::filesystem::path& path, std::vector<std::uint8_t>& bytes) {
      std::ifstream stream(path, std::ios::binary);
      if (!stream) return false;
      stream.seekg(0, std::ios::end);
      const std::streamoff size = stream.tellg();
      if (size < 0) return false;
      stream.seekg(0, std::ios::beg);
      bytes.resize(static_cast<std::size_t>(size));
      if (size > 0) stream.read(reinterpret_cast<char*>(bytes.data()), size);
      return static_cast<bool>(stream);
    }

    bool write_file(const std::filesystem::path& path, const void* data, std::size_t size) {
      std::ofstream stream(path, std::ios::binary | std::ios::trunc);
      if (!stream) return false;
      stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
      stream.close();
      return static_cast<bool>(stream);
    }

    // Every import and export copy is ordered on the prepare stream, after the work that
    // produced its source and before the work that reads its target, and waits for it, so the
    // host buffer may be released on return.
    Status copy_and_wait(void* target,
                         const void* source,
                         std::size_t bytes,
                         cudaMemcpyKind kind,
                         cudaStream_t stream) {
      Status status = cuda_status(cudaMemcpyAsync(target, source, bytes, kind, stream));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
      return status;
    }

    bool number_at(const JsonValue* value, double& out) {
      if (value == nullptr || !value->is(JsonValue::Kind::number)) return false;
      out = value->number;
      return true;
    }

    bool string_at(const JsonValue* value, std::string& out) {
      if (value == nullptr || !value->is(JsonValue::Kind::string)) return false;
      out = value->text;
      return true;
    }

    // A file name inside the directory: relative, nonempty and without "..".
    bool contained_path(const std::string& file) {
      const std::filesystem::path path(file);
      if (file.empty() || path.is_absolute() || path.has_root_name()) return false;
      return std::none_of(path.begin(), path.end(), [](const std::filesystem::path& part) {
        return part == "..";
      });
    }

    const LayerInfo* find_layer(std::string_view name) {
      for (const LayerInfo& info : kLayerInfos)
        if (name == info.name) return &info;
      return nullptr;
    }

    bool soil_layer(LayerId id) {
      return id == LayerId::soil_moisture || id == LayerId::soil_rms_height ||
             id == LayerId::soil_correlation_length;
    }

    // Refuses a layer with a value outside its rule (layer_checks.hpp).
    Status check_values(const std::string& directory,
                        const LayerSet& layers,
                        LayerId id,
                        cudaStream_t stream) {
      std::uint64_t invalid = 0;
      const Status status =
          count_invalid_cells(id,
                              layers.data(id),
                              static_cast<const std::uint8_t*>(layers.data(LayerId::land_cover)),
                              layers.grid().cell_count(),
                              stream,
                              invalid);
      if (!is_ok(status)) return status;
      if (invalid == 0) return success();
      return refuse(directory,
                    std::to_string(invalid) + " cells of " + layer_info(id).name +
                        " break the layer's rule (land_cover a class 0..7, canopy_template 0..3 "
                        "or 255, off roads soil moisture in [0.09, 0.31] m^3/m^3, rms height in "
                        "[0.0025, 0.029] m and correlation length in [0.013, 0.097] m, elevation "
                        "and canopy finite, canopy_gain finite and > 0)",
                    "terrain layers_import layer holds values outside its rules (see the log)");
    }

    Status check_header(const std::string& directory,
                        const JsonValue& manifest,
                        const LayerSet& layers) {
      std::string format;
      double version = 0.0;
      if (!string_at(manifest.find("format"), format) || format != kManifestFormat ||
          !number_at(manifest.find("version"), version) || version != kManifestVersion)
        return refuse(directory,
                      "format must be \"curf.terrain.layers\" and version 1",
                      "terrain layers_import manifest format must be curf.terrain.layers "
                      "version 1");

      const JsonValue* georeference = manifest.find("georeference");
      const Georeference& expected = layers.georeference();
      double latitude_deg = 0.0;
      double longitude_deg = 0.0;
      double height_m = 0.0;
      std::string crs;
      if (georeference == nullptr || !number_at(georeference->find("latitude_deg"), latitude_deg) ||
          !number_at(georeference->find("longitude_deg"), longitude_deg) ||
          !number_at(georeference->find("height_m"), height_m) ||
          !string_at(georeference->find("crs"), crs))
        return refuse(directory,
                      "georeference needs latitude_deg, longitude_deg, height_m and crs",
                      "terrain layers_import manifest lacks the georeference");
      // Metadata only: the layers are read in the model's frame either way.
      if (latitude_deg != expected.latitude_deg || longitude_deg != expected.longitude_deg ||
          height_m != expected.height_m || crs != expected.crs)
        log(LogLevel::warning,
            "curf.terrain.surface: layers_import " + directory +
                ": the manifest's georeference differs from the model's; the model's is kept");

      const JsonValue* origin = manifest.find("origin_m");
      const LayerGrid& grid = layers.grid();
      double origin_x_m = 0.0;
      double origin_y_m = 0.0;
      double spacing_m = 0.0;
      double nx = 0.0;
      double ny = 0.0;
      if (origin == nullptr || !origin->is(JsonValue::Kind::array) || origin->items.size() != 2 ||
          !number_at(origin->items.data(), origin_x_m) ||
          !number_at(&origin->items[1], origin_y_m) ||
          !number_at(manifest.find("spacing_m"), spacing_m) ||
          !number_at(manifest.find("nx"), nx) || !number_at(manifest.find("ny"), ny) ||
          origin_x_m != grid.origin_m[0] || origin_y_m != grid.origin_m[1] ||
          spacing_m != grid.spacing_m || nx != grid.nx || ny != grid.ny)
        return refuse(directory,
                      "origin_m, spacing_m, nx or ny missing or different from the model's grid",
                      "terrain layers_import grid differs from the model's origin_m, spacing_m "
                      "and extent_m");
      return success();
    }

    Status import_layer_entries(const std::string& directory,
                                const JsonValue& manifest,
                                LayerSet& layers,
                                cudaStream_t stream) {
      const JsonValue* entries = manifest.find("layers");
      if (entries == nullptr || !entries->is(JsonValue::Kind::array))
        return refuse(directory,
                      "\"layers\" must be a list",
                      "terrain layers_import manifest lacks the layer list");
      std::uint32_t seen = 0;
      const std::size_t cell_count = layers.grid().cell_count();
      for (const JsonValue& entry : entries->items) {
        std::string name;
        std::string dtype;
        std::string units;
        std::string file;
        if (!string_at(entry.find("name"), name) || !string_at(entry.find("dtype"), dtype) ||
            !string_at(entry.find("units"), units) || !string_at(entry.find("file"), file))
          return refuse(directory,
                        "a layer entry lacks name, dtype, units or file",
                        "terrain layers_import lists an unknown, repeated or mistyped layer "
                        "(see the log)");
        const LayerInfo* info = find_layer(name);
        if (info == nullptr || (seen & layer_bit(info->id)) != 0 ||
            dtype != dtype_name(info->dtype) || units != info->units || !contained_path(file)) {
          std::string detail = "layer \"";
          detail.append(name).append("\" (").append(dtype).append(", ").append(units);
          detail.append(", file \"").append(file).append("\") is unknown, repeated, of another ");
          detail.append("dtype or units, or outside the directory");
          return refuse(directory,
                        detail,
                        "terrain layers_import lists an unknown, repeated or mistyped layer "
                        "(see the log)");
        }
        seen |= layer_bit(info->id);

        std::vector<std::uint8_t> bytes;
        if (!read_file(std::filesystem::path(directory) / file, bytes))
          return refuse(directory,
                        "cannot read " + file,
                        "terrain layers_import cannot read a listed file (see the log)",
                        StatusCode::io_error);
        const std::size_t expected_bytes = cell_count * dtype_bytes(info->dtype);
        if (bytes.size() != expected_bytes)
          return refuse(directory,
                        file + " holds " + std::to_string(bytes.size()) + " bytes, not " +
                            std::to_string(expected_bytes),
                        "terrain layers_import layer file size differs from nx * ny values "
                        "(see the log)");
        Status status = copy_and_wait(layers.data(info->id),
                                      bytes.data(),
                                      bytes.size(),
                                      cudaMemcpyHostToDevice,
                                      stream);
        if (!is_ok(status)) return status;
        // The soil rule depends on the final land cover (roads are exempt), so the soil layers
        // are checked after generation (check_imported_soil).
        if (!soil_layer(info->id)) {
          status = check_values(directory, layers, info->id, stream);
          if (!is_ok(status)) return status;
        }
        layers.mark_imported(info->id);
      }
      return success();
    }

    Status import_instances(const std::string& directory,
                            const JsonValue& manifest,
                            LayerSet& layers,
                            cudaStream_t stream) {
      const JsonValue* table = manifest.find("instances");
      if (table == nullptr || table->is(JsonValue::Kind::null)) return success();
      constexpr const char* malformed =
          "terrain layers_import instance table is malformed (see the log)";
      std::string file;
      double count_value = 0.0;
      const JsonValue* columns = table->find("columns");
      if (!string_at(table->find("file"), file) || !contained_path(file) ||
          !number_at(table->find("count"), count_value) || !(count_value >= 0.0) ||
          count_value > kMaximumInstanceCount ||
          count_value != static_cast<double>(static_cast<std::int64_t>(count_value)) ||
          columns == nullptr || !columns->is(JsonValue::Kind::array))
        return refuse(directory,
                      "instances needs file, an integer count >= 0 and columns",
                      malformed);

      // Every catalog column exactly once with its dtype, in any order.
      std::vector<const InstanceColumn*> order;
      std::uint32_t seen = 0;
      for (const JsonValue& item : columns->items) {
        std::string name;
        std::string dtype;
        const InstanceColumn* match = nullptr;
        if (string_at(item.find("name"), name) && string_at(item.find("dtype"), dtype))
          for (std::size_t c = 0; c < kInstanceColumns.size(); ++c)
            if (name == kInstanceColumns[c].name && dtype == kInstanceColumns[c].dtype &&
                (seen & (1u << c)) == 0) {
              match = &kInstanceColumns[c];
              seen |= 1u << c;
            }
        if (match == nullptr) {
          std::string detail = "instance column \"";
          detail.append(name).append("\" (").append(dtype).append(
              ") is unknown, repeated or of another dtype");
          return refuse(directory, detail, malformed);
        }
        order.push_back(match);
      }
      if (order.size() != kInstanceColumns.size())
        return refuse(directory, "the instance table lacks columns", malformed);

      std::vector<std::uint8_t> bytes;
      if (!read_file(std::filesystem::path(directory) / file, bytes))
        return refuse(directory,
                      "cannot read " + file,
                      "terrain layers_import cannot read a listed file (see the log)",
                      StatusCode::io_error);
      const auto count = static_cast<std::int64_t>(count_value);
      constexpr std::size_t row_bytes = instance_row_bytes();
      if (bytes.size() != static_cast<std::size_t>(count) * row_bytes)
        return refuse(directory,
                      file + " holds " + std::to_string(bytes.size()) + " bytes, not " +
                          std::to_string(count) + " rows of " + std::to_string(row_bytes),
                      malformed);

      std::vector<VegetationInstance> rows(static_cast<std::size_t>(count));
      for (std::size_t row = 0; row < rows.size(); ++row) {
        std::memset(&rows[row], 0, sizeof(VegetationInstance));
        const std::uint8_t* source = bytes.data() + row * row_bytes;
        for (const InstanceColumn* column : order) {
          std::memcpy(reinterpret_cast<std::uint8_t*>(&rows[row]) + column->offset,
                      source,
                      column->bytes);
          source += column->bytes;
        }
      }
      Status status = layers.resize_instances(count);
      if (is_ok(status) && count > 0)
        status = copy_and_wait(layers.instances(),
                               rows.data(),
                               rows.size() * sizeof(VegetationInstance),
                               cudaMemcpyHostToDevice,
                               stream);
      std::uint64_t invalid = 0;
      if (is_ok(status))
        status = count_invalid_instances(layers.instances(), count, layers.grid(), stream, invalid);
      if (!is_ok(status)) return status;
      if (invalid != 0)
        return refuse(directory,
                      std::to_string(invalid) +
                          " instance rows have a nonfinite or negative size, an unknown template "
                          "or process, or a stem outside the layer rectangle",
                      "terrain layers_import instance rows hold invalid values (see the log)");
      layers.mark_instances_imported();
      return success();
    }

    JsonValue manifest_of(const LayerSet& layers, const JsonValue& generator) {
      const Georeference& georeference = layers.georeference();
      const LayerGrid& grid = layers.grid();
      JsonValue manifest = JsonValue::object();
      manifest.add("format", JsonValue::of_string(kManifestFormat));
      manifest.add("version", JsonValue::of_i64(kManifestVersion));
      JsonValue anchor = JsonValue::object();
      anchor.add("latitude_deg", JsonValue::of_double(georeference.latitude_deg));
      anchor.add("longitude_deg", JsonValue::of_double(georeference.longitude_deg));
      anchor.add("height_m", JsonValue::of_double(georeference.height_m));
      anchor.add("crs", JsonValue::of_string(georeference.crs));
      manifest.add("georeference", std::move(anchor));
      JsonValue origin = JsonValue::array();
      origin.push(JsonValue::of_double(grid.origin_m[0]));
      origin.push(JsonValue::of_double(grid.origin_m[1]));
      manifest.add("origin_m", std::move(origin));
      manifest.add("spacing_m", JsonValue::of_double(grid.spacing_m));
      manifest.add("nx", JsonValue::of_i64(grid.nx));
      manifest.add("ny", JsonValue::of_i64(grid.ny));

      JsonValue entries = JsonValue::array();
      for (const LayerInfo& info : kLayerInfos) {
        JsonValue entry = JsonValue::object();
        entry.add("name", JsonValue::of_string(info.name));
        entry.add("dtype", JsonValue::of_string(dtype_name(info.dtype)));
        entry.add("units", JsonValue::of_string(info.units));
        entry.add("file", JsonValue::of_string(std::string(info.name) + ".bin"));
        entries.push(std::move(entry));
      }
      manifest.add("layers", std::move(entries));

      JsonValue table = JsonValue::object();
      table.add("file", JsonValue::of_string(kInstancesFile));
      table.add("count", JsonValue::of_i64(layers.instance_count()));
      JsonValue columns = JsonValue::array();
      for (const InstanceColumn& column : kInstanceColumns) {
        JsonValue item = JsonValue::object();
        item.add("name", JsonValue::of_string(column.name));
        item.add("dtype", JsonValue::of_string(column.dtype));
        columns.push(std::move(item));
      }
      table.add("columns", std::move(columns));
      manifest.add("instances", std::move(table));
      manifest.add("generator", generator);
      return manifest;
    }

    Status export_files(const std::string& directory,
                        const LayerSet& layers,
                        const JsonValue& generator,
                        cudaStream_t stream) {
      const auto write_failed = [&](const std::string& file) {
        log(LogLevel::error,
            "curf.terrain.surface: layers_export " + directory + ": cannot write " + file);
        return failure(StatusCode::io_error,
                       "terrain layers_export cannot write a file (see the log)");
      };
      Status status = success();
      std::error_code created;
      std::filesystem::create_directories(directory, created);
      if (created) return write_failed("the directory");

      const std::filesystem::path root(directory);
      std::vector<std::uint8_t> bytes;
      for (const LayerInfo& info : kLayerInfos) {
        bytes.resize(layers.grid().cell_count() * dtype_bytes(info.dtype));
        status = copy_and_wait(bytes.data(),
                               layers.data(info.id),
                               bytes.size(),
                               cudaMemcpyDeviceToHost,
                               stream);
        if (!is_ok(status)) return status;
        const std::string file = std::string(info.name) + ".bin";
        if (!write_file(root / file, bytes.data(), bytes.size())) return write_failed(file);
      }

      const auto count = static_cast<std::size_t>(layers.instance_count());
      std::vector<VegetationInstance> rows(count);
      if (count > 0) {
        status = copy_and_wait(rows.data(),
                               layers.instances(),
                               count * sizeof(VegetationInstance),
                               cudaMemcpyDeviceToHost,
                               stream);
        if (!is_ok(status)) return status;
      }
      constexpr std::size_t row_bytes = instance_row_bytes();
      bytes.assign(count * row_bytes, 0);
      for (std::size_t row = 0; row < count; ++row) {
        std::uint8_t* target = bytes.data() + row * row_bytes;
        for (const InstanceColumn& column : kInstanceColumns) {
          std::memcpy(target,
                      reinterpret_cast<const std::uint8_t*>(&rows[row]) + column.offset,
                      column.bytes);
          target += column.bytes;
        }
      }
      if (!write_file(root / kInstancesFile, bytes.data(), bytes.size()))
        return write_failed(kInstancesFile);

      const std::string text = internal::write_json(manifest_of(layers, generator));
      if (!write_file(root / kManifestFile, text.data(), text.size()))
        return write_failed(kManifestFile);
      return success();
    }
  }  // namespace

  bool has_manifest(const std::string& directory) noexcept {
    try {
      std::error_code error;
      return std::filesystem::is_regular_file(std::filesystem::path(directory) / kManifestFile,
                                              error);
    } catch (...) {
      return false;
    }
  }

  Status import_layers(const std::string& directory,
                       LayerSet& layers,
                       cudaStream_t stream) noexcept {
    try {
      std::vector<std::uint8_t> bytes;
      if (!read_file(std::filesystem::path(directory) / kManifestFile, bytes))
        return refuse(directory,
                      std::string("cannot read ") + kManifestFile,
                      "terrain layers_import cannot read a listed file (see the log)",
                      StatusCode::io_error);
      JsonValue manifest;
      std::string error;
      if (!internal::parse_json(
              std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()),
              manifest,
              error,
              kManifestMaxDepth) ||
          !manifest.is(JsonValue::Kind::object))
        return refuse(directory,
                      std::string(kManifestFile) + " is not a JSON object: " + error,
                      "terrain layers_import manifest is not valid JSON (see the log)");
      Status status = check_header(directory, manifest, layers);
      if (is_ok(status)) status = import_layer_entries(directory, manifest, layers, stream);
      if (is_ok(status)) status = import_instances(directory, manifest, layers, stream);
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "terrain layers_import allocation failed");
    } catch (...) {
      return failure(StatusCode::io_error, "terrain layers_import failed");
    }
  }

  Status check_imported_soil(const std::string& directory,
                             const LayerSet& layers,
                             cudaStream_t stream) noexcept {
    try {
      for (const LayerId id :
           {LayerId::soil_moisture, LayerId::soil_rms_height, LayerId::soil_correlation_length}) {
        if (!layers.layer_imported(id)) continue;
        const Status status = check_values(directory, layers, id, stream);
        if (!is_ok(status)) return status;
      }
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "terrain layers_import allocation failed");
    }
  }

  Status export_layers(const std::string& directory,
                       const LayerSet& layers,
                       const JsonValue& generator,
                       cudaStream_t stream) noexcept {
    try {
      return export_files(directory, layers, generator, stream);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "terrain layers_export allocation failed");
    } catch (...) {
      return failure(StatusCode::io_error, "terrain layers_export failed");
    }
  }
}  // namespace curf::terrain
