// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief ocean_dump: evaluates the sea on a raster at a list of times and writes each field
 * as raw little-endian float32 files plus one meta.json with the resolved parameters, the
 * cascade plan, per-frame statistics and timings. The rendering scripts in
 * examples/simulation/tools/ocean-surface/scripts read these dumps.
 */

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <curf/core/constants.hpp>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "sampling/sea_surface.hpp"
#include "spectrum/constants.hpp"
#include "spectrum/sea_inputs.hpp"
#include "spectrum/spectrum.hpp"

namespace {

  using namespace curf;
  using namespace curf::ocean_surface;

  static_assert(std::endian::native == std::endian::little,
                "the raw rasters are written in host byte order, which must be little-endian");

  constexpr const char* kFieldNames[kSurfaceFieldCount] = {"elevation",
                                                           "slope_x",
                                                           "slope_y",
                                                           "normal_x",
                                                           "normal_y",
                                                           "normal_z",
                                                           "displacement_x",
                                                           "displacement_y",
                                                           "velocity_u",
                                                           "velocity_v",
                                                           "velocity_w",
                                                           "jacobian",
                                                           "velocity_divergence"};

  constexpr const char* kUsage = R"(usage: ocean_dump --output-dir DIR [options]

Evaluates the ocean surface on a raster at a list of absolute times and writes
<field>_<frame:04d>.f32 (float32, little-endian, [ny][nx]) and meta.json into DIR
(meta.json alone with --statistics-only).
Runs on the current CUDA device. Values are SI; pairs are written "x,y".

Sea (defaults as in the curf.ocean_surface.sea model):
  --sea-state N              0..9 (default 3)
  --seed N                   integer >= 0 (default 0)
  --epoch-gps-ns N           model epoch (default 0); times are seconds since it
  --direction-deg D          travel direction, counterclockwise from +x (default 0)
  --current-mps X,Y          uniform current (default 0,0)
  --choppiness C             0..1 (default 1)
  --mean-level-m Z           (default 0)
  --hs-m H  --tp-s T  --gamma G  --spreading-s-max S  --wind-speed-mps U
                             overrides of the sea-state preset
  --second-order on|off      second-order (bound-wave) correction (default on)
  --rank R                   second order: terms per kernel, 1..64 (default 8)
  --center-m X,Y             region center (default 0,0)
  --extent-m X,Y             region extent (default 2000,2000)
  --spacing-m S              finest raster spacing of the region (default 0.25)
  --cascade L:N[,L:N...]     explicit cascade tiles, coarsest first (default automatic)

Raster (default: the region at its spacing):
  --origin-m X,Y             position of raster point (0, 0)
  --nx N  --ny N             raster size
  --raster-spacing-m S       raster spacing (default: --spacing-m)
  --window N                 largest window edge per evaluation (default 2048)

Times and fields:
  --t0-s T  --dt-s D  --count N
                             frames at T + k D, k = 0..N-1 (defaults 0, 0.1, 1)
  --fields A,B,...           any of elevation slope_x slope_y normal_x normal_y
                             normal_z displacement_x displacement_y velocity_u
                             velocity_v velocity_w jacobian velocity_divergence, or "all"
                             (default elevation,slope_x,slope_y,normal_x,normal_y,normal_z)
  --output-dir DIR           created if missing; refused if not empty
  --overwrite                allow a nonempty DIR (files of the same name are replaced)
                             and outputs above 20 GB
  --allow-large              allow outputs above 20 GB
  --statistics-only          write meta.json with the moments, and no rasters
  --help                     this text
)";

  // A command-line error: printed with the usage hint, exit code 2.
  struct UsageError {
    std::string message;
  };

  struct DumpOptions {
    SeaInputs inputs;
    std::optional<double> origin_m[2];
    std::optional<int> nx;
    std::optional<int> ny;
    std::optional<double> raster_spacing_m;
    int window_edge = 2048;
    double t0_s = 0.0;
    double dt_s = 0.1;
    int frame_count = 1;
    std::uint32_t field_mask = 0;
    std::vector<int> fields;
    std::string output_dir;
    bool overwrite = false;
    bool allow_large = false;
    bool statistics_only = false;
  };

  double parse_double(std::string_view flag, const std::string& text) {
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(value)) {
      throw UsageError{std::string(flag) + ": expected a finite number, got '" + text + "'"};
    }
    return value;
  }

  template <typename Integer>
  Integer parse_integer(std::string_view flag, const std::string& text) {
    Integer value{};
    const char* last = text.data() + text.size();
    const auto [end, error] = std::from_chars(text.data(), last, value);
    if (text.empty() || error != std::errc() || end != last) {
      throw UsageError{std::string(flag) + ": expected an integer, got '" + text + "'"};
    }
    return value;
  }

  std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    std::stringstream stream(text);
    std::string part;
    while (std::getline(stream, part, separator)) parts.push_back(part);
    if (!text.empty() && text.back() == separator) parts.emplace_back();
    return parts;
  }

  void parse_pair(std::string_view flag, const std::string& text, double (&pair)[2]) {
    const std::vector<std::string> parts = split(text, ',');
    if (parts.size() != 2) {
      throw UsageError{std::string(flag) + ": expected X,Y, got '" + text + "'"};
    }
    pair[0] = parse_double(flag, parts[0]);
    pair[1] = parse_double(flag, parts[1]);
  }

  void parse_fields(const std::string& text, DumpOptions& options) {
    options.fields.clear();
    options.field_mask = 0;
    const std::vector<std::string> names =
        text == "all" ? std::vector<std::string>(std::begin(kFieldNames), std::end(kFieldNames))
                      : split(text, ',');
    for (const std::string& name : names) {
      const auto* found = std::find(std::begin(kFieldNames), std::end(kFieldNames), name);
      if (found == std::end(kFieldNames)) {
        throw UsageError{"--fields: unknown field '" + name + "'"};
      }
      const int field = static_cast<int>(found - std::begin(kFieldNames));
      if ((options.field_mask & (1u << field)) == 0) options.fields.push_back(field);
      options.field_mask |= 1u << field;
    }
  }

  void parse_cascade(const std::string& text, SeaInputs& inputs) {
    inputs.cascade.clear();
    for (const std::string& tile_text : split(text, ',')) {
      const std::vector<std::string> parts = split(tile_text, ':');
      if (parts.size() != 2) {
        throw UsageError{"--cascade: expected L:N per tile, got '" + tile_text + "'"};
      }
      inputs.cascade.push_back(
          {parse_double("--cascade", parts[0]), parse_integer<int>("--cascade", parts[1])});
    }
  }

  DumpOptions parse_options(const std::vector<std::string>& arguments) {
    DumpOptions options;
    parse_fields("elevation,slope_x,slope_y,normal_x,normal_y,normal_z", options);
    SeaInputs& inputs = options.inputs;

    for (std::size_t index = 0; index < arguments.size(); ++index) {
      std::string flag = arguments[index];
      std::optional<std::string> inline_value;
      if (const std::size_t equals = flag.find('='); equals != std::string::npos) {
        inline_value = flag.substr(equals + 1);
        flag = flag.substr(0, equals);
      }
      if (flag == "--overwrite" || flag == "--allow-large" || flag == "--statistics-only") {
        if (inline_value) throw UsageError{flag + " takes no value"};
        (flag == "--overwrite"     ? options.overwrite
         : flag == "--allow-large" ? options.allow_large
                                   : options.statistics_only) = true;
        continue;
      }
      if (!flag.starts_with("--")) throw UsageError{"unexpected argument '" + flag + "'"};
      if (!inline_value && index + 1 >= arguments.size())
        throw UsageError{flag + ": missing value"};
      const std::string value = inline_value.has_value() ? *inline_value : arguments[++index];

      if (flag == "--sea-state") {
        inputs.sea_state = parse_integer<int>(flag, value);
      } else if (flag == "--seed") {
        // The model's range: an int64 >= 0.
        const auto seed = parse_integer<std::int64_t>(flag, value);
        if (seed < 0) throw UsageError{"--seed must be >= 0"};
        inputs.seed = static_cast<std::uint64_t>(seed);
      } else if (flag == "--epoch-gps-ns") {
        inputs.epoch_gps_ns = parse_integer<std::int64_t>(flag, value);
      } else if (flag == "--direction-deg") {
        inputs.direction_deg = parse_double(flag, value);
      } else if (flag == "--current-mps") {
        parse_pair(flag, value, inputs.current_mps);
      } else if (flag == "--choppiness") {
        inputs.choppiness = parse_double(flag, value);
      } else if (flag == "--mean-level-m") {
        inputs.mean_level_m = parse_double(flag, value);
      } else if (flag == "--hs-m") {
        inputs.overrides.hs_m = parse_double(flag, value);
      } else if (flag == "--tp-s") {
        inputs.overrides.tp_s = parse_double(flag, value);
      } else if (flag == "--gamma") {
        inputs.overrides.gamma = parse_double(flag, value);
      } else if (flag == "--spreading-s-max") {
        inputs.overrides.spreading_s_max = parse_double(flag, value);
      } else if (flag == "--wind-speed-mps") {
        inputs.overrides.wind_speed_mps = parse_double(flag, value);
      } else if (flag == "--second-order") {
        if (value != "on" && value != "off") {
          throw UsageError{"--second-order: expected on or off, got '" + value + "'"};
        }
        inputs.second_order.enabled = value == "on";
      } else if (flag == "--rank") {
        inputs.second_order.rank = parse_integer<int>(flag, value);
      } else if (flag == "--center-m") {
        parse_pair(flag, value, inputs.region.center_m);
      } else if (flag == "--extent-m") {
        parse_pair(flag, value, inputs.region.extent_m);
      } else if (flag == "--spacing-m") {
        inputs.region.spacing_m = parse_double(flag, value);
      } else if (flag == "--cascade") {
        parse_cascade(value, inputs);
      } else if (flag == "--origin-m") {
        double origin_m[2];
        parse_pair(flag, value, origin_m);
        options.origin_m[0] = origin_m[0];
        options.origin_m[1] = origin_m[1];
      } else if (flag == "--nx") {
        options.nx = parse_integer<int>(flag, value);
      } else if (flag == "--ny") {
        options.ny = parse_integer<int>(flag, value);
      } else if (flag == "--raster-spacing-m") {
        options.raster_spacing_m = parse_double(flag, value);
      } else if (flag == "--window") {
        options.window_edge = parse_integer<int>(flag, value);
      } else if (flag == "--t0-s") {
        options.t0_s = parse_double(flag, value);
      } else if (flag == "--dt-s") {
        options.dt_s = parse_double(flag, value);
      } else if (flag == "--count") {
        options.frame_count = parse_integer<int>(flag, value);
      } else if (flag == "--fields") {
        parse_fields(value, options);
      } else if (flag == "--output-dir") {
        options.output_dir = value;
      } else {
        throw UsageError{"unknown option '" + flag + "'"};
      }
    }

    if (options.output_dir.empty()) throw UsageError{"--output-dir is required"};
    if (options.nx.has_value() && *options.nx <= 0) throw UsageError{"--nx must be positive"};
    if (options.ny.has_value() && *options.ny <= 0) throw UsageError{"--ny must be positive"};
    if (options.raster_spacing_m.has_value() && *options.raster_spacing_m <= 0.0) {
      throw UsageError{"--raster-spacing-m must be positive"};
    }
    if (options.window_edge < 16 || options.window_edge > 8192) {
      throw UsageError{"--window must be in 16..8192"};
    }
    if (options.frame_count < 1 || options.frame_count > 100000) {
      throw UsageError{"--count must be in 1..100000"};
    }
    if (options.fields.empty()) throw UsageError{"--fields: no field selected"};
    return options;
  }

  // The raster: the region at its spacing unless the window flags say otherwise.
  GridSpec resolve_raster(const DumpOptions& options, const SeaParameters& parameters) {
    const SeaRegion& region = parameters.region;
    const double spacing_m = options.raster_spacing_m.value_or(region.spacing_m);
    GridSpec raster{};
    for (int axis = 0; axis < 2; ++axis) {
      raster.spacing[axis] = spacing_m;
      raster.origin[axis] =
          options.origin_m[axis].value_or(region.center_m[axis] - 0.5 * region.extent_m[axis]);
    }
    const double default_nx = std::round(region.extent_m[0] / spacing_m);
    const double default_ny = std::round(region.extent_m[1] / spacing_m);
    if (!options.nx.has_value() && default_nx > std::numeric_limits<std::int32_t>::max()) {
      throw UsageError{"the default raster is too large; set --nx"};
    }
    if (!options.ny.has_value() && default_ny > std::numeric_limits<std::int32_t>::max()) {
      throw UsageError{"the default raster is too large; set --ny"};
    }
    raster.nx = options.nx.value_or(std::max(1, static_cast<int>(default_nx)));
    raster.ny = options.ny.value_or(std::max(1, static_cast<int>(default_ny)));
    return raster;
  }

  // Raised for a failed library or CUDA call: exit code 1.
  struct RunError {
    std::string message;
  };

  void check(Status status, const std::string& what) {
    if (!is_ok(status)) {
      throw RunError{what + ": " + (status.message != nullptr ? status.message : "error")};
    }
  }

  void check_cuda(cudaError_t error, const std::string& what) {
    if (error != cudaSuccess) throw RunError{what + ": " + cudaGetErrorString(error)};
  }

  // Power sums of one field over a frame, skipping nonfinite values; moments from them.
  struct FieldMoments {
    std::uint64_t count = 0;
    std::uint64_t nonfinite_count = 0;
    double shift = 0.0;  // subtracted before the sums, for precision
    double sum[4] = {0.0, 0.0, 0.0, 0.0};
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();

    void add(const float* values, std::size_t count_in_row) {
      for (std::size_t index = 0; index < count_in_row; ++index) {
        const double value = values[index];
        if (!std::isfinite(value)) {
          ++nonfinite_count;
          continue;
        }
        const double centered = value - shift;
        const double squared = centered * centered;
        sum[0] += centered;
        sum[1] += squared;
        sum[2] += squared * centered;
        sum[3] += squared * squared;
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
        ++count;
      }
    }
  };

  // Minimal JSON emitter: callers write keys and values in order; nonfinite numbers are null.
  class JsonWriter {
   public:
    std::string text() const { return out_.str() + "\n"; }

    JsonWriter& begin_object(std::string_view key = {}) { return open(key, '{'); }
    JsonWriter& end_object() { return close('}'); }
    JsonWriter& begin_array(std::string_view key = {}) { return open(key, '['); }
    JsonWriter& end_array() { return close(']'); }

    JsonWriter& number(std::string_view key, double value) {
      prefix(key);
      if (!std::isfinite(value)) {
        out_ << "null";
      } else {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%.17g", value);
        out_ << buffer;
      }
      return *this;
    }

    JsonWriter& integer(std::string_view key, std::int64_t value) {
      prefix(key);
      out_ << value;
      return *this;
    }

    JsonWriter& unsigned_integer(std::string_view key, std::uint64_t value) {
      prefix(key);
      out_ << value;
      return *this;
    }

    JsonWriter& boolean(std::string_view key, bool value) {
      prefix(key);
      out_ << (value ? "true" : "false");
      return *this;
    }

    JsonWriter& null(std::string_view key) {
      prefix(key);
      out_ << "null";
      return *this;
    }

    JsonWriter& string(std::string_view key, std::string_view value) {
      prefix(key);
      quote(value);
      return *this;
    }

    JsonWriter& pair(std::string_view key, const double (&values)[2]) {
      begin_array(key);
      number({}, values[0]);
      number({}, values[1]);
      return end_array();
    }

   private:
    JsonWriter& open(std::string_view key, char bracket) {
      prefix(key);
      out_ << bracket;
      first_.push_back(true);
      return *this;
    }

    JsonWriter& close(char bracket) {
      const bool empty = first_.back();
      first_.pop_back();
      if (!empty) newline();
      out_ << bracket;
      return *this;
    }

    void prefix(std::string_view key) {
      if (!first_.empty()) {
        if (!first_.back()) out_ << ',';
        first_.back() = false;
        newline();
      }
      if (!key.empty()) {
        quote(key);
        out_ << ": ";
      }
    }

    void newline() { out_ << '\n' << std::string(2 * first_.size(), ' '); }

    void quote(std::string_view value) {
      out_ << '"';
      for (const char character : value) {
        switch (character) {
          case '"':
            out_ << "\\\"";
            break;
          case '\\':
            out_ << "\\\\";
            break;
          case '\n':
            out_ << "\\n";
            break;
          case '\t':
            out_ << "\\t";
            break;
          default:
            if (static_cast<unsigned char>(character) < 0x20) {
              char buffer[8];
              std::snprintf(buffer, sizeof(buffer), "\\u%04x", character);
              out_ << buffer;
            } else {
              out_ << character;
            }
        }
      }
      out_ << '"';
    }

    std::ostringstream out_;
    std::vector<bool> first_;
  };

  double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  struct FrameRecord {
    double t_s = 0.0;
    double evaluate_s = 0.0;
    double write_s = 0.0;
    SurfaceStatistics statistics{};
    std::vector<FieldMoments> moments;  // one per requested field
  };

  // Owns the device output windows and the stream.
  class DeviceResources {
   public:
    ~DeviceResources() {
      for (float* buffer : buffers_) cudaFree(buffer);
      if (stream_ != nullptr) cudaStreamDestroy(stream_);
    }

    void create_stream() { check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate"); }

    float* allocate(std::size_t count) {
      void* buffer = nullptr;
      check_cuda(cudaMalloc(&buffer, count * sizeof(float)), "cudaMalloc of an output window");
      buffers_.push_back(static_cast<float*>(buffer));
      return buffers_.back();
    }

    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }

   private:
    cudaStream_t stream_ = nullptr;
    std::vector<float*> buffers_;
  };

  std::string frame_file_name(int field, int frame) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%s_%04d.f32", kFieldNames[field], frame);
    return buffer;
  }

  // Evaluates one frame window by window; writes each window's rows into the raw files.
  FrameRecord dump_frame(SeaSurface& surface,
                         const DumpOptions& options,
                         const SeaParameters& parameters,
                         const GridSpec& raster,
                         int frame,
                         float* const* device_outputs,
                         std::vector<std::vector<float>>& host_windows,
                         cudaStream_t stream) {
    FrameRecord record;
    record.t_s = options.t0_s + frame * options.dt_s;
    record.moments.resize(options.fields.size());
    for (std::size_t slot = 0; slot < options.fields.size(); ++slot) {
      record.moments[slot].shift =
          options.fields[slot] == int(SurfaceField::elevation) ? parameters.mean_level_m : 0.0;
    }

    const std::filesystem::path directory(options.output_dir);
    std::vector<std::fstream> files(options.fields.size());
    for (std::size_t slot = 0; slot < options.fields.size() && !options.statistics_only; ++slot) {
      const std::filesystem::path path = directory / frame_file_name(options.fields[slot], frame);
      files[slot].open(path, std::ios::out | std::ios::binary | std::ios::trunc);
      if (!files[slot]) throw RunError{"cannot open " + path.string() + " for writing"};
    }

    const int window_edge = options.window_edge;
    for (int y0 = 0; y0 < raster.ny; y0 += window_edge) {
      for (int x0 = 0; x0 < raster.nx; x0 += window_edge) {
        GridSpec window = raster;
        window.nx = std::min(window_edge, raster.nx - x0);
        window.ny = std::min(window_edge, raster.ny - y0);
        window.origin[0] = raster.origin[0] + x0 * raster.spacing[0];
        window.origin[1] = raster.origin[1] + y0 * raster.spacing[1];
        const std::size_t window_points = std::size_t(window.nx) * std::size_t(window.ny);

        const std::chrono::steady_clock::time_point evaluate_start =
            std::chrono::steady_clock::now();
        SurfaceStatistics window_statistics{};
        check(surface.evaluate_grid(window,
                                    record.t_s,
                                    options.field_mask,
                                    device_outputs,
                                    &window_statistics,
                                    stream),
              "SeaSurface::evaluate_grid");
        for (std::size_t slot = 0; slot < options.fields.size(); ++slot) {
          check_cuda(cudaMemcpyAsync(host_windows[slot].data(),
                                     device_outputs[options.fields[slot]],
                                     window_points * sizeof(float),
                                     cudaMemcpyDeviceToHost,
                                     stream),
                     "cudaMemcpyAsync of an output window");
        }
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        record.evaluate_s += seconds_since(evaluate_start);

        record.statistics.point_count += window_statistics.point_count;
        record.statistics.folded_count += window_statistics.folded_count;
        record.statistics.max_inversion_residual_m =
            std::max(record.statistics.max_inversion_residual_m,
                     window_statistics.max_inversion_residual_m);

        const std::chrono::steady_clock::time_point write_start = std::chrono::steady_clock::now();
        for (std::size_t slot = 0; slot < options.fields.size(); ++slot) {
          const float* window_values = host_windows[slot].data();
          for (int row = 0; row < window.ny; ++row) {
            const float* row_values = window_values + std::size_t(row) * window.nx;
            record.moments[slot].add(row_values, window.nx);
            if (options.statistics_only) continue;
            const std::uint64_t offset =
                (std::uint64_t(y0 + row) * std::uint64_t(raster.nx) + std::uint64_t(x0)) *
                sizeof(float);
            files[slot].seekp(static_cast<std::streamoff>(offset));
            files[slot].write(reinterpret_cast<const char*>(row_values),
                              static_cast<std::streamsize>(window.nx * sizeof(float)));
          }
        }
        record.write_s += seconds_since(write_start);
      }
    }

    for (std::size_t slot = 0; slot < options.fields.size() && !options.statistics_only; ++slot) {
      files[slot].close();
      if (!files[slot]) {
        throw RunError{"writing " + frame_file_name(options.fields[slot], frame) + " failed"};
      }
    }
    return record;
  }

  void write_moments(JsonWriter& json, const FieldMoments& moments) {
    // Central moments from the shifted power sums; NaN (null in JSON) when nothing was finite.
    const auto count = static_cast<double>(moments.count);
    const double mean = moments.sum[0] / count;
    const double raw2 = moments.sum[1] / count;
    const double raw3 = moments.sum[2] / count;
    const double raw4 = moments.sum[3] / count;
    const double variance = raw2 - mean * mean;
    const double third = raw3 - 3.0 * mean * raw2 + 2.0 * mean * mean * mean;
    const double fourth =
        raw4 - 4.0 * mean * raw3 + 6.0 * mean * mean * raw2 - 3.0 * mean * mean * mean * mean;
    const double standard_deviation = std::sqrt(std::max(variance, 0.0));
    json.unsigned_integer("count", moments.count)
        .unsigned_integer("nonfinite_count", moments.nonfinite_count)
        .number("mean", mean + moments.shift)
        .number("std", standard_deviation)
        .number("variance", variance)
        .number("skewness", third / (variance * standard_deviation))
        .number("excess_kurtosis", fourth / (variance * variance) - 3.0)
        .number("min", moments.minimum)
        .number("max", moments.maximum);
  }

  std::string meta_json(const std::vector<std::string>& command,
                        const DumpOptions& options,
                        const SeaParameters& parameters,
                        const BandLimits& limits,
                        const CascadePlan& plan,
                        const SecondOrderReport& second_order,
                        const LowRankDiagnostics* low_rank,
                        const GridSpec& raster,
                        double create_s,
                        std::size_t device_bytes_after_create,
                        std::size_t device_bytes_after_run,
                        std::uint64_t output_window_bytes,
                        const std::vector<FrameRecord>& frames) {
    JsonWriter json;
    json.begin_object();
    json.string("tool", "ocean_dump").integer("format_version", 1);

    json.begin_array("command");
    for (const std::string& argument : command) json.string({}, argument);
    json.end_array();

    cudaDeviceProp properties{};
    int device = 0;
    char pci_bus_id[32] = "unknown";
    if (cudaGetDevice(&device) == cudaSuccess &&
        cudaGetDeviceProperties(&properties, device) == cudaSuccess) {
      cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device);
    }
    json.begin_object("device")
        .integer("index", device)
        .string("name", properties.name)
        .string("pci_bus_id", pci_bus_id)
        .end_object();

    const SeaOverrides& overrides = options.inputs.overrides;
    json.begin_object("overrides");
    if (overrides.hs_m) json.number("hs_m", *overrides.hs_m);
    if (overrides.tp_s) json.number("tp_s", *overrides.tp_s);
    if (overrides.gamma) json.number("gamma", *overrides.gamma);
    if (overrides.spreading_s_max) json.number("spreading_s_max", *overrides.spreading_s_max);
    if (overrides.wind_speed_mps) json.number("wind_speed_mps", *overrides.wind_speed_mps);
    json.end_object();

    json.begin_object("parameters")
        .integer("epoch_gps_ns", parameters.epoch_gps_ns)
        .unsigned_integer("seed", parameters.seed)
        .integer("sea_state", parameters.sea_state)
        .number("hs_m", parameters.hs_m)
        .number("tp_s", parameters.tp_s)
        .number("peak_angular_frequency_rad_s", parameters.peak_angular_frequency_rad_s)
        .number("gamma", parameters.gamma)
        .number("spreading_s_max", parameters.spreading_s_max)
        .number("wind_speed_mps", parameters.wind_speed_mps)
        .number("direction_rad", parameters.direction_rad)
        .number("direction_deg", parameters.direction_rad * 180.0 / std::numbers::pi)
        .pair("current_mps", parameters.current_mps)
        .number("choppiness", parameters.choppiness)
        .number("mean_level_m", parameters.mean_level_m)
        .number("gravity_mps2", curf::kStandardGravity)
        .number("expected_m0_m2", parameters.hs_m * parameters.hs_m / 16.0)
        .begin_object("region")
        .pair("center_m", parameters.region.center_m)
        .pair("extent_m", parameters.region.extent_m)
        .number("spacing_m", parameters.region.spacing_m)
        .end_object()
        .begin_object("second_order")
        .boolean("enabled", parameters.second_order.enabled)
        .integer("rank", parameters.second_order.rank)
        .end_object()
        .end_object();

    json.begin_object("band_limits")
        .number("k_min_rad_m", limits.k_min_rad_m)
        .number("k_max_rad_m", limits.k_max_rad_m)
        .end_object();

    json.begin_object("plan").begin_array("tiles");
    for (const TileBand& tile : plan.tiles) {
      json.begin_object()
          .number("size_m", tile.size_m)
          .integer("n", tile.n)
          .number("spacing_m", tile.size_m / tile.n)
          .number("k_lo_rad_m", tile.k_lo_rad_m)
          .number("k_hi_rad_m", tile.k_hi_rad_m)
          .number("nyquist_rad_m", std::numbers::pi * tile.n / tile.size_m)
          .end_object();
    }
    json.end_array()
        .number("band_m0_m2", plan.band_m0_m2)
        .number("captured_m0_m2", plan.captured_m0_m2)
        .number("captured_hs_m", 4.0 * std::sqrt(plan.captured_m0_m2))
        .number("captured_slope_variance", plan.captured_slope_variance)
        .end_object();

    json.begin_object("second_order")
        .boolean("enabled", second_order.enabled)
        .integer("rank", second_order.rank)
        .integer("node_count", second_order.node_count)
        .number("mean_offset_m", second_order.mean_offset_m);
    if (low_rank != nullptr) {
      json.begin_array("sum_eigenvalues");
      for (double value : low_rank->sum_eigenvalues) json.number({}, value);
      json.end_array().begin_array("difference_eigenvalues");
      for (double value : low_rank->difference_eigenvalues) json.number({}, value);
      json.end_array()
          .number("max_residual_ratio", low_rank->max_residual_ratio)
          .number("max_orthogonality_error", low_rank->max_orthogonality_error)
          .unsigned_integer("create_peak_device_bytes", low_rank->create_peak_device_bytes);
    }
    json.end_object();

    json.begin_object("raster")
        .pair("origin_m", raster.origin)
        .pair("spacing_m", raster.spacing)
        .integer("nx", raster.nx)
        .integer("ny", raster.ny)
        .integer("window_edge", options.window_edge)
        .string("layout", "float32 little-endian, row-major [ny][nx], x = origin + ix * spacing");
    if (!options.statistics_only) json.string("file_pattern", "<field>_<frame:04d>.f32");
    json.boolean("statistics_only", options.statistics_only).end_object();

    json.begin_array("fields");
    for (const int field : options.fields) json.string({}, kFieldNames[field]);
    json.end_array();

    json.begin_object("times")
        .number("t0_s", options.t0_s)
        .number("dt_s", options.dt_s)
        .integer("count", options.frame_count)
        .begin_array("t_s");
    for (const FrameRecord& frame : frames) json.number({}, frame.t_s);
    json.end_array().end_object();

    json.begin_object("device_bytes")
        .unsigned_integer("after_create", device_bytes_after_create)
        .unsigned_integer("after_run", device_bytes_after_run)
        .unsigned_integer("output_windows", output_window_bytes)
        .string("max_device_bytes",
                "not applied: the tool uses SeaSurface directly, without the model's cap")
        .end_object();

    double evaluate_total_s = 0.0;
    double write_total_s = 0.0;
    for (const FrameRecord& frame : frames) {
      evaluate_total_s += frame.evaluate_s;
      write_total_s += frame.write_s;
    }
    json.begin_object("timings_s")
        .number("create", create_s)
        .number("evaluate_total", evaluate_total_s)
        .number("write_total", write_total_s)
        .end_object();

    json.begin_array("frames");
    for (std::size_t frame = 0; frame < frames.size(); ++frame) {
      const FrameRecord& record = frames[frame];
      json.begin_object()
          .integer("index", static_cast<std::int64_t>(frame))
          .number("t_s", record.t_s);
      if (!options.statistics_only) {
        json.begin_object("files");
        for (const int field : options.fields)
          json.string(kFieldNames[field], frame_file_name(field, static_cast<int>(frame)));
        json.end_object();
      }
      const SurfaceStatistics& statistics = record.statistics;
      json.begin_object("statistics")
          .unsigned_integer("point_count", statistics.point_count)
          .unsigned_integer("folded_count", statistics.folded_count)
          .number("folded_fraction",
                  statistics.point_count > 0
                      ? double(statistics.folded_count) / double(statistics.point_count)
                      : 0.0)
          .number("max_inversion_residual_m", statistics.max_inversion_residual_m)
          .end_object();
      json.begin_object("moments");
      for (std::size_t slot = 0; slot < options.fields.size(); ++slot) {
        json.begin_object(kFieldNames[options.fields[slot]]);
        write_moments(json, record.moments[slot]);
        json.end_object();
      }
      json.end_object();
      json.begin_object("timings_s")
          .number("evaluate", record.evaluate_s)
          .number("write", record.write_s)
          .end_object();
      json.end_object();
    }
    json.end_array();

    json.end_object();
    return json.text();
  }

  void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << text;
    file.close();
    if (!file) throw RunError{"writing " + path.string() + " failed"};
  }

  int run(const std::vector<std::string>& command) {
    const std::vector<std::string> arguments(command.begin() + 1, command.end());
    for (const std::string& argument : arguments) {
      if (argument == "--help" || argument == "-h") {
        std::fputs(kUsage, stdout);
        return 0;
      }
    }
    const DumpOptions options = parse_options(arguments);

    SeaParameters parameters{};
    const Status resolved = resolve_sea_parameters(options.inputs, parameters);
    if (!is_ok(resolved)) throw UsageError{std::string("invalid sea: ") + resolved.message};
    BandLimits limits{};
    const Status limited = band_limits(parameters, limits);
    if (!is_ok(limited)) throw UsageError{std::string("invalid band: ") + limited.message};
    const GridSpec raster = resolve_raster(options, parameters);

    const std::uint64_t output_bytes = options.statistics_only
                                           ? 0
                                           : std::uint64_t(raster.nx) * std::uint64_t(raster.ny) *
                                                 sizeof(float) * options.fields.size() *
                                                 std::uint64_t(options.frame_count);
    if (options.statistics_only) {
      std::printf("ocean_dump: statistics only: meta.json with the moments, no rasters\n");
    } else {
      std::printf("ocean_dump: output %zu files, %.3f GB\n",
                  options.fields.size() * std::size_t(options.frame_count),
                  double(output_bytes) * 1e-9);
    }
    constexpr std::uint64_t kLargeOutputBytes = 20'000'000'000;
    if (output_bytes > kLargeOutputBytes && !options.allow_large && !options.overwrite) {
      throw UsageError{"the output exceeds 20 GB; pass --allow-large"};
    }

    const std::filesystem::path directory(options.output_dir);
    std::error_code error;
    const bool nonempty = std::filesystem::is_directory(directory, error) &&
                          !std::filesystem::is_empty(directory, error);
    if (nonempty && !options.overwrite) {
      throw UsageError{directory.string() + " is not empty; pass --overwrite"};
    }
    std::filesystem::create_directories(directory, error);
    if (error) throw RunError{"cannot create " + directory.string() + ": " + error.message()};
    if (options.inputs.overrides.wind_speed_mps.has_value()) {
      std::fprintf(stderr,
                   "ocean_dump: wind_speed_mps %.6g is recorded only; it does not change the "
                   "geometry\n",
                   parameters.wind_speed_mps);
    }

    DeviceResources resources;
    resources.create_stream();
    const cudaStream_t stream = resources.stream();

    const std::chrono::steady_clock::time_point create_start = std::chrono::steady_clock::now();
    SeaSurface surface;
    {
      const Status created = surface.create(parameters, stream);
      if (created.code == StatusCode::invalid_argument) {
        throw UsageError{std::string("invalid sea or cascade: ") + created.message};
      }
      check(created, "SeaSurface::create");
    }
    const double create_s = seconds_since(create_start);
    const CascadePlan& plan = surface.plan();
    const std::size_t device_bytes_after_create = surface.device_bytes();

    const SecondOrderReport second_order = surface.second_order_report();

    std::printf("ocean_dump: sea state %d, Hs %.3f m, Tp %.3f s, choppiness %.3g, %zu tiles:",
                parameters.sea_state,
                parameters.hs_m,
                parameters.tp_s,
                parameters.choppiness,
                plan.tiles.size());
    for (const TileBand& tile : plan.tiles) std::printf(" %g m/%d", tile.size_m, tile.n);
    std::printf("; create %.3f s, %.1f MiB\n",
                create_s,
                double(device_bytes_after_create) / (1024.0 * 1024.0));
    if (second_order.enabled) {
      std::printf("ocean_dump: second order rank %d, %d nodes, mean offset %.3g m\n",
                  second_order.rank,
                  second_order.node_count,
                  second_order.mean_offset_m);
    }
    std::printf("ocean_dump: raster %d x %d at %g m from (%g, %g), %d frames, %zu fields\n",
                raster.nx,
                raster.ny,
                raster.spacing[0],
                raster.origin[0],
                raster.origin[1],
                options.frame_count,
                options.fields.size());

    const int window_edge = options.window_edge;
    const std::size_t window_points = std::size_t(std::min(window_edge, raster.nx)) *
                                      std::size_t(std::min(window_edge, raster.ny));
    float* device_outputs[kSurfaceFieldCount] = {};
    std::vector<std::vector<float>> host_windows(options.fields.size());
    for (std::size_t slot = 0; slot < options.fields.size(); ++slot) {
      device_outputs[options.fields[slot]] = resources.allocate(window_points);
      host_windows[slot].resize(window_points);
    }

    std::vector<FrameRecord> frames;
    frames.reserve(options.frame_count);
    for (int frame = 0; frame < options.frame_count; ++frame) {
      frames.push_back(dump_frame(surface,
                                  options,
                                  parameters,
                                  raster,
                                  frame,
                                  device_outputs,
                                  host_windows,
                                  stream));
      const FrameRecord& record = frames.back();
      std::printf("ocean_dump: frame %d t %.4f s: evaluate %.4f s, write %.4f s, folded %llu\n",
                  frame,
                  record.t_s,
                  record.evaluate_s,
                  record.write_s,
                  static_cast<unsigned long long>(record.statistics.folded_count));
    }

    write_text(directory / "meta.json",
               meta_json(command,
                         options,
                         parameters,
                         limits,
                         plan,
                         second_order,
                         surface.low_rank_diagnostics(),
                         raster,
                         create_s,
                         device_bytes_after_create,
                         surface.device_bytes(),
                         std::uint64_t(window_points) * sizeof(float) * options.fields.size(),
                         frames));
    std::printf("ocean_dump: wrote %s\n", (directory / "meta.json").string().c_str());
    return 0;
  }

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> command(argv, argv + argc);
  try {
    return run(command);
  } catch (const UsageError& error) {
    std::fprintf(stderr, "ocean_dump: error: %s\n(see ocean_dump --help)\n", error.message.c_str());
    return 2;
  } catch (const RunError& error) {
    std::fprintf(stderr, "ocean_dump: error: %s\n", error.message.c_str());
    return 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "ocean_dump: error: %s\n", error.what());
    return 1;
  }
}
