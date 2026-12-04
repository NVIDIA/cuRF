// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Configures isotropic, analytic, polarized and table antennas.
 *
 * Constructors read the authored pattern into an AntennaProfile. The profile
 * stores the voltage peak sqrt(power_gain); the field kernel applies it. A
 * table antenna also uploads its sampled H/V field grid at prepare. The grid
 * is authored inline or read from a curf.antenna_table JSON file.
 */
#include "radio/antenna.hpp"

#include <algorithm>
#include <curf/simulator/config/schema.hpp>
#include <fstream>
#include <iterator>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>

namespace curf::scene::detail {
  namespace {
    // Read the optional pattern-to-body rotation as a unit quaternion [w,x,y,z].
    void read_mounting(const Params& params, AntennaProfile& profile) {
      const std::array<double, 4> mounting = quaternion(find(params, "pattern_to_body"));
      double norm = 0;
      for (const double value : mounting) norm += value * value;

      const double inverse_norm = 1 / std::sqrt(norm);
      for (std::size_t i = 0; i < 4; ++i) profile.pattern_to_body[i] = mounting[i] * inverse_norm;
      const double(&mount)[4] = profile.pattern_to_body;
      profile.mounted = mount[0] != 1 || mount[1] != 0 || mount[2] != 0 || mount[3] != 0;
    }

    // Read one authored [real, imag] field value, bounded so f32 stays finite.
    c64 read_field(const Params& value) {
      const ParamList pair = list(value, 2, 2);
      const double real_part = number(pair.data[0]);
      const double imag_part = number(pair.data[1]);
      require(std::abs(real_part) <= 1e6 && std::abs(imag_part) <= 1e6,
              "table antenna field exceeds the finite component bound");
      return c64{static_cast<float>(real_part), static_cast<float>(imag_part)};
    }

    // Read the analytic pattern family and its two shape parameters. Gaussian
    // uses -3 dB beamwidths, sinc uses first-null angles and cos^n uses
    // exponents; az and el hold whichever pair the family needs.
    void read_family(const Params& params, bool polarized, AntennaProfile& profile) {
      const ParamString family = text(get(params, "family"));
      if (equal(family, "gaussian") || equal(family, "sinc")) {
        const bool gaussian = equal(family, "gaussian");
        const double azimuth_width =
            number(get(params, gaussian ? "az_beamwidth_rad" : "az_null_rad"));
        const double elevation_width =
            number(get(params, gaussian ? "el_beamwidth_rad" : "el_null_rad"));
        require(azimuth_width > 0 && elevation_width > 0 && std::isfinite(kPi / azimuth_width) &&
                    std::isfinite(kPi / elevation_width),
                "analytic antenna widths or derived ratios are invalid");

        profile.family = gaussian ? AntennaFamily::gaussian : AntennaFamily::sinc;
        profile.az = azimuth_width;
        profile.el = elevation_width;
        return;
      }

      // A polarized antenna may also be isotropic; it keeps the default family.
      if (polarized && equal(family, "isotropic")) return;

      require(equal(family, "cos_n"), "unknown analytic antenna family");
      profile.family = AntennaFamily::cos_n;
      profile.az = number(get(params, "az_exponent"));
      profile.el = number(get(params, "el_exponent"));
      require(profile.az >= 0 && profile.el >= 0, "analytic voltage exponents are negative");
    }

    // Read the transmit/receive polarization as a unit Jones vector stored as
    // [H real, H imag, V real, V imag]. The default vector is H.
    void read_polarization(const Params& params, AntennaProfile& profile) {
      const Params& polarization = get(params, "polarization");
      const ParamString kind = text(get(polarization, "kind"));
      double(&jones)[4] = profile.jones;

      if (equal(kind, "H")) return;

      if (equal(kind, "V")) {
        jones[0] = 0;
        jones[2] = 1;
        return;
      }

      if (equal(kind, "RHC") || equal(kind, "LHC")) {
        jones[0] = 1 / std::numbers::sqrt2;
        // IEEE Std 145 under exp(+j omega t) on the (H, V, d) pattern basis: RHC turns from
        // H toward +V, a right-hand rotation about the outgoing direction d.
        jones[3] = equal(kind, "RHC") ? -jones[0] : jones[0];
        return;
      }

      if (equal(kind, "slant")) {
        const double angle = number(get(polarization, "angle_rad"));
        jones[0] = std::cos(angle);
        jones[2] = std::sin(angle);
        return;
      }

      require(equal(kind, "explicit"), "unknown antenna polarization");
      const ParamList components = list(get(polarization, "jones"), 2, 2);
      double largest = 0;
      for (std::size_t component = 0; component < 2; ++component) {
        const ParamList pair = list(components.data[component], 2, 2);
        for (std::size_t part = 0; part < 2; ++part) {
          double& value = jones[2 * component + part];
          value = number(pair.data[part]);
          largest = std::max(largest, std::abs(value));
        }
      }
      require(largest > 0, "explicit antenna Jones vector is zero");

      // Scale by the largest component before squaring so the norm cannot overflow.
      double scaled_norm = 0;
      for (double& value : jones) {
        value /= largest;
        scaled_norm += value * value;
      }
      const double length = std::sqrt(scaled_norm);
      for (double& value : jones) value /= length;
    }

    constexpr const char* kTableKeys[] = {"azimuth_rad", "elevation_rad", "field_h", "field_v"};
    constexpr const char* kTableCountKeys[] = {"azimuth_count", "elevation_count"};
    constexpr const char* kTableAxisMessage =
        "table antenna axis must increase within its angular bounds";
    constexpr const char* kTableFieldMessage =
        "table antenna field exceeds the finite component bound";

    // Whether the nodes of one table axis increase strictly within +-limit.
    bool axis_valid(std::span<const double> nodes, double limit) noexcept {
      for (std::size_t i = 0; i < nodes.size(); ++i)
        if (!(nodes[i] >= -limit && nodes[i] <= limit && (i == 0 || nodes[i] > nodes[i - 1])))
          return false;
      return true;
    }

    struct DocumentDeleter {
      void operator()(config::Document* document) const noexcept {
        config::destroy_document(document);
      }
    };
    using DocumentPointer = std::unique_ptr<config::Document, DocumentDeleter>;

    // Parse the curf.antenna_table version 1 JSON file at `path`. The caller
    // reads the axes and fields from the root object and checks their values.
    DocumentPointer read_table_file(const std::string& path) {
      std::ifstream file(path, std::ios::binary);
      require(file.good(), "table antenna table_path cannot be read");
      const std::string source{std::istreambuf_iterator<char>(file),
                               std::istreambuf_iterator<char>()};
      require(!file.bad(), "table antenna table_path cannot be read");

      // A measured pattern is larger than a configuration: up to 256 MiB of JSON.
      config::Limits limits;
      limits.max_input_bytes = std::size_t{1} << 28;
      limits.max_nodes = std::size_t{1} << 24;
      limits.max_output_bytes = std::size_t{1} << 30;
      config::Document* parsed = nullptr;
      config::Error error{};
      const Status status =
          config::parse_yaml_tree({source.data(), source.size()}, parsed, error, limits);
      require(is_ok(status), "table antenna file at table_path is not valid JSON");
      DocumentPointer document(parsed);

      const Params& root = config::params(*document);
      require(root.kind == ParamKind::object, "table antenna file must hold a JSON object");
      const Params* format = find(root, "format");
      require(format != nullptr && format->kind == ParamKind::string &&
                  equal(format->value.string, "curf.antenna_table"),
              "table antenna file format must be curf.antenna_table");
      const Params* version = find(root, "version");
      require(
          version != nullptr && version->kind == ParamKind::integer && version->value.integer == 1,
          "table antenna file version must be 1");
      for (const char* key : kTableKeys)
        require(find(root, key) != nullptr,
                "table antenna file needs azimuth_rad, elevation_rad, field_h and field_v");
      return document;
    }

    // The settings every table form shares: coordinate system, field unit, phase
    // center and the constant field outside the grid.
    void read_table_settings(const Params& params, AntennaProfile& profile) {
      require(equal(text(get(params, "coordinate_system")), "az_el") &&
                  equal(text(get(params, "field_unit")), "sqrt_gain"),
              "table antenna coordinates or field units differ");
      for (const double value : vector3(get(params, "phase_center_body_m")))
        require(value == 0, "table antenna phase center must be coincident");
      const Params& outside = get(params, "outside");
      require(equal(text(get(outside, "kind")), "constant"), "table antenna outside mode differs");
      profile.outside[0] = read_field(get(outside, "h"));
      profile.outside[1] = read_field(get(outside, "v"));
    }

    // Read a measured az/el table of complex H and V field values. `grid` holds
    // the axes and fields: the model parameters, or the root of a table file.
    // Axes must increase strictly; values outside the grid use the authored
    // constant.
    void read_table(const Params& params,
                    const Params& grid,
                    AntennaProfile& profile,
                    std::vector<double>& axes,
                    std::vector<c64>& field) {
      const ParamList azimuth = list(get(grid, "azimuth_rad"), 2, kMaximumAntennaAxis);
      const ParamList elevation = list(get(grid, "elevation_rad"), 2, kMaximumAntennaAxis);
      profile.azimuth_count = static_cast<std::int32_t>(azimuth.size);
      profile.elevation_count = static_cast<std::int32_t>(elevation.size);

      // Azimuth nodes, then elevation nodes.
      axes.resize(azimuth.size + elevation.size);
      for (std::size_t axis = 0; axis < 2; ++axis) {
        const ParamList values = axis == 0 ? azimuth : elevation;
        double* stored = axes.data() + (axis == 0 ? 0 : azimuth.size);
        for (std::size_t i = 0; i < values.size; ++i) stored[i] = number(values.data[i]);
        require(axis_valid({stored, values.size}, axis == 0 ? kPi : kPi / 2), kTableAxisMessage);
      }

      // The H grid, then the V grid; rows are elevation, columns azimuth.
      const std::size_t nodes = azimuth.size * elevation.size;
      field.resize(2 * nodes);
      for (std::size_t polarization = 0; polarization < 2; ++polarization) {
        const ParamList rows = list(get(grid, polarization == 0 ? "field_h" : "field_v"),
                                    elevation.size,
                                    elevation.size);
        for (std::size_t row = 0; row < rows.size; ++row) {
          const ParamList values = list(rows.data[row], azimuth.size, azimuth.size);
          for (std::size_t column = 0; column < values.size; ++column)
            field[polarization * nodes + row * azimuth.size + column] =
                read_field(values.data[column]);
        }
      }

      read_table_settings(params, profile);
    }
  }  // namespace

  Antenna::Antenna(const Params& params, bool analytic, bool polarized, bool table)
      : gain_(real(params, "power_gain", 1)),
        table_type_(table),
        analytic_type_(analytic),
        polarized_type_(polarized) {
    require(gain_ >= 0, "antenna gain is negative");
    profile_.peak = std::sqrt(gain_);
    profile_.polarized = polarized || table;

    if (table_type_) {
      require(gain_ <= 1e12, "table antenna gain exceeds the finite bound");
      reference_frequency_hz_ = number(get(params, "reference_frequency_hz"));
      require(reference_frequency_hz_ >= 1 && reference_frequency_hz_ <= 1e12,
              "table antenna reference frequency exceeds the finite bounds");
      // The grid is inline, in a file, or loaded later for authored node counts
      // (IAntennaTable); never split between two of them.
      const bool counts = find(params, kTableCountKeys[0]) != nullptr ||
                          find(params, kTableCountKeys[1]) != nullptr;
      if (counts) {
        require(find(params, "table_path") == nullptr,
                "table antenna azimuth_count and elevation_count exclude table_path");
        for (const char* key : kTableKeys)
          require(find(params, key) == nullptr,
                  "table antenna azimuth_count and elevation_count exclude inline "
                  "azimuth_rad, elevation_rad, field_h and field_v");
        const std::int64_t azimuth = integer(get(params, kTableCountKeys[0]));
        const std::int64_t elevation = integer(get(params, kTableCountKeys[1]));
        const auto maximum = static_cast<std::int64_t>(kMaximumAntennaAxis);
        require(azimuth >= 2 && azimuth <= maximum && elevation >= 2 && elevation <= maximum,
                "table antenna node counts must be 2 to 4096");
        profile_.azimuth_count = static_cast<std::int32_t>(azimuth);
        profile_.elevation_count = static_cast<std::int32_t>(elevation);
        const auto columns = static_cast<std::size_t>(azimuth);
        const auto rows = static_cast<std::size_t>(elevation);
        table_axes_.resize(columns + rows);
        table_field_.resize(2 * columns * rows);
        table_counts_ = true;
        read_table_settings(params, profile_);
      } else if (const Params* path = find(params, "table_path")) {
        for (const char* key : kTableKeys)
          require(find(params, key) == nullptr,
                  "table antenna table_path excludes inline azimuth_rad, elevation_rad, "
                  "field_h and field_v");
        const ParamString name = text(*path);
        table_path_.assign(name.data, name.size);
        table_file_ = true;
        const DocumentPointer document = read_table_file(table_path_);
        read_table(params, config::params(*document), profile_, table_axes_, table_field_);
      } else {
        for (const char* key : kTableKeys)
          require(find(params, key) != nullptr,
                  "table antenna needs table_path or inline azimuth_rad, elevation_rad, "
                  "field_h and field_v");
        read_table(params, params, profile_, table_axes_, table_field_);
      }
      table_loaded_ = !table_counts_;
      read_mounting(params, profile_);
      return;
    }

    if (!analytic && !polarized) return;  // Isotropic: only the gain applies.

    const auto peak = static_cast<float>(profile_.peak);
    require(std::isfinite(peak) && (gain_ == 0 || peak > 0),
            "analytic antenna peak is not representable in f32");
    read_family(params, polarized, profile_);
    read_mounting(params, profile_);
    if (polarized) read_polarization(params, profile_);
  }

  ModelInfo Antenna::info() const noexcept {
    if (table_type_) return model_info("curf.simulation.antenna.table", "IAntennaPattern");
    if (profile_.polarized)
      return model_info("curf.simulation.antenna.polarized", "IAntennaPattern");
    return model_info(profile_.family != AntennaFamily::isotropic
                          ? "curf.simulation.antenna.analytic"
                          : "curf.simulation.antenna.isotropic",
                      "IAntennaPattern");
  }

  // Jones and table patterns carry V. A mounting that tilts a scalar pattern's
  // H axis out of the body's horizontal plane also gives a cross-polar V
  // component. No built-in pattern depends on frequency or beam.
  std::uint32_t Antenna::capabilities() const noexcept {
    const double(&mount)[4] = profile_.pattern_to_body;
    const bool tilted = profile_.mounted && (mount[1] != 0 || mount[2] != 0);
    return profile_.polarized || tilted ? kAntennaPolarized : 0u;
  }

  // Scalar and analytic antennas only validate the run context. A table
  // antenna copies its grid into runtime persistent device storage.
  Status Antenna::prepare(const RunContext& run) noexcept {
    if (!table_type_) return prepare_once(prepared_, run);
    if (prepared_) return invalid("table antenna is already prepared");
    if (!table_loaded_) return invalid("table antenna grid was not loaded");

    Status status = check_run_context(run);
    TensorView persistent{};
    if (is_ok(status)) status = prepare_model_persistent(run, *this, persistent);
    if (!is_ok(status)) return status;
    const std::size_t axes_bytes = table_axes_.size() * sizeof(double);
    const std::size_t field_bytes = table_field_.size() * sizeof(c64);
    if (table_axes_.empty() || persistent.dtype != DType::u8 || persistent.device != Device::cuda ||
        persistent.device_id != run.device || persistent.rank != 1 ||
        persistent.shape[0] != static_cast<std::int64_t>(axes_bytes + field_bytes))
      return invalid("table antenna persistent storage differs");

    // The axes come first so the f64 nodes keep the allocation's alignment.
    status = validate_dense_view(persistent);
    auto* const device_axes = static_cast<std::byte*>(persistent.data);
    auto* const device_field = device_axes + axes_bytes;
    Stream stream;
    if (is_ok(status)) status = prepare_stream(run, stream);
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_axes,
                                           table_axes_.data(),
                                           axes_bytes,
                                           cudaMemcpyHostToDevice,
                                           stream.handle()));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(device_field,
                                           table_field_.data(),
                                           field_bytes,
                                           cudaMemcpyHostToDevice,
                                           stream.handle()));
    if (is_ok(status)) {
      profile_.table_axes = reinterpret_cast<const double*>(device_axes);
      profile_.table_field = reinterpret_cast<const c64*>(device_field);
      prepared_ = true;
    }
    return status;
  }

  // A table needs persistent device bytes for its axes and grids, sized from
  // the authored node counts, and no per-call scratch.
  WorkspaceRequirements Antenna::workspace_requirements(
      std::int32_t /*pulses_per_block*/) const noexcept {
    const std::size_t table_bytes =
        antenna_table_bytes(static_cast<std::size_t>(profile_.azimuth_count),
                            static_cast<std::size_t>(profile_.elevation_count));
    return {0, 0, table_type_ ? table_bytes : 0, ScratchPolicy::shared_serialized};
  }
}  // namespace curf::scene::detail

namespace curf::scene::detail {
  // Check the whole grid before storing any of it, so a refusal changes nothing.
  Status Antenna::load_table(const AntennaTableGrid& grid) noexcept {
    if (!table_counts_) return invalid("antenna takes no table grid");
    if (prepared_) return invalid("table antenna is already prepared");
    const auto columns = static_cast<std::size_t>(profile_.azimuth_count);
    const auto rows = static_cast<std::size_t>(profile_.elevation_count);
    const std::size_t nodes = columns * rows;
    if (grid.azimuth_rad.size() != columns || grid.elevation_rad.size() != rows ||
        grid.field_h.size() != nodes || grid.field_v.size() != nodes || !grid.azimuth_rad.data() ||
        !grid.elevation_rad.data() || !grid.field_h.data() || !grid.field_v.data())
      return invalid("table antenna grid differs from its node counts");
    if (!axis_valid(grid.azimuth_rad, kPi) || !axis_valid(grid.elevation_rad, kPi / 2))
      return invalid(kTableAxisMessage);
    for (const std::span<const std::array<double, 2>> field : {grid.field_h, grid.field_v})
      for (const std::array<double, 2>& value : field)
        for (const double component : value)
          if (!(std::abs(component) <= 1e6)) return invalid(kTableFieldMessage);

    std::copy(grid.azimuth_rad.begin(), grid.azimuth_rad.end(), table_axes_.begin());
    std::copy(grid.elevation_rad.begin(),
              grid.elevation_rad.end(),
              table_axes_.begin() + static_cast<std::ptrdiff_t>(columns));
    for (std::size_t polarization = 0; polarization < 2; ++polarization) {
      const std::span<const std::array<double, 2>> field =
          polarization == 0 ? grid.field_h : grid.field_v;
      for (std::size_t node = 0; node < nodes; ++node)
        table_field_[polarization * nodes + node] =
            c64{static_cast<float>(field[node][0]), static_cast<float>(field[node][1])};
    }
    table_loaded_ = true;
    return success();
  }

  Status Antenna::field(const TensorView& directions,
                        const TensorView& frequency,
                        const TensorView& beam,
                        TensorView out,
                        const ExecCtx& ctx) const noexcept {
    if (!prepared_) return invalid("antenna is not prepared");
    return antenna_field(profile_, directions, frequency, beam, out, ctx);
  }
}  // namespace curf::scene::detail

namespace curf::scene::detail {
  bool Antenna::same_but_mounting(const Antenna& other) const noexcept {
    const AntennaProfile &a = profile_, &b = other.profile_;
    const auto same_field = [](c64 x, c64 y) { return x == y; };
    return gain_ == other.gain_ && a.family == b.family && a.peak == b.peak && a.az == b.az &&
           a.el == b.el && a.polarized == b.polarized &&
           std::equal(std::begin(a.jones), std::end(a.jones), std::begin(b.jones)) &&
           same_field(a.outside[0], b.outside[0]) && same_field(a.outside[1], b.outside[1]);
  }

  bool Antenna::same_inline_grid(const Params& params) const {
    const ParamList azimuth = list(get(params, "azimuth_rad"), 2, kMaximumAntennaAxis);
    const ParamList elevation = list(get(params, "elevation_rad"), 2, kMaximumAntennaAxis);
    if (azimuth.size != static_cast<std::size_t>(profile_.azimuth_count) ||
        elevation.size != static_cast<std::size_t>(profile_.elevation_count))
      return false;
    for (std::size_t i = 0; i < azimuth.size; ++i)
      if (!(number(azimuth.data[i]) == table_axes_[i])) return false;
    for (std::size_t i = 0; i < elevation.size; ++i)
      if (!(number(elevation.data[i]) == table_axes_[azimuth.size + i])) return false;
    const std::size_t nodes = azimuth.size * elevation.size;
    for (std::size_t polarization = 0; polarization < 2; ++polarization) {
      const ParamList rows = list(get(params, polarization == 0 ? "field_h" : "field_v"),
                                  elevation.size,
                                  elevation.size);
      for (std::size_t row = 0; row < rows.size; ++row) {
        const ParamList values = list(rows.data[row], azimuth.size, azimuth.size);
        for (std::size_t column = 0; column < values.size; ++column)
          if (!(read_field(values.data[column]) ==
                table_field_[polarization * nodes + row * azimuth.size + column]))
            return false;
      }
    }
    return true;
  }

  // The constructor's checks of a table, in the same order, without building the grid: the
  // node counts and the table_path string are compared with this antenna's, an inline grid
  // value by value with the stored one.
  bool Antenna::same_table_but_mounting(const Params& params, AntennaProfile& mounted) const {
    const double gain = real(params, "power_gain", 1);
    require(gain >= 0, "antenna gain is negative");
    require(gain <= 1e12, "table antenna gain exceeds the finite bound");
    const double reference = number(get(params, "reference_frequency_hz"));
    require(reference >= 1 && reference <= 1e12,
            "table antenna reference frequency exceeds the finite bounds");
    bool same_grid = false;
    const bool counts =
        find(params, kTableCountKeys[0]) != nullptr || find(params, kTableCountKeys[1]) != nullptr;
    if (counts) {
      require(find(params, "table_path") == nullptr,
              "table antenna azimuth_count and elevation_count exclude table_path");
      for (const char* key : kTableKeys)
        require(find(params, key) == nullptr,
                "table antenna azimuth_count and elevation_count exclude inline "
                "azimuth_rad, elevation_rad, field_h and field_v");
      const std::int64_t azimuth = integer(get(params, kTableCountKeys[0]));
      const std::int64_t elevation = integer(get(params, kTableCountKeys[1]));
      const auto maximum = static_cast<std::int64_t>(kMaximumAntennaAxis);
      require(azimuth >= 2 && azimuth <= maximum && elevation >= 2 && elevation <= maximum,
              "table antenna node counts must be 2 to 4096");
      same_grid = table_counts_ && azimuth == profile_.azimuth_count &&
                  elevation == profile_.elevation_count;
    } else if (const Params* path = find(params, "table_path")) {
      for (const char* key : kTableKeys)
        require(find(params, key) == nullptr,
                "table antenna table_path excludes inline azimuth_rad, elevation_rad, "
                "field_h and field_v");
      const ParamString name = text(*path);
      same_grid = table_file_ && std::string_view(name.data, name.size) == table_path_;
    } else {
      for (const char* key : kTableKeys)
        require(find(params, key) != nullptr,
                "table antenna needs table_path or inline azimuth_rad, elevation_rad, "
                "field_h and field_v");
      same_grid = !table_counts_ && !table_file_ && same_inline_grid(params);
    }
    AntennaProfile candidate{};
    read_table_settings(params, candidate);
    read_mounting(params, candidate);
    if (!(same_grid && gain == gain_ && reference == reference_frequency_hz_ &&
          candidate.outside[0] == profile_.outside[0] &&
          candidate.outside[1] == profile_.outside[1]))
      return false;
    mounted = profile_;
    std::copy(std::begin(candidate.pattern_to_body),
              std::end(candidate.pattern_to_body),
              std::begin(mounted.pattern_to_body));
    mounted.mounted = candidate.mounted;
    return true;
  }

  // A scalar or analytic candidate is constructed on the host, as the factory would construct
  // it (it holds no table), and compared with this antenna; a table is compared in place.
  Status Antenna::mounted_profile(const Params& params, AntennaProfile& out) const noexcept {
    return guarded_setup([&]() -> Status {
      AntennaProfile mounted = profile_;
      bool same = false;
      if (table_type_) {
        same = same_table_but_mounting(params, mounted);
      } else {
        const Antenna candidate(params, analytic_type_, polarized_type_, false);
        same = same_but_mounting(candidate);
        std::copy(std::begin(candidate.profile_.pattern_to_body),
                  std::end(candidate.profile_.pattern_to_body),
                  std::begin(mounted.pattern_to_body));
        mounted.mounted = candidate.profile_.mounted;
      }
      if (!same)
        return unsupported("antenna parameters other than pattern_to_body change by a rebuild");
      out = mounted;
      return success();
    });
  }

  Status Antenna::check_params(const Params& params) const noexcept {
    AntennaProfile mounted{};
    return mounted_profile(params, mounted);
  }

  // Only the mounting changes (check_params refuses everything else), read as the
  // constructor reads it. The field kernel takes the profile by value at each call. Nothing
  // here allocates for a table, so a restore to the previous parameters cannot fail.
  Status Antenna::replace_params(const Params& params) noexcept {
    AntennaProfile mounted{};
    const Status status = mounted_profile(params, mounted);
    if (!is_ok(status)) return status;
    profile_ = mounted;
    ++revision_;
    return success();
  }
}  // namespace curf::scene::detail
