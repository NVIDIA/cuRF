// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf-bake-scatterers: bakes an OBJ mesh into a scattering-center table.
 *
 * Loads the OBJ and its materials the way a `meshes` entry does, runs the complex-scene PO
 * and SBR solvers over an az/el grid of look directions on the current CUDA device
 * (CUDA_VISIBLE_DEVICES selects it), and writes one table file. Exit codes: 0 success,
 * 1 bake or I/O failure, 2 usage error.
 */
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <curf_internal/sha256.hpp>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "bake.hpp"
#include "mesh/mesh_materials.hpp"

namespace {
  namespace cs = curf::complex_scene;
  namespace st = curf::scatterer_table;
  using curf::internal::JsonValue;

  constexpr const char* kUsage =
      R"(usage: curf-bake-scatterers --obj FILE --frequency-hz F --max-bandwidth-hz B
                            --step-deg S --output FILE [options]

Bakes a mesh into a scattering-center table for a table-backed mesh target.

Required:
  --obj FILE               Wavefront OBJ in the body frame (m; +x forward, +z up)
  --frequency-hz F         bake frequency (Hz)
  --max-bandwidth-hz B     widest radar bandwidth the table is meant for (Hz)
  --step-deg S             grid step: row height and bin width (deg)
  --output FILE            table to write (replaced atomically)

Materials (as in `meshes.<name>.mesh`; every label PEC without --materials):
  --materials FILE         materials JSON, evaluated at --frequency-hz
  --material-map FILE      usemtl label -> catalog material map

Coverage (body frame; azimuth from +x toward +y, elevation up from the x-y plane):
  --azimuth-min-deg A      start of the azimuth span (default -180)
  --azimuth-span-deg W     azimuth span, (0, 360] (default 360, wraps)
  --elevation-min-deg E    lowest elevation (default -90)
  --elevation-max-deg E    highest elevation (default 90)

Solver and table controls:
  --max-bounces N          1 (PO only) .. 8 (default 5)
  --voxel-size-m D         voxel and PO tile edge (default: pi/4 phase error across each
                           bin and the band; a larger edge bakes with a warning)
  --prune-floor-db DB      drop centers this far below the bin's strongest (default -60)
  --launch-nodes N         SBR launch-grid nodes per look direction (default 4194304)
  --bins-per-batch N       bins discovered and evaluated together (default 16)
  --far-field-m R          radar distance from the mesh centre (default max(1e4, 1000 diagonals))
  --quiet                  no progress on stderr
  --help                   this text
)";

  struct UsageError {
    std::string message;
  };

  double number(std::string_view flag, const std::string& text) {
    char* end = nullptr;
    errno = 0;
    const double value = std::strtod(text.c_str(), &end);
    if (!text.empty() && end == text.c_str() + text.size() && errno == 0 && std::isfinite(value))
      return value;
    throw UsageError{std::string(flag) + " needs a number, not \"" + text + "\""};
  }

  std::size_t count(std::string_view flag, const std::string& text) {
    std::size_t value = 0;
    const char* last = text.data() + text.size();
    const auto [end, status] = std::from_chars(text.data(), last, value);
    if (!text.empty() && status == std::errc() && end == last) return value;
    throw UsageError{std::string(flag) + " needs a non-negative integer, not \"" + text + "\""};
  }

  struct Arguments {
    std::string obj, materials, material_map, output;
    double frequency_hz = 0, max_bandwidth_hz = 0, step_deg = 0;
    double azimuth_min_deg = -180, azimuth_span_deg = 360;
    double elevation_min_deg = -90, elevation_max_deg = 90;
    curf::bake::Options bake;
    bool quiet = false, help = false;
  };

  Arguments parse(int argc, char** argv) {
    Arguments a;
    std::map<std::string_view, std::string> values;
    for (int i = 1; i < argc; ++i) {
      const std::string_view flag = argv[i];
      if (flag == "--help" || flag == "-h") {
        a.help = true;
        return a;
      }
      if (flag == "--quiet") {
        a.quiet = true;
        continue;
      }
      if (!flag.starts_with("--"))
        throw UsageError{"unexpected argument \"" + std::string(flag) + "\""};
      if (i + 1 >= argc) throw UsageError{std::string(flag) + " needs a value"};
      if (values.contains(flag)) throw UsageError{std::string(flag) + " is given twice"};
      values[flag] = argv[++i];
    }

    auto take = [&values](std::string_view flag) -> const std::string* {
      const auto found = values.find(flag);
      return found == values.end() ? nullptr : &found->second;
    };
    auto required = [&take](std::string_view flag) -> const std::string& {
      const std::string* value = take(flag);
      if (value == nullptr) throw UsageError{std::string(flag) + " is required"};
      return *value;
    };

    a.obj = required("--obj");
    a.output = required("--output");
    a.frequency_hz = number("--frequency-hz", required("--frequency-hz"));
    a.max_bandwidth_hz = number("--max-bandwidth-hz", required("--max-bandwidth-hz"));
    a.step_deg = number("--step-deg", required("--step-deg"));
    if (const std::string* v = take("--materials")) a.materials = *v;
    if (const std::string* v = take("--material-map")) a.material_map = *v;
    if (!a.material_map.empty() && a.materials.empty())
      throw UsageError{"--material-map needs --materials"};
    if (const std::string* v = take("--azimuth-min-deg"))
      a.azimuth_min_deg = number("--azimuth-min-deg", *v);
    if (const std::string* v = take("--azimuth-span-deg"))
      a.azimuth_span_deg = number("--azimuth-span-deg", *v);
    if (const std::string* v = take("--elevation-min-deg"))
      a.elevation_min_deg = number("--elevation-min-deg", *v);
    if (const std::string* v = take("--elevation-max-deg"))
      a.elevation_max_deg = number("--elevation-max-deg", *v);
    if (const std::string* v = take("--max-bounces"))
      a.bake.max_bounces = static_cast<int>(count("--max-bounces", *v));
    if (const std::string* v = take("--voxel-size-m"))
      a.bake.voxel_size_m = number("--voxel-size-m", *v);
    if (const std::string* v = take("--prune-floor-db"))
      a.bake.prune_floor_db = number("--prune-floor-db", *v);
    if (const std::string* v = take("--launch-nodes"))
      a.bake.launch_nodes = count("--launch-nodes", *v);
    if (const std::string* v = take("--bins-per-batch"))
      a.bake.bins_per_batch = count("--bins-per-batch", *v);
    if (const std::string* v = take("--far-field-m"))
      a.bake.far_field_distance_m = number("--far-field-m", *v);

    constexpr std::array<std::string_view, 18> kKnown{"--obj",
                                                      "--output",
                                                      "--frequency-hz",
                                                      "--max-bandwidth-hz",
                                                      "--step-deg",
                                                      "--materials",
                                                      "--material-map",
                                                      "--azimuth-min-deg",
                                                      "--azimuth-span-deg",
                                                      "--elevation-min-deg",
                                                      "--elevation-max-deg",
                                                      "--max-bounces",
                                                      "--voxel-size-m",
                                                      "--prune-floor-db",
                                                      "--launch-nodes",
                                                      "--bins-per-batch",
                                                      "--far-field-m",
                                                      "--quiet"};
    for (const auto& [flag, value] : values)
      if (std::ranges::find(kKnown, flag) == kKnown.end())
        throw UsageError{"unknown option " + std::string(flag)};

    if (!(a.step_deg > 0) || a.step_deg > 180) throw UsageError{"--step-deg must be in (0, 180]"};
    if (!(a.azimuth_span_deg > 0) || a.azimuth_span_deg > 360)
      throw UsageError{"--azimuth-span-deg must be in (0, 360]"};
    if (!(a.elevation_min_deg >= -90) || !(a.elevation_max_deg <= 90) ||
        !(a.elevation_min_deg < a.elevation_max_deg))
      throw UsageError{"elevations must satisfy -90 <= min < max <= 90"};
    return a;
  }

  // SHA-256 of a file as lowercase hex; empty when it cannot be read.
  std::string file_sha256(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    curf::internal::Sha256 digest;
    std::array<char, 1 << 16> buffer{};
    while (in.read(buffer.data(), buffer.size()) || in.gcount() > 0)
      digest.add(buffer.data(), static_cast<std::size_t>(in.gcount()));
    char hex[65];
    digest.hex(hex);
    return hex;
  }

  // The text as the contents of a JSON string: quotes, backslashes and control characters
  // escaped; every other byte unchanged.
  std::string json_escaped(std::string_view text) {
    std::string escaped;
    escaped.reserve(text.size());
    for (const char c : text) {
      if (c == '"' || c == '\\') {
        escaped += '\\';
        escaped += c;
      } else if (static_cast<unsigned char>(c) < 0x20) {
        char code[8];
        std::snprintf(code, sizeof code, "\\u%04x", static_cast<unsigned>(c));
        escaped += code;
      } else {
        escaped += c;
      }
    }
    return escaped;
  }

  JsonValue source_record(const std::string& path) {
    JsonValue record = JsonValue::object();
    record.add("file", JsonValue::of_string(std::filesystem::path(path).filename().string()));
    record.add("sha256", JsonValue::of_string(file_sha256(path)));
    return record;
  }
}  // namespace

int main(int argc, char** argv) {
  Arguments arguments;
  try {
    arguments = parse(argc, argv);
  } catch (const UsageError& usage) {
    std::fprintf(stderr, "curf-bake-scatterers: %s\n\n%s", usage.message.c_str(), kUsage);
    return 2;
  }
  if (arguments.help) {
    std::fputs(kUsage, stdout);
    return 0;
  }

  try {
    cs::TriangleMesh mesh;
    const curf::Status loaded = cs::load_obj(arguments.obj, mesh);
    if (!curf::is_ok(loaded)) {
      std::fprintf(stderr, "curf-bake-scatterers: %s: %s\n", arguments.obj.c_str(), loaded.message);
      return 1;
    }
    std::vector<cs::Material> materials;
    std::string reason;
    if (!curf::is_ok(cs::resolve_mesh_materials(mesh,
                                                arguments.materials,
                                                arguments.material_map,
                                                arguments.frequency_hz,
                                                materials,
                                                reason))) {
      std::fprintf(stderr, "curf-bake-scatterers: %s\n", reason.c_str());
      return 1;
    }

    curf::bake::Options& options = arguments.bake;
    options.frequency_hz = arguments.frequency_hz;
    options.max_bandwidth_hz = arguments.max_bandwidth_hz;
    options.grid = st::make_grid(arguments.azimuth_min_deg,
                                 arguments.azimuth_span_deg,
                                 arguments.elevation_min_deg,
                                 arguments.elevation_max_deg,
                                 arguments.step_deg);

    const auto start = std::chrono::steady_clock::now();
    curf::bake::Progress progress;
    if (!arguments.quiet)
      progress = [](std::uint64_t done, std::uint64_t total) {
        std::fprintf(stderr,
                     "\rcurf-bake-scatterers: %llu / %llu bins",
                     static_cast<unsigned long long>(done),
                     static_cast<unsigned long long>(total));
        if (done == total) std::fputc('\n', stderr);
      };
    st::Table table;
    std::string error;
    // Warnings are printed even with --quiet: the table may not be realistic.
    const curf::bake::Warning warning = [](const std::string& message) {
      std::fprintf(stderr, "curf-bake-scatterers: warning: %s\n", message.c_str());
    };
    if (!curf::bake::bake(mesh, materials, options, table, error, progress, warning)) {
      std::fprintf(stderr, "\ncurf-bake-scatterers: %s\n", error.c_str());
      return 1;
    }

    JsonValue sources = JsonValue::object();
    sources.add("obj", source_record(arguments.obj));
    if (!arguments.materials.empty()) sources.add("materials", source_record(arguments.materials));
    if (!arguments.material_map.empty())
      sources.add("material_map", source_record(arguments.material_map));
    JsonValue grid_request = JsonValue::object();
    grid_request.add("step_deg", JsonValue::of_double(arguments.step_deg));
    sources.add("grid_request", std::move(grid_request));
    table.metadata.provenance.add("sources", std::move(sources));

    if (!st::write_table(arguments.output, table, error)) {
      std::fprintf(stderr, "curf-bake-scatterers: %s\n", error.c_str());
      return 1;
    }

    std::uint64_t empty_bins = 0;
    for (std::size_t b = 0; b + 1 < table.bin_offsets.size(); ++b)
      if (table.bin_offsets[b] == table.bin_offsets[b + 1]) ++empty_bins;
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::error_code size_status;
    const std::uintmax_t bytes = std::filesystem::file_size(arguments.output, size_status);
    std::printf(
        "{\"output\":\"%s\",\"bins\":%llu,\"empty_bins\":%llu,\"centers\":%llu,"
        "\"bytes\":%llu,\"seconds\":%.3f}\n",
        json_escaped(arguments.output).c_str(),
        static_cast<unsigned long long>(table.metadata.grid.bin_count()),
        static_cast<unsigned long long>(empty_bins),
        static_cast<unsigned long long>(table.center_count()),
        static_cast<unsigned long long>(size_status ? 0 : bytes),
        seconds);
    return 0;
  } catch (const std::exception& failure) {
    std::fprintf(stderr, "curf-bake-scatterers: %s\n", failure.what());
    return 1;
  }
}
