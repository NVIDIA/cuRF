// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Wavefront OBJ reader and writer for TriangleMesh, and per-triangle normal and area.
// Numbers are parsed with std::from_chars and written with 17 significant digits, so
// a write followed by a read returns every vertex bitwise.

#include "mesh/mesh.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string_view>
#include <utility>

namespace curf::complex_scene {
  namespace {

    // The characters of " \t\r\n\f\v".
    constexpr bool is_whitespace(char character) {
      return character == ' ' || character == '\t' || character == '\r' || character == '\n' ||
             character == '\f' || character == '\v';
    }

    std::string_view trimmed(std::string_view text) {
      std::size_t first = 0;
      std::size_t last = text.size();
      while (first < last && is_whitespace(text[first])) {
        ++first;
      }
      while (last > first && is_whitespace(text[last - 1])) {
        --last;
      }
      return text.substr(first, last - first);
    }

    // The whitespace-separated fields of text, into result (cleared first, so its storage is
    // reused from line to line).
    void tokens(std::string_view text, std::vector<std::string_view>& result) {
      result.clear();
      std::size_t position = 0;
      while (true) {
        while (position < text.size() && is_whitespace(text[position])) {
          ++position;
        }
        if (position == text.size()) {
          return;
        }
        const std::size_t start = position;
        while (position < text.size() && !is_whitespace(text[position])) {
          ++position;
        }
        result.push_back(text.substr(start, position - start));
      }
    }

    // from_chars rejects a leading '+', which OBJ writers sometimes emit.
    bool parse_double(std::string_view token, double& value) {
      if (!token.empty() && token.front() == '+') {
        token.remove_prefix(1);
      }
      const char* end = token.data() + token.size();
      const std::from_chars_result result = std::from_chars(token.data(), end, value);
      return result.ec == std::errc() && result.ptr == end && std::isfinite(value);
    }

    // A face corner "v", "v/vt", "v//vn" or "v/vt/vn"; only v matters. OBJ indices are
    // 1-based, and a negative index counts back from the last vertex read so far.
    bool parse_corner(std::string_view token, std::size_t vertex_count, std::uint32_t& index) {
      const std::string_view vertex_field = token.substr(0, token.find('/'));
      long long value = 0;
      const char* end = vertex_field.data() + vertex_field.size();
      const std::from_chars_result result = std::from_chars(vertex_field.data(), end, value);
      if (result.ec != std::errc() || result.ptr != end || value == 0) {
        return false;
      }
      const long long resolved =
          value > 0 ? value - 1 : static_cast<long long>(vertex_count) + value;
      if (resolved < 0 ||
          resolved > static_cast<long long>(std::numeric_limits<std::uint32_t>::max())) {
        return false;
      }
      index = static_cast<std::uint32_t>(resolved);
      return true;
    }

    std::uint32_t material_id(TriangleMesh& mesh, std::string_view name) {
      for (std::size_t id = 0; id < mesh.material_names.size(); ++id) {
        if (mesh.material_names[id] == name) {
          return static_cast<std::uint32_t>(id);
        }
      }
      mesh.material_names.emplace_back(name);
      return static_cast<std::uint32_t>(mesh.material_names.size() - 1);
    }

    // The splitmix64 finalizer: a well-mixed 64-bit hash of a 64-bit key.
    std::uint64_t mix_bits(std::uint64_t value) {
      value += 0x9e3779b97f4a7c15ULL;
      value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
      value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
      return value ^ (value >> 31);
    }

    Vec3 winding_cross(const TriangleMesh& mesh, std::size_t triangle) {
      const std::array<std::uint32_t, 3>& corners = mesh.triangles[triangle];
      const Vec3& a = mesh.vertices_m[corners[0]];
      return cross(difference(mesh.vertices_m[corners[1]], a),
                   difference(mesh.vertices_m[corners[2]], a));
    }

  }  // namespace

  Status load_obj(const std::string& path, TriangleMesh& mesh) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
      return failure(StatusCode::io_error, "load_obj: cannot open the OBJ file");
    }
    // The whole file at once, then line by line in place.
    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    file.seekg(0, std::ios::beg);
    if (!file || size < 0) {
      return failure(StatusCode::io_error, "load_obj: read error");
    }
    std::string text(static_cast<std::size_t>(size), '\0');
    file.read(text.data(), size);
    if (file.gcount() != size) {
      return failure(StatusCode::io_error, "load_obj: read error");
    }

    TriangleMesh loaded;
    // Faces before any usemtl get a "default" material, created on first use.
    bool has_material = false;
    std::uint32_t current_material = 0;
    std::vector<std::string_view> fields;
    std::vector<std::uint32_t> corners;
    const std::string_view all(text);
    for (std::size_t line_start = 0; line_start < all.size();) {
      const std::size_t line_end = std::min(all.find('\n', line_start), all.size());
      const std::string_view line = all.substr(line_start, line_end - line_start);
      line_start = line_end + 1;
      // '#' starts a comment anywhere on a line.
      const std::string_view record = trimmed(line.substr(0, line.find('#')));
      if (record.empty()) {
        continue;
      }
      tokens(record, fields);
      const std::string_view keyword = fields.front();

      if (keyword == "v") {
        Vec3 vertex{};
        if (fields.size() < 4 || !parse_double(fields[1], vertex[0]) ||
            !parse_double(fields[2], vertex[1]) || !parse_double(fields[3], vertex[2])) {
          return failure(StatusCode::invalid_argument, "load_obj: malformed v record");
        }
        loaded.vertices_m.push_back(vertex);
      } else if (keyword == "f") {
        if (fields.size() < 4) {
          return failure(StatusCode::invalid_argument, "load_obj: a face needs three vertices");
        }
        corners.resize(fields.size() - 1);
        for (std::size_t corner = 0; corner < corners.size(); ++corner) {
          if (!parse_corner(fields[corner + 1], loaded.vertices_m.size(), corners[corner])) {
            return failure(StatusCode::invalid_argument, "load_obj: malformed face index");
          }
        }
        if (!has_material) {
          current_material = material_id(loaded, "default");
          has_material = true;
        }
        // Fan split from the first corner; exact for convex polygons.
        for (std::size_t corner = 1; corner + 1 < corners.size(); ++corner) {
          loaded.triangles.push_back({corners[0], corners[corner], corners[corner + 1]});
          loaded.material_ids.push_back(current_material);
        }
      } else if (keyword == "usemtl") {
        const std::string_view name = trimmed(record.substr(keyword.size()));
        if (name.empty()) {
          return failure(StatusCode::invalid_argument, "load_obj: usemtl without a name");
        }
        current_material = material_id(loaded, name);
        has_material = true;
      }
      // o, g, s, vt, vn, mtllib and other records carry no triangle geometry.
    }

    // A positive index may name a vertex defined later in the file.
    for (const std::array<std::uint32_t, 3>& triangle : loaded.triangles) {
      for (const std::uint32_t index : triangle) {
        if (index >= loaded.vertices_m.size()) {
          return failure(StatusCode::invalid_argument, "load_obj: face index out of range");
        }
      }
    }
    mesh = std::move(loaded);
    return success();
  }

  Status write_obj(const TriangleMesh& mesh, const std::string& path) {
    // Empty material_ids means material 0 for every face; load_obj names a missing
    // material 0 "default", so the file names it the same way.
    std::vector<std::string> names = mesh.material_names;
    if (names.empty() && !mesh.triangles.empty()) {
      names.emplace_back("default");
    }
    if (!mesh.material_ids.empty() && mesh.material_ids.size() != mesh.triangles.size()) {
      return failure(StatusCode::invalid_argument,
                     "write_obj: material_ids must be empty or have one entry per triangle");
    }
    for (const std::string& name : names) {
      if (name.empty() || name.find_first_of("#\r\n") != std::string::npos ||
          name != trimmed(name)) {
        return failure(StatusCode::invalid_argument,
                       "write_obj: a material name must be non-empty, without '#', line "
                       "breaks or surrounding whitespace");
      }
    }
    for (const std::uint32_t id : mesh.material_ids) {
      if (id >= names.size()) {
        return failure(StatusCode::invalid_argument, "write_obj: material id without a name");
      }
    }
    for (const std::array<std::uint32_t, 3>& triangle : mesh.triangles) {
      for (const std::uint32_t index : triangle) {
        if (index >= mesh.vertices_m.size()) {
          return failure(StatusCode::invalid_argument, "write_obj: vertex index out of range");
        }
      }
    }

    std::FILE* file = std::fopen(path.c_str(), "w");
    if (file == nullptr) {
      return failure(StatusCode::io_error, "write_obj: cannot create the OBJ file");
    }
    for (const Vec3& vertex : mesh.vertices_m) {
      std::fprintf(file, "v %.17g %.17g %.17g\n", vertex[0], vertex[1], vertex[2]);
    }
    // Every name is declared up front, in id order, so load_obj assigns the same ids,
    // also to names that no face uses and to the names of a mesh without triangles.
    for (const std::string& name : names) {
      std::fprintf(file, "usemtl %s\n", name.c_str());
    }
    std::uint32_t current_material =
        names.empty() ? 0 : static_cast<std::uint32_t>(names.size() - 1);
    for (std::size_t triangle = 0; triangle < mesh.triangles.size(); ++triangle) {
      const std::uint32_t id = mesh.material_ids.empty() ? 0 : mesh.material_ids[triangle];
      if (id != current_material) {
        current_material = id;
        std::fprintf(file, "usemtl %s\n", names[current_material].c_str());
      }
      const std::array<std::uint32_t, 3>& corners = mesh.triangles[triangle];
      std::fprintf(file, "f %u %u %u\n", corners[0] + 1, corners[1] + 1, corners[2] + 1);
    }
    const bool write_failed = std::ferror(file) != 0;
    const bool close_failed = std::fclose(file) != 0;
    if (write_failed || close_failed) {
      return failure(StatusCode::io_error, "write_obj: write error");
    }
    return success();
  }

  Vec3 triangle_normal(const TriangleMesh& mesh, std::size_t triangle) {
    const Vec3 normal = winding_cross(mesh, triangle);
    const double length = norm(normal);
    if (!(length > 0.0)) {
      return {0.0, 0.0, 0.0};
    }
    return scaled(normal, 1.0 / length);
  }

  double triangle_area_m2(const TriangleMesh& mesh, std::size_t triangle) {
    return 0.5 * norm(winding_cross(mesh, triangle));
  }

  std::size_t open_edge_count(const TriangleMesh& mesh) {
    // Weld: vertices with equal coordinates (compared as numbers, so -0 equals +0) share one
    // dense id, numbered in order of first appearance. An open-addressing table keyed on the
    // coordinates' bits, -0 read as +0, holds each id's first vertex.
    const std::size_t vertex_count = mesh.vertices_m.size();
    std::size_t capacity = 16;
    while (capacity < 2 * vertex_count) capacity *= 2;
    constexpr std::uint32_t kEmpty = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> first_vertex(capacity, kEmpty);
    std::vector<std::uint32_t> welded(vertex_count);
    std::uint32_t distinct = 0;
    for (std::size_t vertex = 0; vertex < vertex_count; ++vertex) {
      const Vec3& position = mesh.vertices_m[vertex];
      std::uint64_t hash = 0;
      for (const double coordinate : position) {
        const double positive_zero = coordinate == 0.0 ? 0.0 : coordinate;
        std::uint64_t bits = 0;
        std::memcpy(&bits, &positive_zero, sizeof(bits));
        hash = mix_bits(hash ^ bits);
      }
      for (std::size_t slot = hash & (capacity - 1);; slot = (slot + 1) & (capacity - 1)) {
        const std::uint32_t other = first_vertex[slot];
        if (other == kEmpty) {
          first_vertex[slot] = static_cast<std::uint32_t>(vertex);
          welded[vertex] = distinct++;
          break;
        }
        if (mesh.vertices_m[other] == position) {
          welded[vertex] = welded[other];
          break;
        }
      }
    }
    first_vertex = {};

    // Edges by their welded ends, grouped by the lower end (a counting sort); within a group
    // the higher ends are sorted, and an edge is open when its pair occurs once. A degenerate
    // triangle (two corners welded together) bounds no area: its edges would otherwise pair
    // with an open edge and hide it.
    const auto corners = [&](const std::array<std::uint32_t, 3>& triangle,
                             std::array<std::uint32_t, 3>& out) {
      for (int corner = 0; corner < 3; ++corner) out[corner] = welded[triangle[corner]];
      return out[0] != out[1] && out[1] != out[2] && out[2] != out[0];
    };
    std::vector<std::size_t> group_start(std::size_t{distinct} + 1, 0);
    std::array<std::uint32_t, 3> ends{};
    for (const std::array<std::uint32_t, 3>& triangle : mesh.triangles) {
      if (!corners(triangle, ends)) continue;
      for (int corner = 0; corner < 3; ++corner)
        ++group_start[std::size_t{std::min(ends[corner], ends[(corner + 1) % 3])} + 1];
    }
    for (std::size_t group = 0; group < distinct; ++group)
      group_start[group + 1] += group_start[group];
    std::vector<std::uint32_t> higher(group_start.back());
    std::vector<std::size_t> filled(group_start.begin(), group_start.end() - 1);
    for (const std::array<std::uint32_t, 3>& triangle : mesh.triangles) {
      if (!corners(triangle, ends)) continue;
      for (int corner = 0; corner < 3; ++corner) {
        const std::uint32_t first = ends[corner];
        const std::uint32_t second = ends[(corner + 1) % 3];
        higher[filled[std::min(first, second)]++] = std::max(first, second);
      }
    }
    filled = {};
    std::size_t open = 0;
    for (std::size_t group = 0; group < distinct; ++group) {
      const auto begin = higher.begin() + static_cast<std::ptrdiff_t>(group_start[group]);
      const auto end = higher.begin() + static_cast<std::ptrdiff_t>(group_start[group + 1]);
      std::sort(begin, end);
      for (auto run = begin; run != end;) {
        const auto next =
            std::find_if(run, end, [&](std::uint32_t value) { return value != *run; });
        open += next - run == 1 ? 1 : 0;
        run = next;
      }
    }
    return open;
  }

  MeshBounds mesh_bounds(const TriangleMesh& mesh) {
    MeshBounds bounds;
    if (mesh.vertices_m.empty()) return bounds;
    bounds.lowest_m = mesh.vertices_m.front();
    bounds.highest_m = mesh.vertices_m.front();
    for (const Vec3& vertex_m : mesh.vertices_m)
      for (int axis = 0; axis < 3; ++axis) {
        bounds.lowest_m[axis] = std::min(bounds.lowest_m[axis], vertex_m[axis]);
        bounds.highest_m[axis] = std::max(bounds.highest_m[axis], vertex_m[axis]);
      }
    return bounds;
  }

}  // namespace curf::complex_scene
