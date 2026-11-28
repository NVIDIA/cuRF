// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host-only helpers of the Kelvin checks (no CUDA, no plug-ins), shared by the GPU checks and
// wake.kelvin.reference: closed triangulated Wigley meshes, an OBJ reader and a CSV reader.

#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "kelvin_reference.hpp"

namespace wake_kelvin {

  inline constexpr double kInfinityHost = std::numeric_limits<double>::infinity();

  // ---- Meshes ----

  struct MeshData {
    std::vector<double> vertices;          // x, y, z rows, body frame, waterline z = 0
    std::vector<std::uint32_t> triangles;  // three indices per row
    std::int64_t open_edges() const {
      std::map<std::pair<std::uint32_t, std::uint32_t>, int> uses;
      for (std::size_t t = 0; t + 2 < triangles.size(); t += 3)
        for (int e = 0; e < 3; ++e) {
          std::uint32_t a = triangles[t + e], b = triangles[t + (e + 1) % 3];
          if (a > b) std::swap(a, b);
          ++uses[{a, b}];
        }
      std::int64_t open = 0;
      for (const auto& [edge, count] : uses) open += count == 1 ? 1 : 0;
      return open;
    }
  };

  // A closed triangulated Wigley hull: nx stations, nz underwater levels, vertical sides above
  // the waterline to the freeboard, a flat deck and, for a truncated hull, a flat transom.
  // Port and starboard share the centerplane vertices (keel, stem, pointed ends).
  inline MeshData wigley_mesh(const Wigley& hull, int nx, int nz, double freeboard_m) {
    MeshData mesh;
    const int levels = nz + 2;  // z_0 = -T ... z_nz = 0, z_{nz+1} = freeboard
    std::vector<std::int64_t> index(static_cast<std::size_t>(2 * (nx + 1) * levels), -1);
    const auto x_of = [&](int i) { return hull.x_aft + (hull.x_fore - hull.x_aft) * i / nx; };
    const auto z_of = [&](int j) { return j <= nz ? -hull.T + hull.T * j / nz : freeboard_m; };
    const auto y_of = [&](int i, int j) {
      return hull.half_breadth(x_of(i), std::min(0.0, z_of(j)));
    };
    const auto vertex = [&](int i, int j, int side) -> std::uint32_t {
      const double y = y_of(i, j);
      const int s = y > 0.0 ? side : 0;
      std::int64_t& slot =
          index[static_cast<std::size_t>(((s == 1 ? 1 : 0) * (nx + 1) + i) * levels + j)];
      if (s == 0) {
        std::int64_t& shared = index[static_cast<std::size_t>(i * levels + j)];
        if (shared < 0) {
          shared = static_cast<std::int64_t>(mesh.vertices.size() / 3);
          mesh.vertices.insert(mesh.vertices.end(), {x_of(i), 0.0, z_of(j)});
        }
        return static_cast<std::uint32_t>(shared);
      }
      if (slot < 0) {
        slot = static_cast<std::int64_t>(mesh.vertices.size() / 3);
        mesh.vertices.insert(mesh.vertices.end(), {x_of(i), s * y, z_of(j)});
      }
      return static_cast<std::uint32_t>(slot);
    };
    // Port vertices use slot (1, i, j), starboard (0, i, j) unless shared; shared ones use (0, i,
    // j) too, so starboard side vertices get their own slot range below.
    std::vector<std::int64_t> starboard(static_cast<std::size_t>((nx + 1) * levels), -1);
    const auto starboard_vertex = [&](int i, int j) -> std::uint32_t {
      if (y_of(i, j) <= 0.0) return vertex(i, j, 0);
      std::int64_t& slot = starboard[static_cast<std::size_t>(i * levels + j)];
      if (slot < 0) {
        slot = static_cast<std::int64_t>(mesh.vertices.size() / 3);
        mesh.vertices.insert(mesh.vertices.end(), {x_of(i), -y_of(i, j), z_of(j)});
      }
      return static_cast<std::uint32_t>(slot);
    };
    const auto port_vertex = [&](int i, int j) { return vertex(i, j, 1); };
    const auto add = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c, bool centerplane) {
      if (a == b || b == c || a == c || centerplane) return;
      mesh.triangles.insert(mesh.triangles.end(), {a, b, c});
    };
    const auto on_center = [&](int i, int j) { return y_of(i, j) <= 0.0; };
    for (int i = 0; i < nx; ++i)
      for (int j = 0; j + 1 < levels; ++j) {
        const bool c1 = on_center(i, j) && on_center(i, j + 1) && on_center(i + 1, j + 1);
        const bool c2 = on_center(i, j) && on_center(i + 1, j + 1) && on_center(i + 1, j);
        // Port (outward +y): (a, d, c), (a, c, b); starboard reversed.
        add(port_vertex(i, j), port_vertex(i, j + 1), port_vertex(i + 1, j + 1), c1);
        add(port_vertex(i, j), port_vertex(i + 1, j + 1), port_vertex(i + 1, j), c2);
        add(starboard_vertex(i, j), starboard_vertex(i + 1, j + 1), starboard_vertex(i, j + 1), c1);
        add(starboard_vertex(i, j), starboard_vertex(i + 1, j), starboard_vertex(i + 1, j + 1), c2);
      }
    const int top = levels - 1;
    for (int i = 0; i < nx; ++i) {  // deck, outward +z
      add(starboard_vertex(i, top), starboard_vertex(i + 1, top), port_vertex(i + 1, top), false);
      add(starboard_vertex(i, top), port_vertex(i + 1, top), port_vertex(i, top), false);
    }
    for (int end : {0, nx}) {  // flat end faces where the section is open (a transom)
      bool open = false;
      for (int j = 0; j < levels; ++j) open = open || !on_center(end, j);
      if (!open) continue;
      for (int j = 0; j + 1 < levels; ++j) {
        if (end == 0) {  // outward -x
          add(starboard_vertex(0, j), port_vertex(0, j + 1), port_vertex(0, j), false);
          add(starboard_vertex(0, j), starboard_vertex(0, j + 1), port_vertex(0, j + 1), false);
        } else {  // outward +x
          add(starboard_vertex(nx, j), port_vertex(nx, j), port_vertex(nx, j + 1), false);
          add(starboard_vertex(nx, j), port_vertex(nx, j + 1), starboard_vertex(nx, j + 1), false);
        }
      }
    }
    return mesh;
  }

  // An OBJ file ('v x y z' and 'f a b c ...' records, a/b/c tokens and negative indices
  // allowed; polygons fan-triangulated) in its own frame, the wake study's body frame.
  inline bool load_obj(const std::string& path, MeshData& mesh) {
    std::ifstream file(path);
    if (!file) return false;
    std::string line;
    while (std::getline(file, line)) {
      if (line.size() < 2) continue;
      std::istringstream in(line.substr(2));
      if (line[0] == 'v' && line[1] == ' ') {
        double x = 0, y = 0, z = 0;
        in >> x >> y >> z;
        mesh.vertices.insert(mesh.vertices.end(), {x, y, z});
      } else if (line[0] == 'f' && line[1] == ' ') {
        std::vector<std::uint32_t> face;
        std::string token;
        const auto count = static_cast<long long>(mesh.vertices.size() / 3);
        while (in >> token) {
          const long long value = std::stoll(token.substr(0, token.find('/')));
          face.push_back(static_cast<std::uint32_t>(value > 0 ? value - 1 : count + value));
        }
        for (std::size_t k = 1; k + 1 < face.size(); ++k)
          mesh.triangles.insert(mesh.triangles.end(), {face[0], face[k], face[k + 1]});
      }
    }
    return !mesh.triangles.empty();
  }

  // Reads CSV rows (header skipped, '#' comments skipped) as doubles; columns given by name.
  inline bool read_csv(const std::string& path,
                       std::vector<std::string>& header,
                       std::vector<std::vector<std::string>>& rows) {
    std::ifstream file(path);
    if (!file) return false;
    std::string line;
    bool have_header = false;
    while (std::getline(file, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();  // tolerate CRLF files
      if (line.empty() || line[0] == '#') continue;
      std::vector<std::string> fields;
      std::stringstream in(line);
      std::string field;
      while (std::getline(in, field, ',')) fields.push_back(field);
      if (!have_header) {
        header = fields;
        have_header = true;
      } else {
        rows.push_back(fields);
      }
    }
    return have_header;
  }

  inline int header_index(const std::vector<std::string>& header, const std::string& name) {
    for (std::size_t i = 0; i < header.size(); ++i)
      if (header[i] == name) return static_cast<int>(i);
    return -1;
  }

}  // namespace wake_kelvin
