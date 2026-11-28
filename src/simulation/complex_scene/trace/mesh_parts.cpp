// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The occluding meshes' per-triangle tables (mesh_parts.hpp).
 */
#include "trace/mesh_parts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <numeric>
#include <tuple>

namespace curf::complex_scene {
  namespace {
    using Bits = std::array<std::uint64_t, 3>;

    Bits vertex_bits(const double* vertices_m, std::uint32_t vertex) {
      Bits bits{};
      std::memcpy(bits.data(), vertices_m + 3 * std::size_t(vertex), sizeof(bits));
      return bits;
    }

    struct UnionFind {
      std::vector<std::uint32_t> parent;
      explicit UnionFind(std::size_t count) : parent(count) {
        std::iota(parent.begin(), parent.end(), std::uint32_t{0});
      }
      std::uint32_t find(std::uint32_t item) {
        while (parent[item] != item) item = parent[item] = parent[parent[item]];
        return item;
      }
      void join(std::uint32_t a, std::uint32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
      }
    };

    struct Box {
      double low[3], high[3];
      [[nodiscard]] bool overlaps(const Box& other, double tolerance) const {
        for (int axis = 0; axis < 3; ++axis)
          if (low[axis] > other.high[axis] + tolerance || other.low[axis] > high[axis] + tolerance)
            return false;
        return true;
      }
    };
  }  // namespace

  void append_mesh_parts(const double* vertices_m,
                         std::int64_t vertex_count,
                         const std::uint32_t* triangles,
                         std::int64_t triangle_count,
                         std::uint32_t mesh,
                         MeshPartTables& out) {
    const auto count = static_cast<std::size_t>(triangle_count);
    const std::size_t first = out.part_of.size();

    // Welded vertex ids: bitwise-equal positions share one.
    std::vector<std::uint32_t> order(static_cast<std::size_t>(vertex_count));
    std::iota(order.begin(), order.end(), std::uint32_t{0});
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
      return vertex_bits(vertices_m, a) < vertex_bits(vertices_m, b);
    });
    std::vector<std::uint32_t> welded(order.size());
    for (std::size_t index = 0; index < order.size(); ++index)
      welded[order[index]] = index > 0 && vertex_bits(vertices_m, order[index]) ==
                                              vertex_bits(vertices_m, order[index - 1])
                                 ? welded[order[index - 1]]
                                 : order[index];

    // Edges by their welded ends: parts and neighbors.
    struct Edge {
      std::uint32_t low, high, triangle, edge;
    };
    std::vector<Edge> edges;
    edges.reserve(3 * count);
    for (std::uint32_t triangle = 0; triangle < count; ++triangle)
      for (std::uint32_t edge = 0; edge < 3; ++edge) {
        const std::uint32_t a = welded[triangles[3 * std::size_t(triangle) + edge]];
        const std::uint32_t b = welded[triangles[3 * std::size_t(triangle) + (edge + 1) % 3]];
        edges.push_back({std::min(a, b), std::max(a, b), triangle, edge});
      }
    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) {
      return std::tie(a.low, a.high, a.triangle, a.edge) <
             std::tie(b.low, b.high, b.triangle, b.edge);
    });
    UnionFind parts(count);
    out.neighbors.resize(3 * (first + count), -1);
    for (std::size_t begin = 0; begin < edges.size();) {
      std::size_t end = begin + 1;
      while (end < edges.size() && edges[end].low == edges[begin].low &&
             edges[end].high == edges[begin].high)
        ++end;
      for (std::size_t other = begin + 1; other < end; ++other)
        parts.join(edges[begin].triangle, edges[other].triangle);
      if (end - begin == 2)
        for (int side = 0; side < 2; ++side) {
          const Edge& self = edges[begin + side];
          const Edge& across = edges[begin + 1 - side];
          out.neighbors[3 * (first + self.triangle) + self.edge] =
              static_cast<std::int32_t>(first + across.triangle);
        }
      begin = end;
    }
    std::vector<std::uint32_t> part_number(count, 0);
    std::uint32_t local_parts = 0;
    for (std::uint32_t triangle = 0; triangle < count; ++triangle)
      if (parts.find(triangle) == triangle) part_number[triangle] = local_parts++;
    out.part_of.resize(first + count);
    for (std::uint32_t triangle = 0; triangle < count; ++triangle)
      out.part_of[first + triangle] = out.parts + part_number[parts.find(triangle)];
    out.parts += local_parts;

    // Normals, planes and boxes.
    out.normals.resize(3 * (first + count), 0.0);
    out.mesh_of.resize(first + count, mesh);
    out.touching.resize(first + count, 0);
    struct Plane {
      std::array<long long, 3> key;
      double offset_m;
      std::uint32_t triangle;
    };
    std::vector<Plane> planes;
    std::vector<Box> boxes(count);
    for (std::uint32_t triangle = 0; triangle < count; ++triangle) {
      const double* corner[3];
      for (int k = 0; k < 3; ++k)
        corner[k] = vertices_m + 3 * std::size_t(triangles[3 * std::size_t(triangle) + k]);
      double first_edge[3], second_edge[3];
      for (int axis = 0; axis < 3; ++axis) {
        first_edge[axis] = corner[1][axis] - corner[0][axis];
        second_edge[axis] = corner[2][axis] - corner[0][axis];
        boxes[triangle].low[axis] = std::min({corner[0][axis], corner[1][axis], corner[2][axis]});
        boxes[triangle].high[axis] = std::max({corner[0][axis], corner[1][axis], corner[2][axis]});
      }
      double normal[3] = {first_edge[1] * second_edge[2] - first_edge[2] * second_edge[1],
                          first_edge[2] * second_edge[0] - first_edge[0] * second_edge[2],
                          first_edge[0] * second_edge[1] - first_edge[1] * second_edge[0]};
      const double length =
          std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
      if (!(length > 0.0)) continue;
      for (double& component : normal) component /= length;
      for (int axis = 0; axis < 3; ++axis)
        out.normals[3 * (first + triangle) + axis] = normal[axis];
      // The plane up to orientation: the first clearly nonzero component positive.
      double sign = 1.0;
      for (double axis : normal)
        if (std::fabs(axis) > kPlaneNormalQuantum) {
          sign = axis < 0.0 ? -1.0 : 1.0;
          break;
        }
      Plane plane{};
      for (int axis = 0; axis < 3; ++axis)
        plane.key[axis] = std::llround(sign * normal[axis] / kPlaneNormalQuantum);
      plane.offset_m =
          sign * (normal[0] * corner[0][0] + normal[1] * corner[0][1] + normal[2] * corner[0][2]);
      plane.triangle = triangle;
      planes.push_back(plane);
    }

    // Touching: faces of different parts on one plane whose boxes overlap. Per plane group (one
    // key, offsets chained within the tolerance), a sweep along x.
    std::sort(planes.begin(), planes.end(), [](const Plane& a, const Plane& b) {
      return std::tie(a.key, a.offset_m) < std::tie(b.key, b.offset_m);
    });
    std::vector<std::uint32_t> group, active;
    for (std::size_t begin = 0; begin < planes.size();) {
      std::size_t end = begin + 1;
      while (end < planes.size() && planes[end].key == planes[begin].key &&
             planes[end].offset_m - planes[end - 1].offset_m <= kCoplanarTolerance_m)
        ++end;
      group.clear();
      for (std::size_t index = begin; index < end; ++index) group.push_back(planes[index].triangle);
      begin = end;
      if (group.size() < 2) continue;
      std::sort(group.begin(), group.end(), [&](std::uint32_t a, std::uint32_t b) {
        return boxes[a].low[0] < boxes[b].low[0];
      });
      active.clear();
      for (const std::uint32_t triangle : group) {
        std::erase_if(active, [&](std::uint32_t other) {
          return boxes[other].high[0] + kCoplanarTolerance_m < boxes[triangle].low[0];
        });
        for (const std::uint32_t other : active)
          if (out.part_of[first + other] != out.part_of[first + triangle] &&
              boxes[other].overlaps(boxes[triangle], kCoplanarTolerance_m)) {
            out.touching[first + other] = 1;
            out.touching[first + triangle] = 1;
          }
        active.push_back(triangle);
      }
    }
  }
}  // namespace curf::complex_scene
