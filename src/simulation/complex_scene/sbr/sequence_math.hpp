// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Exact specular geometry, transport and exit-face PO of one face sequence, as
 *        host/device inline math for the SBR evaluation kernels.
 *
 * Image sources, the ray tube's footprint on the exit face (clipping), back-projected
 * hit points, vector Fresnel transport and the Gordon integral over each lit exit cell,
 * as the validated host solver in tests/complex_scene/reference does them. Fixed-size
 * arrays replace the host vectors so one thread holds a whole sequence. Everything is
 * double precision on the mesh's own vertices.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/coordinates/math.hpp>
#include <curf/core/types.hpp>

#include "po/triangle_po_math.hpp"

#if defined(__CUDACC__)
#define CURF_SBR_HD __host__ __device__
#else
#define CURF_SBR_HD
#endif

namespace curf::complex_scene {

  constexpr int kMaxBounces = 8;

  namespace sbr_math {

    using V3 = curf::Vec3;

    // The device structures below hold sequences of order at most MaxOrder (2..kMaxBounces);
    // evaluate.cu instantiates them for the run's largest candidate order.

    // The vertices a convex polygon can reach in clip_to_sequence at order MaxOrder: it
    // starts as a triangle, each half-space clip adds at most one vertex, and there are at
    // most five clips per earlier face.
    template <int MaxOrder>
    inline constexpr int kPolygonCapacity = 3 + 5 * (MaxOrder - 1);
    // Phase-cell subdivision of the exit triangle: the omitted phase curvature
    // k D^2 / 2 (1 / R_in + 1 / R_out) of a cell of size D stays below this.
    inline constexpr double kMaximumCellPhaseErrorRad = 0.1;
    inline constexpr int kMaximumPhaseLevel = 8;
    // Leg probes of a cell (evaluate_cell): this many points, each kProbeReach of the way
    // from the clipped polygon's centroid to one of its corners.
    inline constexpr int kBlockageProbes = 3;
    inline constexpr double kProbeReach = 0.9;
    // Slack on the segment parameter of a back-projected hit, so rounding at a path's own
    // image source or next hit does not reject it.
    inline constexpr double kSegmentFractionSlack = 1.0e-9;
    // A fan triangle with |e1 x e2| below this fraction of |e1| |e2| is a sliver and is
    // integrated by area quadrature.
    inline constexpr double kSliverSineLimit = 1.0e-6;
    inline constexpr double kMinimumAxisLength = 1.0e-12;

    // Face sequence in hit order, -1 padded.
    struct FaceSequence {
      std::int32_t faces[kMaxBounces];
    };

    CURF_SBR_HD inline int sequence_order(const FaceSequence& sequence) {
      int order = 0;
      while (order < kMaxBounces && sequence.faces[order] >= 0) ++order;
      return order;
    }

    // By bounce order, then lexicographic by triangle index.
    struct SequenceLess {
      CURF_SBR_HD bool operator()(const FaceSequence& left, const FaceSequence& right) const {
        const int left_order = sequence_order(left);
        const int right_order = sequence_order(right);
        if (left_order != right_order) return left_order < right_order;
        for (int face = 0; face < kMaxBounces; ++face) {
          if (left.faces[face] != right.faces[face]) return left.faces[face] < right.faces[face];
        }
        return false;
      }
    };

    struct SequenceEqual {
      CURF_SBR_HD bool operator()(const FaceSequence& left, const FaceSequence& right) const {
        for (int face = 0; face < kMaxBounces; ++face) {
          if (left.faces[face] != right.faces[face]) return false;
        }
        return true;
      }
    };

    struct Plane {
      V3 point_m;
      V3 normal;  // unit
    };

    template <int MaxOrder>
    struct Polygon {
      static constexpr int kCapacity = kPolygonCapacity<MaxOrder>;
      int count = 0;
      V3 points_m[kCapacity];
    };

    template <int MaxOrder>
    struct PathHits {
      V3 points_m[MaxOrder];
    };

    // A face sequence of order N >= 2 seen from one radar. Faces are numbered 0..N-1 in
    // hit order; face N-1 is the exit face. images_m[k] is the radar mirrored through
    // planes 0..k in turn; the exit leg's source is images_m[N - 2]. unfolded_m[k] is
    // face k < N - 1 mirrored through planes k+1..N-2, the frame in which a specular path
    // is the straight line from images_m[N - 2] to its exit point.
    template <int MaxOrder>
    struct SequenceGeometry {
      static_assert(MaxOrder >= 2 && MaxOrder <= kMaxBounces);
      int order = 0;
      V3 triangles_m[MaxOrder][3];
      Plane planes[MaxOrder];
      V3 images_m[MaxOrder];
      V3 unfolded_m[MaxOrder][3];
    };

    // Clipping, hit-inside-triangle and smallest-lit-area tolerances.
    struct Tolerances {
      double clip_m;
      double path_m;
      double minimum_area_m2;
    };

    CURF_SBR_HD inline V3 add(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
    CURF_SBR_HD inline V3 scale(V3 a, double factor) {
      return {a.x * factor, a.y * factor, a.z * factor};
    }
    CURF_SBR_HD inline double length(V3 a) { return sqrt(curf::dot(a, a)); }
    CURF_SBR_HD inline V3 unit(V3 a) { return scale(a, 1.0 / length(a)); }
    CURF_SBR_HD inline V3 load(const double* values) { return {values[0], values[1], values[2]}; }

    CURF_SBR_HD inline V3 mirrored(V3 point_m, const Plane& plane) {
      const double signed_distance_m =
          curf::dot(curf::subtract(point_m, plane.point_m), plane.normal);
      return curf::subtract(point_m, scale(plane.normal, 2.0 * signed_distance_m));
    }

    CURF_SBR_HD inline double line_plane_fraction(V3 from_m, V3 to_m, const Plane& plane) {
      return curf::dot(curf::subtract(plane.point_m, from_m), plane.normal) /
             curf::dot(curf::subtract(to_m, from_m), plane.normal);
    }

    // Largest distance of a point outside the triangle's edges, in its plane; 0 inside.
    CURF_SBR_HD inline double outside_distance_m(V3 point_m, const V3 (&vertices_m)[3]) {
      const V3 normal = unit(curf::cross(curf::subtract(vertices_m[1], vertices_m[0]),
                                         curf::subtract(vertices_m[2], vertices_m[0])));
      double outside_m = 0.0;
      for (int edge = 0; edge < 3; ++edge) {
        const V3 start_m = vertices_m[edge];
        const V3 end_m = vertices_m[(edge + 1) % 3];
        const V3 inward = unit(curf::cross(normal, curf::subtract(end_m, start_m)));
        outside_m = fmax(outside_m, -curf::dot(curf::subtract(point_m, start_m), inward));
      }
      return outside_m;
    }

    // Sutherland-Hodgman step in place: keeps the part of the convex polygon where
    // (x - origin) . normal >= -tolerance_m, normal unit; then drops consecutive points
    // within tolerance_m and empties a result of fewer than three points. A convex input
    // gains at most one point; an input made non-convex by rounding that would outgrow the
    // polygon's capacity is emptied rather than overrun.
    template <int MaxOrder>
    CURF_SBR_HD inline void clip_half_space(Polygon<MaxOrder>& polygon,
                                            V3 origin_m,
                                            V3 normal,
                                            double tolerance_m) {
      constexpr int kCapacity = Polygon<MaxOrder>::kCapacity;
      V3 clipped[kCapacity + 1];
      int clipped_count = 0;
      const int count = polygon.count;
      for (int index = 0; index < count; ++index) {
        const V3 first_m = polygon.points_m[index];
        const V3 second_m = polygon.points_m[(index + 1) % count];
        const double first_distance_m = curf::dot(curf::subtract(first_m, origin_m), normal);
        const double second_distance_m = curf::dot(curf::subtract(second_m, origin_m), normal);
        const bool first_inside = first_distance_m >= -tolerance_m;
        const bool second_inside = second_distance_m >= -tolerance_m;
        if (clipped_count + 2 > kCapacity + 1) {
          polygon.count = 0;
          return;
        }
        if (first_inside) clipped[clipped_count++] = first_m;
        if (first_inside != second_inside) {
          const double fraction =
              fmin(fmax(first_distance_m / (first_distance_m - second_distance_m), 0.0), 1.0);
          clipped[clipped_count++] =
              add(first_m, scale(curf::subtract(second_m, first_m), fraction));
        }
      }

      // A clipping plane through a vertex leaves consecutive duplicates.
      int unique_count = 0;
      for (int index = 0; index < clipped_count; ++index) {
        if (unique_count == 0 ||
            length(curf::subtract(clipped[index], polygon.points_m[unique_count - 1])) >
                tolerance_m) {
          if (unique_count == kCapacity) {
            polygon.count = 0;
            return;
          }
          polygon.points_m[unique_count++] = clipped[index];
        }
      }
      if (unique_count > 1 &&
          length(curf::subtract(polygon.points_m[0], polygon.points_m[unique_count - 1])) <=
              tolerance_m) {
        --unique_count;
      }
      polygon.count = unique_count < 3 ? 0 : unique_count;
    }

    // The faces of one mesh in its own frame: flat double vertices and index triples.
    struct MeshFaces {
      const double* vertices_m;
      const std::uint32_t* indices;

      CURF_SBR_HD void triangle(std::int32_t face, V3 (&corners_m)[3]) const {
        const std::uint32_t* corners = indices + 3 * std::size_t(face);
        for (int corner = 0; corner < 3; ++corner) {
          corners_m[corner] = load(vertices_m + 3 * std::size_t(corners[corner]));
        }
      }
    };

    // The geometry of `sequence` (order 2..MaxOrder) seen from radar_m. Faces supplies each
    // face's corners in the frame of radar_m (Faces::triangle(face, corners_m), as
    // MeshFaces). False for a degenerate face or an order outside 2..MaxOrder.
    template <class Faces, int MaxOrder>
    CURF_SBR_HD inline bool make_sequence_geometry(const Faces& faces,
                                                   const FaceSequence& sequence,
                                                   V3 radar_m,
                                                   SequenceGeometry<MaxOrder>& geometry) {
      geometry.order = sequence_order(sequence);
      if (geometry.order < 2 || geometry.order > MaxOrder) return false;
      for (int face = 0; face < geometry.order; ++face) {
        faces.triangle(sequence.faces[face], geometry.triangles_m[face]);
        const V3(&vertices)[3] = geometry.triangles_m[face];
        const V3 doubled_area_normal = curf::cross(curf::subtract(vertices[1], vertices[0]),
                                                   curf::subtract(vertices[2], vertices[0]));
        if (!(length(doubled_area_normal) > 0.0)) return false;
        geometry.planes[face] = {vertices[0], unit(doubled_area_normal)};
      }

      V3 image_m = radar_m;
      for (int face = 0; face + 1 < geometry.order; ++face) {
        image_m = mirrored(image_m, geometry.planes[face]);
        geometry.images_m[face] = image_m;
      }
      for (int face = 0; face + 1 < geometry.order; ++face) {
        for (int corner = 0; corner < 3; ++corner) {
          V3 vertex_m = geometry.triangles_m[face][corner];
          for (int mirror = face + 1; mirror + 1 < geometry.order; ++mirror) {
            vertex_m = mirrored(vertex_m, geometry.planes[mirror]);
          }
          geometry.unfolded_m[face][corner] = vertex_m;
        }
      }
      return true;
    }

    template <int MaxOrder>
    CURF_SBR_HD inline V3 exit_source_m(const SequenceGeometry<MaxOrder>& geometry) {
      return geometry.images_m[geometry.order - 2];
    }

    // The points x with (x - origin_m) . normal >= 0, normal unit.
    struct HalfSpace {
      V3 origin_m;
      V3 normal;
    };

    // Half-spaces per earlier face: the three pyramid sides, the reflector plane, and from
    // the second face on the crossing order.
    inline constexpr int kHalfSpacesPerFace = 5;
    template <int MaxOrder>
    inline constexpr int kMaxHalfSpaces = kHalfSpacesPerFace * (MaxOrder - 1);

    // The clip half-spaces of earlier face `face` (< order - 1), in clip order. previous_*
    // carry the reflector of the face before. False when the tube is empty: the reflector
    // is within tolerance_m of the source, or a pyramid side or the crossing order is
    // degenerate.
    template <int MaxOrder>
    CURF_SBR_HD inline bool face_half_spaces(const SequenceGeometry<MaxOrder>& geometry,
                                             int face,
                                             double tolerance_m,
                                             V3& previous_normal,
                                             double& previous_distance_m,
                                             HalfSpace (&half_spaces)[kHalfSpacesPerFace],
                                             int& count) {
      const V3 source_m = exit_source_m(geometry);
      const V3(&reflector_m)[3] = geometry.unfolded_m[face];
      V3 normal = unit(curf::cross(curf::subtract(reflector_m[1], reflector_m[0]),
                                   curf::subtract(reflector_m[2], reflector_m[0])));
      double distance_m = curf::dot(curf::subtract(reflector_m[0], source_m), normal);
      if (distance_m < 0.0) {
        normal = scale(normal, -1.0);
        distance_m = -distance_m;
      }
      if (!(distance_m > tolerance_m)) return false;

      count = 0;
      // The pyramid from the source through the reflector's three edges.
      for (int edge = 0; edge < 3; ++edge) {
        const V3 origin_m = reflector_m[edge];
        V3 side = curf::cross(curf::subtract(reflector_m[(edge + 1) % 3], origin_m),
                              curf::subtract(source_m, origin_m));
        if (!(length(side) > 0.0)) return false;
        if (curf::dot(curf::subtract(reflector_m[(edge + 2) % 3], origin_m), side) < 0.0) {
          side = scale(side, -1.0);
        }
        half_spaces[count++] = {origin_m, unit(side)};
      }
      // Beyond the reflector, seen from the source.
      half_spaces[count++] = {reflector_m[0], normal};
      // The line from the source crosses the previous reflector's plane first.
      if (face > 0) {
        const V3 order_normal =
            curf::subtract(scale(previous_normal, distance_m), scale(normal, previous_distance_m));
        if (!(length(order_normal) > 0.0)) return false;
        half_spaces[count++] = {source_m, unit(order_normal)};
      }
      previous_normal = normal;
      previous_distance_m = distance_m;
      return true;
    }

    // Every clip half-space of the sequence in clip order; false when the tube is empty.
    template <int MaxOrder>
    CURF_SBR_HD inline bool sequence_half_spaces(const SequenceGeometry<MaxOrder>& geometry,
                                                 double tolerance_m,
                                                 HalfSpace (&half_spaces)[kMaxHalfSpaces<MaxOrder>],
                                                 int& count) {
      count = 0;
      V3 previous_normal{0.0, 0.0, 0.0};
      double previous_distance_m = 0.0;
      for (int face = 0; face + 1 < geometry.order; ++face) {
        HalfSpace face_spaces[kHalfSpacesPerFace];
        int face_count = 0;
        if (!face_half_spaces(geometry,
                              face,
                              tolerance_m,
                              previous_normal,
                              previous_distance_m,
                              face_spaces,
                              face_count))
          return false;
        for (int index = 0; index < face_count; ++index) half_spaces[count++] = face_spaces[index];
      }
      return true;
    }

    // The part of the convex polygon in the exit plane whose image-source path crosses
    // every earlier face inside its triangle and in sequence order (the ray tube's
    // footprint); count 0 when nothing is left.
    template <int MaxOrder>
    CURF_SBR_HD inline void clip_to_sequence(const SequenceGeometry<MaxOrder>& geometry,
                                             Polygon<MaxOrder>& polygon,
                                             double tolerance_m) {
      V3 previous_normal{0.0, 0.0, 0.0};
      double previous_distance_m = 0.0;
      for (int face = 0; face + 1 < geometry.order && polygon.count >= 3; ++face) {
        HalfSpace half_spaces[kHalfSpacesPerFace];
        int count = 0;
        if (!face_half_spaces(geometry,
                              face,
                              tolerance_m,
                              previous_normal,
                              previous_distance_m,
                              half_spaces,
                              count)) {
          polygon.count = 0;
          return;
        }
        for (int index = 0; index < count; ++index)
          clip_half_space(polygon,
                          half_spaces[index].origin_m,
                          half_spaces[index].normal,
                          tolerance_m);
      }
      if (polygon.count < 3) polygon.count = 0;
    }

    // clip_to_sequence with the sequence's half-spaces (sequence_half_spaces, true): the
    // same clips in the same order. clip_to_sequence stops once the polygon is empty,
    // which further clips keep empty.
    template <int MaxOrder>
    CURF_SBR_HD inline void clip_to_half_spaces(Polygon<MaxOrder>& polygon,
                                                const HalfSpace* half_spaces,
                                                int count,
                                                double tolerance_m) {
      for (int index = 0; index < count && polygon.count >= 3; ++index)
        clip_half_space(polygon,
                        half_spaces[index].origin_m,
                        half_spaces[index].normal,
                        tolerance_m);
      if (polygon.count < 3) polygon.count = 0;
    }

    // True when every corner lies more than margin_m outside one half-space. Clipping keeps
    // points within its tolerance of each half-space and every point it forms lies in the
    // corners' convex hull, so with margin_m at least twice that tolerance such a triangle,
    // and every triangle split from it, clips to nothing.
    CURF_SBR_HD inline bool outside_one(const V3 (&corners_m)[3],
                                        const HalfSpace* half_spaces,
                                        int count,
                                        double margin_m) {
      for (int index = 0; index < count; ++index) {
        bool outside = true;
        for (int corner = 0; corner < 3 && outside; ++corner)
          outside = curf::dot(curf::subtract(corners_m[corner], half_spaces[index].origin_m),
                              half_spaces[index].normal) < -margin_m;
        if (outside) return true;
      }
      return false;
    }

    // Hit points of the path that is specular at every face but the last and exits at
    // exit_m: x_k = segment(images_m[k] -> x_(k+1)) intersected with plane k.
    template <int MaxOrder>
    CURF_SBR_HD inline PathHits<MaxOrder> image_source_hits(
        const SequenceGeometry<MaxOrder>& geometry,
        V3 exit_m) {
      PathHits<MaxOrder> hits{};
      hits.points_m[geometry.order - 1] = exit_m;
      for (int face = geometry.order - 2; face >= 0; --face) {
        const V3 image_m = geometry.images_m[face];
        const double fraction =
            line_plane_fraction(image_m, hits.points_m[face + 1], geometry.planes[face]);
        hits.points_m[face] =
            add(image_m, scale(curf::subtract(hits.points_m[face + 1], image_m), fraction));
      }
      return hits;
    }

    // |exit - I_(N-1)| + |radar - exit|, the length of the specular path through exit_m.
    template <int MaxOrder>
    CURF_SBR_HD inline double path_length_m(const SequenceGeometry<MaxOrder>& geometry,
                                            V3 radar_m,
                                            V3 exit_m) {
      return length(curf::subtract(exit_m, exit_source_m(geometry))) +
             length(curf::subtract(radar_m, exit_m));
    }

    // True when every hit lies inside its triangle within tolerance_m, between its image
    // source and the next hit, and every face has its incoming and outgoing legs strictly
    // on the same side.
    template <int MaxOrder>
    CURF_SBR_HD inline bool is_specular_path(const SequenceGeometry<MaxOrder>& geometry,
                                             V3 radar_m,
                                             const PathHits<MaxOrder>& hits,
                                             double tolerance_m) {
      for (int face = 0; face < geometry.order; ++face) {
        if (outside_distance_m(hits.points_m[face], geometry.triangles_m[face]) > tolerance_m)
          return false;
        if (face + 1 < geometry.order) {
          const double fraction = line_plane_fraction(geometry.images_m[face],
                                                      hits.points_m[face + 1],
                                                      geometry.planes[face]);
          if (!(fraction >= -kSegmentFractionSlack && fraction <= 1.0 + kSegmentFractionSlack))
            return false;
        }
        const V3 previous_m = face == 0 ? radar_m : hits.points_m[face - 1];
        const V3 next_m = face + 1 == geometry.order ? radar_m : hits.points_m[face + 1];
        const V3 normal = geometry.planes[face].normal;
        const double incoming_side =
            curf::dot(curf::subtract(previous_m, hits.points_m[face]), normal);
        const double outgoing_side = curf::dot(curf::subtract(next_m, hits.points_m[face]), normal);
        if (!(incoming_side * outgoing_side > 0.0)) return false;
      }
      return true;
    }

    // Area and area centroid of a planar convex polygon.
    template <int MaxOrder>
    CURF_SBR_HD inline double polygon_area_m2(const Polygon<MaxOrder>& polygon) {
      V3 doubled_area{0.0, 0.0, 0.0};
      for (int index = 1; index + 1 < polygon.count; ++index) {
        doubled_area =
            add(doubled_area,
                curf::cross(curf::subtract(polygon.points_m[index], polygon.points_m[0]),
                            curf::subtract(polygon.points_m[index + 1], polygon.points_m[0])));
      }
      return 0.5 * length(doubled_area);
    }

    template <int MaxOrder>
    CURF_SBR_HD inline V3 polygon_centroid_m(const Polygon<MaxOrder>& polygon) {
      V3 weighted_m{0.0, 0.0, 0.0};
      double total_m2 = 0.0;
      for (int index = 1; index + 1 < polygon.count; ++index) {
        const double area_m2 =
            0.5 *
            length(curf::cross(curf::subtract(polygon.points_m[index], polygon.points_m[0]),
                               curf::subtract(polygon.points_m[index + 1], polygon.points_m[0])));
        const V3 centroid_m = scale(
            add(add(polygon.points_m[0], polygon.points_m[index]), polygon.points_m[index + 1]),
            1.0 / 3.0);
        weighted_m = add(weighted_m, scale(centroid_m, area_m2));
        total_m2 += area_m2;
      }
      return scale(weighted_m, 1.0 / total_m2);
    }

    // Subdivision level of the exit triangle into 4^level phase cells: -1 when the exit
    // triangle touches the radar or its image (no valid path). False when a level above
    // kMaximumPhaseLevel would be needed.
    template <int MaxOrder>
    CURF_SBR_HD inline bool phase_cell_level(const SequenceGeometry<MaxOrder>& geometry,
                                             V3 radar_m,
                                             double wave_number_rad_per_m,
                                             int& level) {
      const V3(&exit_m)[3] = geometry.triangles_m[geometry.order - 1];
      const V3 source_m = exit_source_m(geometry);
      double longest_edge_m = 0.0;
      double incoming_range_m = INFINITY;
      double return_range_m = INFINITY;
      for (int corner = 0; corner < 3; ++corner) {
        longest_edge_m =
            fmax(longest_edge_m, length(curf::subtract(exit_m[(corner + 1) % 3], exit_m[corner])));
        incoming_range_m = fmin(incoming_range_m, length(curf::subtract(exit_m[corner], source_m)));
        return_range_m = fmin(return_range_m, length(curf::subtract(exit_m[corner], radar_m)));
      }
      level = -1;
      if (!(incoming_range_m > 0.0) || !(return_range_m > 0.0)) return true;

      const double phase_error_rad = 0.5 * wave_number_rad_per_m * longest_edge_m * longest_edge_m *
                                     (1.0 / incoming_range_m + 1.0 / return_range_m);
      level = 0;
      double cell_error_rad = phase_error_rad;
      while (cell_error_rad > kMaximumCellPhaseErrorRad && level <= kMaximumPhaseLevel) {
        cell_error_rad *= 0.25;
        ++level;
      }
      return level <= kMaximumPhaseLevel;
    }

    // Phase cell `index` of the exit triangle split `level` times into four by its edge
    // midpoints: the children of a cell are its three corner triangles, then the middle
    // one, and cell index digits in base 4 pick the child at each split, first split
    // most significant (the order of the test reference's phase_cells).
    // Replaces the cell with its child 0..3 (three corner triangles, then the middle one).
    CURF_SBR_HD inline void split_phase_cell(std::uint32_t child, V3 (&cell_m)[3]) {
      const V3 middle_01 = scale(add(cell_m[0], cell_m[1]), 0.5);
      const V3 middle_12 = scale(add(cell_m[1], cell_m[2]), 0.5);
      const V3 middle_20 = scale(add(cell_m[2], cell_m[0]), 0.5);
      // Child 0: (corner 0, middle 01, middle 20); 1: (middle 01, corner 1, middle 12);
      // 2: (middle 20, middle 12, corner 2); 3: (middle 01, middle 12, middle 20). Chosen
      // without branches, so lanes splitting toward different children do not diverge.
      cell_m[0] = child == 0 ? cell_m[0] : child == 2 ? middle_20 : middle_01;
      cell_m[1] = child == 1 ? cell_m[1] : child == 0 ? middle_01 : middle_12;
      cell_m[2] = child == 2 ? cell_m[2] : child == 1 ? middle_12 : middle_20;
    }

    CURF_SBR_HD inline void phase_cell(const V3 (&triangle_m)[3],
                                       int level,
                                       std::uint32_t index,
                                       V3 (&cell_m)[3]) {
      cell_m[0] = triangle_m[0];
      cell_m[1] = triangle_m[1];
      cell_m[2] = triangle_m[2];
      for (int split = 0; split < level; ++split)
        split_phase_cell((index >> (2 * (level - 1 - split))) & 3u, cell_m);
    }

    // ---- Transport ----

    struct FieldVector {
      c128 x, y, z;
    };

    CURF_SBR_HD inline c128 project(const FieldVector& field, V3 axis) {
      return field.x * axis.x + field.y * axis.y + field.z * axis.z;
    }

    CURF_SBR_HD inline FieldVector along(V3 axis, c128 factor) {
      return {factor * axis.x, factor * axis.y, factor * axis.z};
    }

    CURF_SBR_HD inline FieldVector scaled(const FieldVector& field, double factor) {
      return {field.x * factor, field.y * factor, field.z * factor};
    }

    CURF_SBR_HD inline FieldVector add(const FieldVector& first, const FieldVector& second) {
      return {first.x + second.x, first.y + second.y, first.z + second.z};
    }

    CURF_SBR_HD inline FieldVector cross(V3 axis, const FieldVector& field) {
      return {axis.y * field.z - axis.z * field.y,
              axis.z * field.x - axis.x * field.z,
              axis.x * field.y - axis.y * field.x};
    }

    // A unit vector normal to both the incident ray and the face normal. At normal
    // incidence any axis normal to the ray serves, since Gamma_v carried into the
    // outgoing basis then equals Gamma_h.
    CURF_SBR_HD inline V3 incidence_plane_normal(V3 incident, V3 normal) {
      const V3 perpendicular = curf::cross(incident, normal);
      if (length(perpendicular) > kMinimumAxisLength) return unit(perpendicular);
      const V3 helper = fabs(incident.x) < 0.9 ? V3{1.0, 0.0, 0.0} : V3{0.0, 1.0, 0.0};
      return unit(curf::cross(incident, helper));
    }

    // exp(-z) I0(z) for z >= 0, the scaled modified Bessel function of order 0.
    CURF_SBR_HD inline double scaled_bessel_i0(double z) {
#if defined(__CUDA_ARCH__)
      return exp(-z) * cyl_bessel_i0(z);
#else
      return std::exp(-z) * std::cyl_bessel_i(0.0, z);
#endif
    }

    // The factor on a face's reflection: the diffuse specular_scale times, for a
    // rough face, the coherent reduction rho of x = k sigma_h cos(theta), theta the
    // incidence angle from the normal (cos theta = sin of the local grazing angle):
    // Miller-Brown rho = exp(-2x^2) I0(2x^2), or Ament rho = exp(-2x^2). A smooth face
    // keeps exactly its specular_scale.
    CURF_SBR_HD inline double face_scale(const PoSurface& surface,
                                         double wave_number,
                                         double cosine) {
      if (surface.roughness_sigma_h_m == 0.0) return surface.specular_scale;
      const double x = wave_number * surface.roughness_sigma_h_m * cosine;
      const double two_x_squared = 2.0 * x * x;
      const double rho =
          surface.ament_roughness ? exp(-two_x_squared) : scaled_bessel_i0(two_x_squared);
      return surface.specular_scale * rho;
    }

    // The Fresnel coefficients of a half-space of `permittivity` at incidence cosine `cosine`.
    CURF_SBR_HD inline void fresnel_coefficients(c128 permittivity,
                                                 double cosine,
                                                 c128& gamma_h,
                                                 c128& gamma_v) {
      const c128 root = cuda::std::sqrt(permittivity - fmin(fmax(1.0 - cosine * cosine, 0.0), 1.0));
      gamma_h = (cosine - root) / (cosine + root);
      gamma_v = (permittivity * cosine - root) / (permittivity * cosine + root);
    }

    // A face with foam (coverage f) reflects (1 - f) Gamma(eps) + f Gamma(eps_foam).
    CURF_SBR_HD inline FieldVector reflected_field(const FieldVector& field,
                                                   V3 incident,
                                                   V3 outgoing,
                                                   V3 normal,
                                                   const PoSurface& surface,
                                                   const FaceFoam& foam = FaceFoam{}) {
      const V3 perpendicular = incidence_plane_normal(incident, normal);
      const V3 incident_plane = curf::cross(perpendicular, incident);
      const V3 outgoing_plane = curf::cross(perpendicular, outgoing);
      c128 gamma_h{-1.0, 0.0};
      c128 gamma_v{1.0, 0.0};
      if (!surface.perfect_conductor) {
        const double cosine = fmin(fmax(-curf::dot(incident, normal), 0.0), 1.0);
        fresnel_coefficients(surface.relative_permittivity, cosine, gamma_h, gamma_v);
        if (foam.coverage > 0.0) {
          c128 foam_h, foam_v;
          fresnel_coefficients(foam.permittivity, cosine, foam_h, foam_v);
          const double water_share = 1.0 - foam.coverage;
          gamma_h = water_share * gamma_h + foam.coverage * foam_h;
          gamma_v = water_share * gamma_v + foam.coverage * foam_v;
        }
      }
      return add(along(perpendicular, gamma_h * project(field, perpendicular)),
                 along(outgoing_plane, gamma_v * project(field, incident_plane)));
    }

    // H or V antenna axis for a unit direction d toward the radar and the unit scene
    // vertical u: h = u x d / |u x d|, v = d x h. False when d is parallel to u.
    CURF_SBR_HD inline bool antenna_axis(V3 toward_radar,
                                         V3 up_direction,
                                         Polarization polarization,
                                         V3& axis) {
      const V3 horizontal = curf::cross(up_direction, toward_radar);
      const double horizontal_length = length(horizontal);
      if (!(horizontal_length > kMinimumAxisLength)) return false;
      const V3 h_axis = scale(horizontal, 1.0 / horizontal_length);
      axis = polarization == Polarization::hh ? h_axis : curf::cross(toward_radar, h_axis);
      return true;
    }

    // (J_t . rx) of the path with unit transmit field along the transmit axis: at each
    // face, with the normal turned toward the incident ray, the field normal to the
    // incidence plane is scaled by Gamma_h and the in-plane field by Gamma_v and carried
    // into the outgoing basis (PEC: -1 and +1). At the exit face
    // J = n x (k_in x E_in + k_out x E_out); its part transverse to the return direction
    // is projected on the receive axis. False when the transmit or receive direction is
    // parallel to up_direction. An exit face with magnetic_current also radiates
    // M = -n x (E_in + E_out). Each face's face_scale (the diffuse sqrt(1 - S^2),
    // and a rough face's coherent reduction at wave_number) multiplies the field it reflects
    // onward and, for the exit face, the factor, so a path keeps the product of its faces'
    // scales; a scale of exactly 1 changes nothing. face_foams, when not null, holds each
    // face's foam (FaceFoam).
    template <int MaxOrder>
    CURF_SBR_HD inline bool transport_factor(const SequenceGeometry<MaxOrder>& geometry,
                                             const PoSurface* face_surfaces,
                                             const FaceFoam* face_foams,
                                             V3 radar_m,
                                             V3 up_direction,
                                             const PathHits<MaxOrder>& hits,
                                             Polarization polarization,
                                             double wave_number,
                                             c128& factor) {
      V3 incident = unit(curf::subtract(hits.points_m[0], radar_m));
      V3 transmit_axis{};
      if (!antenna_axis(scale(incident, -1.0), up_direction, polarization, transmit_axis))
        return false;

      FieldVector field{c128{transmit_axis.x, 0.0},
                        c128{transmit_axis.y, 0.0},
                        c128{transmit_axis.z, 0.0}};
      FieldVector current{};
      FieldVector tangential_field{};  // n x E at the exit face, with a magnetic current
      double exit_cosine = 0.0;
      for (int face = 0; face < geometry.order; ++face) {
        V3 normal = geometry.planes[face].normal;
        if (curf::dot(normal, incident) > 0.0) normal = scale(normal, -1.0);
        const V3 outgoing =
            curf::subtract(incident, scale(normal, 2.0 * curf::dot(incident, normal)));
        const FaceFoam foam = face_foams == nullptr ? FaceFoam{} : face_foams[face];
        const FieldVector reflected =
            reflected_field(field, incident, outgoing, normal, face_surfaces[face], foam);
        if (face + 1 == geometry.order) {
          current = cross(normal, add(cross(incident, field), cross(outgoing, reflected)));
          if (face_surfaces[face].magnetic_current)
            tangential_field = cross(normal, add(field, reflected));
          exit_cosine = -curf::dot(incident, normal);
          field = reflected;
        } else {
          const double scale_factor =
              face_scale(face_surfaces[face], wave_number, -curf::dot(incident, normal));
          incident = unit(curf::subtract(hits.points_m[face + 1], hits.points_m[face]));
          field = scale_factor != 1.0 ? scaled(reflected, scale_factor) : reflected;
        }
      }

      // Only current transverse to the return direction radiates toward the radar.
      const V3 toward_radar = unit(curf::subtract(radar_m, hits.points_m[geometry.order - 1]));
      V3 receive_axis{};
      if (!antenna_axis(toward_radar, up_direction, polarization, receive_axis)) return false;
      const c128 radial = project(current, toward_radar);
      FieldVector transverse = add(current, along(toward_radar, -radial));
      // The magnetic current M = -n x E radiates -k x M = k x (n x E) toward the radar.
      if (face_surfaces[geometry.order - 1].magnetic_current)
        transverse = add(transverse, cross(toward_radar, tangential_field));
      factor = project(transverse, receive_axis);
      const double exit_scale =
          face_scale(face_surfaces[geometry.order - 1], wave_number, exit_cosine);
      if (exit_scale != 1.0) factor *= exit_scale;
      return true;
    }

    // ---- Exit-face PO ----

    // int exp(j phase(x)) dA over a triangle on which the phase is linear and takes
    // vertex_phase_rad at the vertices: Duffy quadrature when the phase spread is small or
    // the triangle is a sliver, the Gordon boundary form otherwise.
    CURF_SBR_HD inline c128 linear_phase_integral(const V3 (&corners_m)[3],
                                                  const double (&vertex_phase_rad)[3]) {
      const V3 first_edge_m = curf::subtract(corners_m[1], corners_m[0]);
      const V3 second_edge_m = curf::subtract(corners_m[2], corners_m[0]);
      const V3 doubled_area_normal = curf::cross(first_edge_m, second_edge_m);
      const double doubled_area_m2 = length(doubled_area_normal);
      if (!(doubled_area_m2 > 0.0)) return {0.0, 0.0};
      const double edge_product_m2 = length(first_edge_m) * length(second_edge_m);
      const bool sliver = doubled_area_m2 < kSliverSineLimit * edge_product_m2;

      // Phases relative to vertex 0 keep the closed form well conditioned.
      const double relative_phase_rad[3] = {0.0,
                                            vertex_phase_rad[1] - vertex_phase_rad[0],
                                            vertex_phase_rad[2] - vertex_phase_rad[0]};
      const double spread_rad =
          fmax(fmax(relative_phase_rad[0], relative_phase_rad[1]), relative_phase_rad[2]) -
          fmin(fmin(relative_phase_rad[0], relative_phase_rad[1]), relative_phase_rad[2]);
      c128 integral{0.0, 0.0};
      if (sliver || spread_rad <= po_detail::kSmallPhaseRad) {
        integral = po_detail::area_quadrature(relative_phase_rad, 0.5 * doubled_area_m2);
      } else {
        // The in-plane gradient G with G . e_i = phase_i - phase_0, from the Gram system
        // of the two edges; its determinant equals |e1 x e2|^2.
        const double gram_11 = curf::dot(first_edge_m, first_edge_m);
        const double gram_12 = curf::dot(first_edge_m, second_edge_m);
        const double gram_22 = curf::dot(second_edge_m, second_edge_m);
        const double determinant = doubled_area_m2 * doubled_area_m2;
        const double first_weight =
            (relative_phase_rad[1] * gram_22 - relative_phase_rad[2] * gram_12) / determinant;
        const double second_weight =
            (relative_phase_rad[2] * gram_11 - relative_phase_rad[1] * gram_12) / determinant;
        const V3 gradient =
            add(scale(first_edge_m, first_weight), scale(second_edge_m, second_weight));
        integral = po_detail::boundary_integral(corners_m,
                                                relative_phase_rad,
                                                scale(doubled_area_normal, 1.0 / doubled_area_m2),
                                                gradient);
      }
      return integral * po_detail::unit_phasor(vertex_phase_rad[0]);
    }

    // int over the polygon of exp(-j k (L(x) - reference_length_m)) dA, with L(x) the length
    // of the specular path through x, linear across each fan triangle.
    template <int MaxOrder>
    CURF_SBR_HD inline c128 lit_polygon_integral(const SequenceGeometry<MaxOrder>& geometry,
                                                 V3 radar_m,
                                                 const Polygon<MaxOrder>& polygon,
                                                 double reference_length_m,
                                                 double wave_number_rad_per_m) {
      double phase_rad[Polygon<MaxOrder>::kCapacity];
      for (int corner = 0; corner < polygon.count; ++corner) {
        phase_rad[corner] =
            -wave_number_rad_per_m *
            (path_length_m(geometry, radar_m, polygon.points_m[corner]) - reference_length_m);
      }
      c128 integral{0.0, 0.0};
      for (int corner = 1; corner + 1 < polygon.count; ++corner) {
        const V3 fan_m[3] = {polygon.points_m[0],
                             polygon.points_m[corner],
                             polygon.points_m[corner + 1]};
        const double fan_phase_rad[3] = {phase_rad[0], phase_rad[corner], phase_rad[corner + 1]};
        integral += linear_phase_integral(fan_m, fan_phase_rad);
      }
      return integral;
    }

    // One exit cell of one sequence: lit when its clipped polygon keeps more than the
    // minimum area and the path through its centroid is specular. weighted is
    // (J_t . rx) / (R_in R_out) times the cell's PO integral relative to
    // reference_length_m, so the path amplitude over its visible cells is
    // k / sqrt(4 pi) (L0^2 / 4) exp(-j k (L_ref - L0)) sum weighted, with L0 the path
    // length through the largest visible cell.
    // probes_m: kBlockageProbes points inside the clipped polygon, between its centroid and
    // spread corners, where the caller may test the legs again to find a partly blocked cell.
    template <int MaxOrder>
    struct CellResult {
      bool lit;
      double area_m2;
      double path_length_m;
      PathHits<MaxOrder> hits;
      c128 weighted;
      V3 probes_m[kBlockageProbes];
    };

    // The geometry of exit cell `index` at `level` that decides whether it is lit: its
    // clipped polygon, the polygon's area and centroid, and the path through the centroid.
    // False when the cell is not lit: it clips to nothing, keeps no more than the minimum
    // area, or the path through its centroid is not specular.
    template <int MaxOrder>
    CURF_SBR_HD inline bool lit_cell_path(const SequenceGeometry<MaxOrder>& geometry,
                                          V3 radar_m,
                                          int level,
                                          std::uint32_t index,
                                          const Tolerances& tolerances,
                                          Polygon<MaxOrder>& polygon,
                                          double& area_m2,
                                          V3& centroid_m,
                                          PathHits<MaxOrder>& hits) {
      V3 cell_m[3];
      phase_cell(geometry.triangles_m[geometry.order - 1], level, index, cell_m);
      polygon.count = 3;
      polygon.points_m[0] = cell_m[0];
      polygon.points_m[1] = cell_m[1];
      polygon.points_m[2] = cell_m[2];
      clip_to_sequence(geometry, polygon, tolerances.clip_m);
      if (polygon.count == 0) return false;
      area_m2 = polygon_area_m2(polygon);
      if (!(area_m2 > tolerances.minimum_area_m2)) return false;
      centroid_m = polygon_centroid_m(polygon);
      hits = image_source_hits(geometry, centroid_m);
      return is_specular_path(geometry, radar_m, hits, tolerances.path_m);
    }

    // True when the path's transmit and receive directions both define the H/V antenna
    // axes, so that transport_factor does not refuse the path: the same directions and
    // tests as transport_factor's.
    template <int MaxOrder>
    CURF_SBR_HD inline bool path_axes_defined(const SequenceGeometry<MaxOrder>& geometry,
                                              V3 radar_m,
                                              V3 up_direction,
                                              const PathHits<MaxOrder>& hits,
                                              Polarization polarization) {
      const V3 incident = unit(curf::subtract(hits.points_m[0], radar_m));
      V3 axis{};
      if (!antenna_axis(scale(incident, -1.0), up_direction, polarization, axis)) return false;
      const V3 toward_radar = unit(curf::subtract(radar_m, hits.points_m[geometry.order - 1]));
      return antenna_axis(toward_radar, up_direction, polarization, axis);
    }

    // CellResult::weighted of a lit cell from lit_cell_path's polygon and path. False when
    // transport_factor refuses the path (path_axes_defined is false).
    template <int MaxOrder>
    CURF_SBR_HD inline bool lit_cell_weighted(const SequenceGeometry<MaxOrder>& geometry,
                                              const PoSurface* face_surfaces,
                                              const FaceFoam* face_foams,
                                              V3 radar_m,
                                              V3 up_direction,
                                              Polarization polarization,
                                              const Polygon<MaxOrder>& polygon,
                                              const PathHits<MaxOrder>& hits,
                                              double reference_length_m,
                                              double wave_number_rad_per_m,
                                              c128& weighted) {
      c128 factor{};
      if (!transport_factor(geometry,
                            face_surfaces,
                            face_foams,
                            radar_m,
                            up_direction,
                            hits,
                            polarization,
                            wave_number_rad_per_m,
                            factor))
        return false;
      const V3 exit_m = hits.points_m[geometry.order - 1];
      const double incoming_range_m = length(curf::subtract(exit_m, exit_source_m(geometry)));
      const double return_range_m = length(curf::subtract(radar_m, exit_m));
      weighted = factor / (incoming_range_m * return_range_m) *
                 lit_polygon_integral(geometry,
                                      radar_m,
                                      polygon,
                                      reference_length_m,
                                      wave_number_rad_per_m);
      return true;
    }

    // The probe points of a lit cell (CellResult::probes_m).
    template <int MaxOrder>
    CURF_SBR_HD inline void cell_probes(const Polygon<MaxOrder>& polygon,
                                        V3 centroid_m,
                                        V3 (&probes_m)[kBlockageProbes]) {
      for (int probe = 0; probe < kBlockageProbes; ++probe) {
        const V3 corner_m = polygon.points_m[probe * polygon.count / kBlockageProbes];
        probes_m[probe] = add(centroid_m, scale(curf::subtract(corner_m, centroid_m), kProbeReach));
      }
    }

    // False when the transmit or receive direction of a lit cell is parallel to
    // up_direction (the H/V axes are undefined); result.hits then holds the cell's path, so
    // the caller can fail only when its legs are clear, as the host solver did.
    template <int MaxOrder>
    CURF_SBR_HD inline bool evaluate_cell(const SequenceGeometry<MaxOrder>& geometry,
                                          const PoSurface* face_surfaces,
                                          const FaceFoam* face_foams,
                                          V3 radar_m,
                                          V3 up_direction,
                                          Polarization polarization,
                                          int level,
                                          std::uint32_t index,
                                          const Tolerances& tolerances,
                                          double reference_length_m,
                                          double wave_number_rad_per_m,
                                          CellResult<MaxOrder>& result) {
      result.lit = false;
      Polygon<MaxOrder> polygon;
      double area_m2 = 0.0;
      V3 centroid_m{};
      PathHits<MaxOrder> hits{};
      if (!lit_cell_path(geometry,
                         radar_m,
                         level,
                         index,
                         tolerances,
                         polygon,
                         area_m2,
                         centroid_m,
                         hits))
        return true;
      cell_probes(polygon, centroid_m, result.probes_m);
      c128 weighted{};
      if (!lit_cell_weighted(geometry,
                             face_surfaces,
                             face_foams,
                             radar_m,
                             up_direction,
                             polarization,
                             polygon,
                             hits,
                             reference_length_m,
                             wave_number_rad_per_m,
                             weighted)) {
        result.hits = hits;
        return false;
      }
      result.lit = true;
      result.area_m2 = area_m2;
      result.path_length_m = path_length_m(geometry, radar_m, hits.points_m[geometry.order - 1]);
      result.hits = hits;
      result.weighted = weighted;
      return true;
    }

  }  // namespace sbr_math
}  // namespace curf::complex_scene
