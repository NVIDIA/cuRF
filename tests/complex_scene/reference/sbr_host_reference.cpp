// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Test reference: host SBR evaluation (see sbr_host_reference.hpp).
 */
#include "reference/sbr_host_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <limits>
#include <memory>
#include <vector>

#include "po/triangle_po_math.hpp"

namespace curf::complex_scene::reference {
  namespace {

    // Slack on the segment parameter of a back-projected hit, so rounding at a path's
    // own image source or next hit does not reject it.
    constexpr double kSegmentFractionSlack = 1.0e-9;

    Vec3 mirrored(const Vec3& point_m, const Plane& plane) {
      const double signed_distance_m = dot(difference(point_m, plane.point_m), plane.normal);
      return difference(point_m, scaled(plane.normal, 2.0 * signed_distance_m));
    }

    double line_plane_fraction(const Vec3& from_m, const Vec3& to_m, const Plane& plane) {
      return dot(difference(plane.point_m, from_m), plane.normal) /
             dot(difference(to_m, from_m), plane.normal);
    }

    // Largest distance of a point outside the triangle's edges, in its plane; 0 inside.
    double outside_distance_m(const Vec3& point_m, const TriangleVertices& vertices_m) {
      const Vec3 normal = unit_vector(cross(difference(vertices_m[1], vertices_m[0]),
                                            difference(vertices_m[2], vertices_m[0])));
      double outside_m = 0.0;
      for (int edge = 0; edge < 3; ++edge) {
        const Vec3& start_m = vertices_m[edge];
        const Vec3& end_m = vertices_m[(edge + 1) % 3];
        const Vec3 inward = unit_vector(cross(normal, difference(end_m, start_m)));
        outside_m = std::max(outside_m, -dot(difference(point_m, start_m), inward));
      }
      return outside_m;
    }

    // Sutherland-Hodgman step: keeps the part of the convex polygon where
    // (x - origin) . normal >= -tolerance_m, normal unit.
    std::vector<Vec3> clip_half_space(const std::vector<Vec3>& polygon,
                                      const Vec3& origin_m,
                                      const Vec3& normal,
                                      double tolerance_m) {
      std::vector<Vec3> clipped;
      clipped.reserve(polygon.size() + 1);
      const std::size_t count = polygon.size();
      for (std::size_t index = 0; index < count; ++index) {
        const Vec3& first_m = polygon[index];
        const Vec3& second_m = polygon[(index + 1) % count];
        const double first_distance_m = dot(difference(first_m, origin_m), normal);
        const double second_distance_m = dot(difference(second_m, origin_m), normal);
        const bool first_inside = first_distance_m >= -tolerance_m;
        const bool second_inside = second_distance_m >= -tolerance_m;
        if (first_inside) clipped.push_back(first_m);
        if (first_inside != second_inside) {
          const double fraction =
              std::clamp(first_distance_m / (first_distance_m - second_distance_m), 0.0, 1.0);
          clipped.push_back(sum(first_m, scaled(difference(second_m, first_m), fraction)));
        }
      }

      // A clipping plane through a vertex leaves consecutive duplicates.
      std::vector<Vec3> unique;
      unique.reserve(clipped.size());
      for (const Vec3& point_m : clipped) {
        if (unique.empty() || norm(difference(point_m, unique.back())) > tolerance_m) {
          unique.push_back(point_m);
        }
      }
      if (unique.size() > 1 && norm(difference(unique.front(), unique.back())) <= tolerance_m) {
        unique.pop_back();
      }
      if (unique.size() < 3) unique.clear();
      return unique;
    }

  }  // namespace

  int sequence_order(const FaceSequence& sequence) {
    int order = 0;
    while (order < kMaxBounces && sequence[order] >= 0) ++order;
    return order;
  }

  bool SequenceLess::operator()(const FaceSequence& left, const FaceSequence& right) const {
    const int left_order = sequence_order(left);
    const int right_order = sequence_order(right);
    if (left_order != right_order) return left_order < right_order;
    return left < right;
  }

  Vec3 unit_vector(const Vec3& vector) { return scaled(vector, 1.0 / norm(vector)); }

  BoundingBox mesh_bounding_box(const TriangleMesh& mesh) {
    BoundingBox box{mesh.vertices_m.front(), mesh.vertices_m.front()};
    for (const Vec3& vertex_m : mesh.vertices_m) {
      for (int axis = 0; axis < 3; ++axis) {
        box.lowest_m[axis] = std::min(box.lowest_m[axis], vertex_m[axis]);
        box.highest_m[axis] = std::max(box.highest_m[axis], vertex_m[axis]);
      }
    }
    return box;
  }

  bool make_sequence_geometry(const TriangleMesh& mesh,
                              const FaceSequence& sequence,
                              const Vec3& radar_m,
                              SequenceGeometry& geometry) {
    geometry = SequenceGeometry{};
    geometry.order = sequence_order(sequence);
    if (geometry.order < 2) return false;

    for (int face = 0; face < geometry.order; ++face) {
      const std::array<std::uint32_t, 3>& indices =
          mesh.triangles[static_cast<std::size_t>(sequence[face])];
      TriangleVertices& vertices_m = geometry.triangles_m[face];
      for (int corner = 0; corner < 3; ++corner) {
        vertices_m[corner] = mesh.vertices_m[indices[corner]];
      }
      const Vec3 doubled_area_normal =
          cross(difference(vertices_m[1], vertices_m[0]), difference(vertices_m[2], vertices_m[0]));
      if (!(norm(doubled_area_normal) > 0.0)) return false;
      geometry.planes[face] = {vertices_m[0], unit_vector(doubled_area_normal)};
    }

    Vec3 image_m = radar_m;
    for (int face = 0; face + 1 < geometry.order; ++face) {
      image_m = mirrored(image_m, geometry.planes[face]);
      geometry.images_m[face] = image_m;
    }

    for (int face = 0; face + 1 < geometry.order; ++face) {
      TriangleVertices unfolded_m = geometry.triangles_m[face];
      for (int mirror = face + 1; mirror + 1 < geometry.order; ++mirror) {
        for (Vec3& vertex_m : unfolded_m) vertex_m = mirrored(vertex_m, geometry.planes[mirror]);
      }
      geometry.unfolded_m[face] = unfolded_m;
    }
    return true;
  }

  const Vec3& exit_source_m(const SequenceGeometry& geometry) {
    return geometry.images_m[geometry.order - 2];
  }

  std::vector<Vec3> clip_to_sequence(const SequenceGeometry& geometry,
                                     std::vector<Vec3> polygon,
                                     double tolerance_m) {
    const Vec3& source_m = exit_source_m(geometry);
    Vec3 previous_normal{};
    double previous_distance_m = 0.0;
    for (int face = 0; face + 1 < geometry.order && polygon.size() >= 3; ++face) {
      const TriangleVertices& reflector_m = geometry.unfolded_m[face];
      Vec3 normal = unit_vector(cross(difference(reflector_m[1], reflector_m[0]),
                                      difference(reflector_m[2], reflector_m[0])));
      double distance_m = dot(difference(reflector_m[0], source_m), normal);
      if (distance_m < 0.0) {
        normal = scaled(normal, -1.0);
        distance_m = -distance_m;
      }
      if (!(distance_m > tolerance_m)) return {};

      // The pyramid from the source through the reflector's three edges.
      for (int edge = 0; edge < 3; ++edge) {
        const Vec3& origin_m = reflector_m[edge];
        Vec3 side = cross(difference(reflector_m[(edge + 1) % 3], origin_m),
                          difference(source_m, origin_m));
        if (!(norm(side) > 0.0)) return {};
        if (dot(difference(reflector_m[(edge + 2) % 3], origin_m), side) < 0.0) {
          side = scaled(side, -1.0);
        }
        polygon = clip_half_space(polygon, origin_m, unit_vector(side), tolerance_m);
      }
      // Beyond the reflector, seen from the source.
      polygon = clip_half_space(polygon, reflector_m[0], normal, tolerance_m);
      // The line from the source crosses the previous reflector's plane first:
      // d_prev / a_prev < d / a with a = (x - source) . n.
      if (face > 0) {
        const Vec3 order_normal =
            difference(scaled(previous_normal, distance_m), scaled(normal, previous_distance_m));
        if (!(norm(order_normal) > 0.0)) return {};
        polygon = clip_half_space(polygon, source_m, unit_vector(order_normal), tolerance_m);
      }
      previous_normal = normal;
      previous_distance_m = distance_m;
    }
    if (polygon.size() < 3) polygon.clear();
    return polygon;
  }

  PathHits image_source_hits(const SequenceGeometry& geometry, const Vec3& exit_m) {
    PathHits hits{};
    hits[geometry.order - 1] = exit_m;
    for (int face = geometry.order - 2; face >= 0; --face) {
      const Vec3& image_m = geometry.images_m[face];
      const double fraction = line_plane_fraction(image_m, hits[face + 1], geometry.planes[face]);
      hits[face] = sum(image_m, scaled(difference(hits[face + 1], image_m), fraction));
    }
    return hits;
  }

  double path_length_m(const SequenceGeometry& geometry, const Vec3& radar_m, const Vec3& exit_m) {
    return norm(difference(exit_m, exit_source_m(geometry))) + norm(difference(radar_m, exit_m));
  }

  bool is_specular_path(const SequenceGeometry& geometry,
                        const Vec3& radar_m,
                        const PathHits& hits,
                        double tolerance_m) {
    for (int face = 0; face < geometry.order; ++face) {
      if (outside_distance_m(hits[face], geometry.triangles_m[face]) > tolerance_m) return false;
      if (face + 1 < geometry.order) {
        const double fraction =
            line_plane_fraction(geometry.images_m[face], hits[face + 1], geometry.planes[face]);
        if (!(fraction >= -kSegmentFractionSlack && fraction <= 1.0 + kSegmentFractionSlack)) {
          return false;
        }
      }
      const Vec3& previous_m = face == 0 ? radar_m : hits[face - 1];
      const Vec3& next_m = face + 1 == geometry.order ? radar_m : hits[face + 1];
      const Vec3& normal = geometry.planes[face].normal;
      const double incoming_side = dot(difference(previous_m, hits[face]), normal);
      const double outgoing_side = dot(difference(next_m, hits[face]), normal);
      if (!(incoming_side * outgoing_side > 0.0)) return false;
    }
    return true;
  }

  double polygon_area_m2(const std::vector<Vec3>& polygon) {
    Vec3 doubled_area{};
    for (std::size_t index = 1; index + 1 < polygon.size(); ++index) {
      doubled_area = sum(doubled_area,
                         cross(difference(polygon[index], polygon[0]),
                               difference(polygon[index + 1], polygon[0])));
    }
    return 0.5 * norm(doubled_area);
  }

  Vec3 polygon_centroid_m(const std::vector<Vec3>& polygon) {
    Vec3 weighted_m{};
    double total_m2 = 0.0;
    for (std::size_t index = 1; index + 1 < polygon.size(); ++index) {
      const double area_m2 = 0.5 * norm(cross(difference(polygon[index], polygon[0]),
                                              difference(polygon[index + 1], polygon[0])));
      const Vec3 centroid_m =
          scaled(sum(sum(polygon[0], polygon[index]), polygon[index + 1]), 1.0 / 3.0);
      weighted_m = sum(weighted_m, scaled(centroid_m, area_m2));
      total_m2 += area_m2;
    }
    return scaled(weighted_m, 1.0 / total_m2);
  }

  namespace transport_helpers {

    using Complex = std::complex<double>;
    // Complex field vector; the dot products below project on real axes, unconjugated.
    using ComplexVector = std::array<Complex, 3>;

    constexpr double kMinimumAxisLength = 1.0e-12;

    Complex dot(const ComplexVector& field, const Vec3& axis) {
      return field[0] * axis[0] + field[1] * axis[1] + field[2] * axis[2];
    }

    ComplexVector scaled(const Vec3& axis, Complex factor) {
      return {factor * axis[0], factor * axis[1], factor * axis[2]};
    }

    ComplexVector sum(const ComplexVector& first, const ComplexVector& second) {
      return {first[0] + second[0], first[1] + second[1], first[2] + second[2]};
    }

    ComplexVector cross(const Vec3& axis, const ComplexVector& field) {
      return {axis[1] * field[2] - axis[2] * field[1],
              axis[2] * field[0] - axis[0] * field[2],
              axis[0] * field[1] - axis[1] * field[0]};
    }

    // A unit vector normal to both the incident ray and the face normal. At normal
    // incidence any axis normal to the ray serves, since Gamma_v carried into the
    // outgoing basis then equals Gamma_h.
    Vec3 incidence_plane_normal(const Vec3& incident, const Vec3& normal) {
      const Vec3 perpendicular = complex_scene::cross(incident, normal);
      if (norm(perpendicular) > kMinimumAxisLength) return unit_vector(perpendicular);
      const Vec3 helper = std::abs(incident[0]) < 0.9 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
      return unit_vector(complex_scene::cross(incident, helper));
    }

    ComplexVector reflected_field(const ComplexVector& field,
                                  const Vec3& incident,
                                  const Vec3& outgoing,
                                  const Vec3& normal,
                                  const Material& material) {
      const Vec3 perpendicular = incidence_plane_normal(incident, normal);
      const Vec3 incident_plane = complex_scene::cross(perpendicular, incident);
      const Vec3 outgoing_plane = complex_scene::cross(perpendicular, outgoing);
      Complex gamma_h{-1.0, 0.0};
      Complex gamma_v{1.0, 0.0};
      if (!material.perfect_conductor) {
        const double cosine = std::clamp(-complex_scene::dot(incident, normal), 0.0, 1.0);
        const Complex permittivity = material.relative_permittivity;
        const Complex root = std::sqrt(permittivity - std::clamp(1.0 - cosine * cosine, 0.0, 1.0));
        gamma_h = (cosine - root) / (cosine + root);
        gamma_v = (permittivity * cosine - root) / (permittivity * cosine + root);
      }
      return sum(scaled(perpendicular, gamma_h * dot(field, perpendicular)),
                 scaled(outgoing_plane, gamma_v * dot(field, incident_plane)));
    }

    bool antenna_axis_impl(const Vec3& toward_radar,
                           const Vec3& up_direction,
                           Polarization polarization,
                           Vec3& axis) {
      const Vec3 horizontal = complex_scene::cross(up_direction, toward_radar);
      const double length = norm(horizontal);
      if (!(length > kMinimumAxisLength)) return false;
      const Vec3 h_axis = complex_scene::scaled(horizontal, 1.0 / length);
      axis = polarization == Polarization::hh ? h_axis : complex_scene::cross(toward_radar, h_axis);
      return true;
    }

    Status transport_factor_impl(const SequenceGeometry& geometry,
                                 const std::vector<const Material*>& face_materials,
                                 const Vec3& radar_m,
                                 const Vec3& up_direction,
                                 const PathHits& hits,
                                 Polarization polarization,
                                 std::complex<double>& factor) {
      Vec3 incident = unit_vector(difference(hits[0], radar_m));
      Vec3 transmit_axis{};
      if (!antenna_axis_impl(complex_scene::scaled(incident, -1.0),
                             up_direction,
                             polarization,
                             transmit_axis)) {
        return failure(
            StatusCode::invalid_argument,
            "SBR: a path's transmit direction is parallel to up_direction (|u x d| <= 1e-12), "
            "so the H/V antenna axes are undefined; the solver refuses such looks");
      }

      ComplexVector field{Complex{transmit_axis[0]},
                          Complex{transmit_axis[1]},
                          Complex{transmit_axis[2]}};
      ComplexVector current{};
      ComplexVector tangential_field{};  // n x E at a non-PEC exit face
      for (int face = 0; face < geometry.order; ++face) {
        Vec3 normal = geometry.planes[face].normal;
        if (complex_scene::dot(normal, incident) > 0.0)
          normal = complex_scene::scaled(normal, -1.0);
        const Vec3 outgoing =
            difference(incident,
                       complex_scene::scaled(normal, 2.0 * complex_scene::dot(incident, normal)));
        const ComplexVector reflected =
            reflected_field(field, incident, outgoing, normal, *face_materials[face]);
        if (face + 1 == geometry.order) {
          current = cross(normal, sum(cross(incident, field), cross(outgoing, reflected)));
          if (!face_materials[face]->perfect_conductor)
            tangential_field = cross(normal, sum(field, reflected));
        } else {
          incident = unit_vector(difference(hits[face + 1], hits[face]));
        }
        field = reflected;
      }

      // Only current transverse to the return direction radiates toward the radar.
      const Vec3 toward_radar = unit_vector(difference(radar_m, hits[geometry.order - 1]));
      Vec3 receive_axis{};
      if (!antenna_axis_impl(toward_radar, up_direction, polarization, receive_axis)) {
        return failure(
            StatusCode::invalid_argument,
            "SBR: a path's receive direction is parallel to up_direction (|u x d| <= 1e-12), "
            "so the H/V antenna axes are undefined; the solver refuses such looks");
      }
      const Complex along = dot(current, toward_radar);
      ComplexVector transverse = sum(current, scaled(toward_radar, -along));
      // M = -n x E radiates -k x M = k x (n x E) toward the radar.
      if (!face_materials[geometry.order - 1]->perfect_conductor)
        transverse = sum(transverse, cross(toward_radar, tangential_field));
      factor = dot(transverse, receive_axis);
      return success();
    }

  }  // namespace transport_helpers

  bool antenna_axis(const Vec3& toward_radar,
                    const Vec3& up_direction,
                    Polarization polarization,
                    Vec3& axis) {
    return transport_helpers::antenna_axis_impl(toward_radar, up_direction, polarization, axis);
  }

  Status transport_factor(const SequenceGeometry& geometry,
                          const std::vector<const Material*>& face_materials,
                          const Vec3& radar_m,
                          const Vec3& up_direction,
                          const PathHits& hits,
                          Polarization polarization,
                          std::complex<double>& factor) {
    return transport_helpers::transport_factor_impl(geometry,
                                                    face_materials,
                                                    radar_m,
                                                    up_direction,
                                                    hits,
                                                    polarization,
                                                    factor);
  }

  namespace {

    using Complex = std::complex<double>;

    // Phase-cell subdivision of the exit triangle: the omitted phase curvature
    // k D^2 / 2 (1 / R_in + 1 / R_out) of a cell of size D stays below kMaximumCellPhaseErrorRad.
    constexpr double kMaximumCellPhaseErrorRad = 0.1;
    constexpr int kMaximumPhaseLevel = 8;
    // Geometry tolerances, as fractions of the mesh's bounding-box diagonal: polygon
    // clipping, the hit-inside-triangle test of an accepted path, and the smallest lit
    // polygon kept (as a fraction of the diagonal squared).
    constexpr double kClipToleranceFraction = 1.0e-10;
    constexpr double kPathToleranceFraction = 1.0e-8;
    constexpr double kMinimumAreaFraction = 1.0e-12;
    // A fan triangle with |e1 x e2| below this fraction of |e1| |e2| (an angle under
    // about 1e-6 rad) is a sliver: its phase gradient is ill-conditioned, so it is
    // integrated by area quadrature, whose error is bounded by its tiny area.
    constexpr double kSliverSineLimit = 1.0e-6;

    struct GeometryTolerances {
      double clip_m;           // polygon clipping
      double path_m;           // hit inside its triangle, for an accepted path
      double minimum_area_m2;  // smallest lit polygon kept
    };

    // One exit cell lit through a sequence, with the specular path through its centroid.
    struct LitCell {
      std::vector<Vec3> polygon_m;
      double area_m2;
      PathHits hits;
      std::size_t first_leg;  // index of the radar -> first-hit leg in the occlusion batch
    };

    struct SequenceCells {
      FaceSequence sequence;
      SequenceGeometry geometry;
      std::vector<LitCell> cells;
    };

    double free_space_wave_number_rad_per_m(double frequency_hz) {
      return 2.0 * curf::kPi * frequency_hz / curf::kSpeedOfLight;
    }

    bool is_finite(const Vec3& value) {
      return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
    }

    GeometryTolerances geometry_tolerances(double diagonal_m) {
      return {kClipToleranceFraction * diagonal_m,
              kPathToleranceFraction * diagonal_m,
              kMinimumAreaFraction * diagonal_m * diagonal_m};
    }

    bool is_finite_path(const ReferencePath& path) {
      return std::isfinite(path.amplitude.real()) && std::isfinite(path.amplitude.imag()) &&
             std::isfinite(path.path_length_m) && is_finite(path.exit_point_m) &&
             is_finite(path.equivalent_point_m);
    }

    // Subdivision level of the exit triangle into 4^level phase cells; -1 when the exit
    // triangle touches the radar or its image (no valid path).
    Status phase_cell_level(const SequenceGeometry& geometry,
                            const Vec3& radar_m,
                            double wave_number_rad_per_m,
                            int& level) {
      const TriangleVertices& exit_m = geometry.triangles_m[geometry.order - 1];
      double longest_edge_m = 0.0;
      double incoming_range_m = std::numeric_limits<double>::infinity();
      double return_range_m = std::numeric_limits<double>::infinity();
      for (int corner = 0; corner < 3; ++corner) {
        longest_edge_m =
            std::max(longest_edge_m, norm(difference(exit_m[(corner + 1) % 3], exit_m[corner])));
        incoming_range_m =
            std::min(incoming_range_m, norm(difference(exit_m[corner], exit_source_m(geometry))));
        return_range_m = std::min(return_range_m, norm(difference(exit_m[corner], radar_m)));
      }
      level = -1;
      if (!(incoming_range_m > 0.0) || !(return_range_m > 0.0)) return success();

      const double phase_error_rad = 0.5 * wave_number_rad_per_m * longest_edge_m * longest_edge_m *
                                     (1.0 / incoming_range_m + 1.0 / return_range_m);
      level = 0;
      double cell_error_rad = phase_error_rad;
      while (cell_error_rad > kMaximumCellPhaseErrorRad && level <= kMaximumPhaseLevel) {
        cell_error_rad *= 0.25;
        ++level;
      }
      if (level > kMaximumPhaseLevel) {
        return failure(StatusCode::work_limit,
                       "SBR: an exit triangle needs more than 4^8 phase cells at this range; "
                       "split the mesh into smaller triangles");
      }
      return success();
    }

    // The exit triangle split level times into four by its edge midpoints.
    std::vector<TriangleVertices> phase_cells(const TriangleVertices& triangle_m, int level) {
      std::vector<TriangleVertices> cells{triangle_m};
      for (int split = 0; split < level; ++split) {
        std::vector<TriangleVertices> children;
        children.reserve(4 * cells.size());
        for (const TriangleVertices& cell : cells) {
          const Vec3 middle_01 = scaled(sum(cell[0], cell[1]), 0.5);
          const Vec3 middle_12 = scaled(sum(cell[1], cell[2]), 0.5);
          const Vec3 middle_20 = scaled(sum(cell[2], cell[0]), 0.5);
          children.push_back({cell[0], middle_01, middle_20});
          children.push_back({middle_01, cell[1], middle_12});
          children.push_back({middle_20, middle_12, cell[2]});
          children.push_back({middle_01, middle_12, middle_20});
        }
        cells = std::move(children);
      }
      return cells;
    }

    Ray segment_ray(const Vec3& origin_m, const Vec3& end_m) {
      const Vec3 span_m = difference(end_m, origin_m);
      const double length_m = norm(span_m);
      return {origin_m, scaled(span_m, 1.0 / length_m), length_m};
    }

    // The N + 1 legs of a path as occlusion rays. Each hit is lifted off its face by
    // offset_m toward the side the path runs on, so no leg touches its own faces. The
    // radar legs keep only their last reach_m next to the mesh: nothing lies farther
    // out, and starting there keeps the float traversal precise for a distant radar.
    void append_leg_rays(const SequenceGeometry& geometry,
                         const Vec3& radar_m,
                         const PathHits& hits,
                         double offset_m,
                         double reach_m,
                         std::vector<Ray>& rays) {
      PathHits lifted_m{};
      for (int face = 0; face < geometry.order; ++face) {
        const Vec3& previous_m = face == 0 ? radar_m : hits[face - 1];
        Vec3 normal = geometry.planes[face].normal;
        if (dot(difference(previous_m, hits[face]), normal) < 0.0) normal = scaled(normal, -1.0);
        lifted_m[face] = sum(hits[face], scaled(normal, offset_m));
      }

      const Ray incoming = segment_ray(radar_m, lifted_m[0]);
      const double incoming_reach_m = std::min(incoming.max_distance_m, reach_m);
      rays.push_back({difference(lifted_m[0], scaled(incoming.direction, incoming_reach_m)),
                      incoming.direction,
                      incoming_reach_m});
      for (int face = 1; face < geometry.order; ++face) {
        rays.push_back(segment_ray(lifted_m[face - 1], lifted_m[face]));
      }
      Ray outgoing = segment_ray(lifted_m[geometry.order - 1], radar_m);
      outgoing.max_distance_m = std::min(outgoing.max_distance_m, reach_m);
      rays.push_back(outgoing);
    }

    // int exp(j phase(x)) dA over a triangle on which the phase is linear and takes
    // vertex_phase_rad at the vertices: Duffy quadrature when the phase spread is small or
    // the triangle is a sliver, the Gordon boundary form otherwise
    // (po/triangle_po_math.hpp).
    Complex linear_phase_integral(const TriangleVertices& vertices_m,
                                  const std::array<double, 3>& vertex_phase_rad) {
      const curf::Vec3 corners_m[3] = {po_detail::sdk_vector(vertices_m[0]),
                                       po_detail::sdk_vector(vertices_m[1]),
                                       po_detail::sdk_vector(vertices_m[2])};
      const curf::Vec3 first_edge_m = curf::subtract(corners_m[1], corners_m[0]);
      const curf::Vec3 second_edge_m = curf::subtract(corners_m[2], corners_m[0]);
      const curf::Vec3 doubled_area_normal = curf::cross(first_edge_m, second_edge_m);
      const double doubled_area_m2 = po_detail::norm(doubled_area_normal);
      if (!(doubled_area_m2 > 0.0)) return {0.0, 0.0};
      const double edge_product_m2 = po_detail::norm(first_edge_m) * po_detail::norm(second_edge_m);
      const bool sliver = doubled_area_m2 < kSliverSineLimit * edge_product_m2;

      // Phases relative to vertex 0 keep the closed form well conditioned.
      const double relative_phase_rad[3] = {0.0,
                                            vertex_phase_rad[1] - vertex_phase_rad[0],
                                            vertex_phase_rad[2] - vertex_phase_rad[0]};
      const double spread_rad =
          std::max({relative_phase_rad[0], relative_phase_rad[1], relative_phase_rad[2]}) -
          std::min({relative_phase_rad[0], relative_phase_rad[1], relative_phase_rad[2]});
      c128 integral{0.0, 0.0};
      if (sliver || spread_rad <= po_detail::kSmallPhaseRad) {
        integral = po_detail::area_quadrature(relative_phase_rad, 0.5 * doubled_area_m2);
      } else {
        // The in-plane gradient G with G . e_i = phase_i - phase_0, from the Gram system
        // of the two edges. Its determinant g11 g22 - g12^2 equals |e1 x e2|^2, which is
        // evaluated without the cancellation.
        const double gram_11 = curf::dot(first_edge_m, first_edge_m);
        const double gram_12 = curf::dot(first_edge_m, second_edge_m);
        const double gram_22 = curf::dot(second_edge_m, second_edge_m);
        const double determinant = doubled_area_m2 * doubled_area_m2;
        const double first_weight =
            (relative_phase_rad[1] * gram_22 - relative_phase_rad[2] * gram_12) / determinant;
        const double second_weight =
            (relative_phase_rad[2] * gram_11 - relative_phase_rad[1] * gram_12) / determinant;
        const curf::Vec3 gradient = po_detail::sum(po_detail::scaled(first_edge_m, first_weight),
                                                   po_detail::scaled(second_edge_m, second_weight));
        integral = po_detail::boundary_integral(
            corners_m,
            relative_phase_rad,
            po_detail::scaled(doubled_area_normal, 1.0 / doubled_area_m2),
            gradient);
      }
      return Complex{integral.real(), integral.imag()} * std::polar(1.0, vertex_phase_rad[0]);
    }

    // int over the polygon of exp(-j k (L(x) - exit_length_m)) dA, with L(x) the length of
    // the specular path through x, linear across each fan triangle.
    Complex lit_polygon_integral(const SequenceGeometry& geometry,
                                 const Vec3& radar_m,
                                 const std::vector<Vec3>& polygon_m,
                                 double exit_length_m,
                                 double wave_number_rad_per_m) {
      std::vector<double> phase_rad(polygon_m.size());
      for (std::size_t corner = 0; corner < polygon_m.size(); ++corner) {
        phase_rad[corner] = -wave_number_rad_per_m *
                            (path_length_m(geometry, radar_m, polygon_m[corner]) - exit_length_m);
      }
      Complex integral{0.0, 0.0};
      for (std::size_t corner = 1; corner + 1 < polygon_m.size(); ++corner) {
        integral += linear_phase_integral({polygon_m[0], polygon_m[corner], polygon_m[corner + 1]},
                                          {phase_rad[0], phase_rad[corner], phase_rad[corner + 1]});
      }
      return integral;
    }

    // The lit exit cells of one sequence, each with its occlusion legs appended to rays.
    void collect_lit_cells(const SequenceGeometry& geometry,
                           const Vec3& radar_m,
                           int level,
                           const GeometryTolerances& tolerances,
                           double offset_m,
                           double reach_m,
                           std::vector<LitCell>& cells,
                           std::vector<Ray>& rays) {
      const TriangleVertices& exit_m = geometry.triangles_m[geometry.order - 1];
      for (const TriangleVertices& cell_m : phase_cells(exit_m, level)) {
        std::vector<Vec3> polygon_m =
            clip_to_sequence(geometry,
                             std::vector<Vec3>(cell_m.begin(), cell_m.end()),
                             tolerances.clip_m);
        if (polygon_m.empty()) continue;
        const double area_m2 = polygon_area_m2(polygon_m);
        if (!(area_m2 > tolerances.minimum_area_m2)) continue;
        const PathHits hits = image_source_hits(geometry, polygon_centroid_m(polygon_m));
        if (!is_specular_path(geometry, radar_m, hits, tolerances.path_m)) continue;
        cells.push_back({std::move(polygon_m), area_m2, hits, rays.size()});
        append_leg_rays(geometry, radar_m, hits, offset_m, reach_m, rays);
      }
    }

    // The path of one sequence from its unblocked cells; found is false when every cell
    // is blocked.
    Status evaluate_path(const TriangleMesh& mesh,
                         const std::vector<Material>& materials,
                         const ReferenceRequest& request,
                         Polarization polarization,
                         const SequenceCells& entry,
                         const std::vector<std::uint8_t>& blocked,
                         bool& found,
                         ReferencePath& path) {
      const SequenceGeometry& geometry = entry.geometry;
      const int order = geometry.order;
      found = false;
      std::vector<const LitCell*> visible;
      for (const LitCell& cell : entry.cells) {
        bool clear = true;
        for (int leg = 0; leg <= order; ++leg) clear = clear && blocked[cell.first_leg + leg] == 0;
        if (clear) visible.push_back(&cell);
      }
      if (visible.empty()) return success();

      // The exit point is the centroid of the largest unblocked cell, inside the lit area.
      const LitCell* largest = *std::max_element(
          visible.begin(),
          visible.end(),
          [](const LitCell* left, const LitCell* right) { return left->area_m2 < right->area_m2; });
      const Vec3& radar_m = request.radar_m;
      const Vec3 exit_m = largest->hits[order - 1];
      const double exit_length_m = path_length_m(geometry, radar_m, exit_m);
      const double wave_number_rad_per_m = free_space_wave_number_rad_per_m(request.frequency_hz);

      std::vector<const Material*> face_materials(order);
      for (int face = 0; face < order; ++face) {
        face_materials[face] =
            &materials[mesh.material_ids[static_cast<std::size_t>(entry.sequence[face])]];
      }

      // S = k / sqrt(4 pi) sum_cells (J_t . rx) w (L/2)^2 / (R_in R_out): the far-field
      // amplitude scaled so a point carrier at L/2 reproduces the 1 / (R_in R_out)
      // spreading of the unfolded path.
      Complex amplitude{0.0, 0.0};
      for (const LitCell* cell : visible) {
        Complex factor;
        const Status status = transport_factor(geometry,
                                               face_materials,
                                               radar_m,
                                               request.up_direction,
                                               cell->hits,
                                               polarization,
                                               factor);
        if (!is_ok(status)) return status;
        const Vec3& cell_exit_m = cell->hits[order - 1];
        const double incoming_range_m = norm(difference(cell_exit_m, exit_source_m(geometry)));
        const double return_range_m = norm(difference(radar_m, cell_exit_m));
        const double spreading =
            0.25 * exit_length_m * exit_length_m / (incoming_range_m * return_range_m);
        amplitude += factor * spreading *
                     lit_polygon_integral(geometry,
                                          radar_m,
                                          cell->polygon_m,
                                          exit_length_m,
                                          wave_number_rad_per_m);
      }
      amplitude *= wave_number_rad_per_m / std::sqrt(4.0 * curf::kPi);

      path.bounce_order = order;
      path.triangles.fill(-1);
      path.hit_points_m.fill(Vec3{});
      for (int face = 0; face < order; ++face) {
        path.triangles[face] = entry.sequence[face];
        path.hit_points_m[face] = largest->hits[face];
      }
      path.path_length_m = exit_length_m;
      path.exit_point_m = exit_m;
      path.equivalent_point_m =
          sum(radar_m, scaled(unit_vector(difference(exit_m, radar_m)), 0.5 * exit_length_m));
      path.amplitude = amplitude;
      found = true;
      return success();
    }

  }  // namespace

  Status evaluate_sequences(const TriangleMesh& mesh,
                            const std::vector<Material>& materials,
                            const ReferenceRequest& request,
                            Polarization polarization,
                            const std::vector<FaceSequence>& sequences,
                            Tracer& tracer,
                            std::vector<ReferencePath>& paths) {
    paths.clear();
    if (mesh.triangles.empty() || sequences.empty()) return success();
    ReferenceRequest unit_request = request;
    unit_request.up_direction = unit_vector(request.up_direction);
    const double offset_m = shadow_ray_offset_m(mesh);
    const BoundingBox box = mesh_bounding_box(mesh);
    const double diagonal_m = norm(difference(box.highest_m, box.lowest_m));
    const double wave_number_rad_per_m = free_space_wave_number_rad_per_m(request.frequency_hz);
    const GeometryTolerances tolerances = geometry_tolerances(diagonal_m);
    const double reach_m = 2.0 * diagonal_m + offset_m;
    std::vector<SequenceCells> entries;
    std::vector<Ray> leg_rays;
    for (const FaceSequence& sequence : sequences) {
      SequenceCells entry;
      entry.sequence = sequence;
      if (!make_sequence_geometry(mesh, sequence, request.radar_m, entry.geometry)) continue;
      int level = 0;
      Status status =
          phase_cell_level(entry.geometry, request.radar_m, wave_number_rad_per_m, level);
      if (!is_ok(status)) return status;
      if (level < 0) continue;
      collect_lit_cells(entry.geometry,
                        request.radar_m,
                        level,
                        tolerances,
                        offset_m,
                        reach_m,
                        entry.cells,
                        leg_rays);
      if (entry.cells.empty()) continue;
      entries.push_back(std::move(entry));
    }
    std::vector<std::uint8_t> blocked;
    if (!leg_rays.empty()) {
      const Status status = tracer.occluded(leg_rays, blocked);
      if (!is_ok(status)) return status;
    }
    for (const SequenceCells& entry : entries) {
      bool found = false;
      ReferencePath path;
      const Status status =
          evaluate_path(mesh, materials, unit_request, polarization, entry, blocked, found, path);
      if (!is_ok(status)) {
        paths.clear();
        return status;
      }
      if (!found) continue;
      if (!is_finite_path(path)) {
        paths.clear();
        return failure(StatusCode::internal,
                       "SBR reference: a path evaluated to a non-finite amplitude or position");
      }
      paths.push_back(path);
    }
    return success();
  }

}  // namespace curf::complex_scene::reference
