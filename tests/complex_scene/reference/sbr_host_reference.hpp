// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Test reference: a host SBR evaluation. Production SBR runs only on the GPU
 *        (sbr/sbr.hpp); the tests compare it with evaluate_sequences.
 *
 * Image sources, the part of the exit face lit through every earlier face, back-projected
 * hit points, vector Fresnel transport, and per phase cell the clipped Gordon integral
 * with leg occlusion. Discovery is not part of the reference: the caller passes the
 * sequences.
 */
#pragma once

#include <array>
#include <complex>
#include <cstdint>
#include <curf/core/status.hpp>
#include <vector>

#include "mesh/geometry.hpp"
#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "po/triangle_po.hpp"
#include "trace/tracer.hpp"

namespace curf::complex_scene::reference {

  constexpr int kMaxBounces = 8;

  // Triangle indices of one ray or path in hit order, -1 padded.
  using FaceSequence = std::array<std::int32_t, kMaxBounces>;

  // Number of leading non-negative entries.
  int sequence_order(const FaceSequence& sequence);

  // By bounce order, then lexicographic by triangle index.
  struct SequenceLess {
    bool operator()(const FaceSequence& left, const FaceSequence& right) const;
  };

  struct Plane {
    Vec3 point_m;
    Vec3 normal;  // unit
  };

  using TriangleVertices = std::array<Vec3, 3>;
  using PathHits = std::array<Vec3, kMaxBounces>;

  // A face sequence of order N >= 2 seen from one radar. Faces are numbered 0..N-1 in
  // hit order; face N-1 is the exit face.
  struct SequenceGeometry {
    int order = 0;
    std::array<TriangleVertices, kMaxBounces> triangles_m{};
    std::array<Plane, kMaxBounces> planes{};  // vertex 0 and the winding normal
    // images_m[k] is the radar mirrored through planes 0..k in turn. The exit leg's
    // source is images_m[N - 2].
    std::array<Vec3, kMaxBounces> images_m{};
    // Face k < N - 1 mirrored through planes k+1..N-2 in turn. In this unfolded frame a
    // specular path is the straight line from images_m[N - 2] to its exit point.
    std::array<TriangleVertices, kMaxBounces> unfolded_m{};
  };

  // False when the sequence has fewer than two faces or a degenerate triangle.
  bool make_sequence_geometry(const TriangleMesh& mesh,
                              const FaceSequence& sequence,
                              const Vec3& radar_m,
                              SequenceGeometry& geometry);

  const Vec3& exit_source_m(const SequenceGeometry& geometry);

  // The part of a convex polygon in the exit plane whose image-source path crosses every
  // earlier face inside its triangle and in sequence order (the ray tube's footprint),
  // as a convex polygon; empty when nothing is left. Points within tolerance_m of a
  // boundary count as inside.
  std::vector<Vec3> clip_to_sequence(const SequenceGeometry& geometry,
                                     std::vector<Vec3> polygon,
                                     double tolerance_m);

  // Hit points of the path that is specular at every face but the last and exits at
  // exit_m: x_k = segment(images_m[k] -> x_(k+1)) intersected with plane k.
  PathHits image_source_hits(const SequenceGeometry& geometry, const Vec3& exit_m);

  // |exit - I_(N-1)| + |radar - exit|, the length of the specular path through exit_m.
  double path_length_m(const SequenceGeometry& geometry, const Vec3& radar_m, const Vec3& exit_m);

  // True when every hit lies inside its triangle within tolerance_m, between its image
  // source and the next hit, and every face (the exit face included, with the return to
  // the radar) has its incoming and outgoing legs strictly on the same side.
  bool is_specular_path(const SequenceGeometry& geometry,
                        const Vec3& radar_m,
                        const PathHits& hits,
                        double tolerance_m);

  // Area and area centroid of a planar convex polygon.
  double polygon_area_m2(const std::vector<Vec3>& polygon);
  Vec3 polygon_centroid_m(const std::vector<Vec3>& polygon);

  Vec3 unit_vector(const Vec3& vector);

  // Axis-aligned bounds of the mesh vertices; mesh.vertices_m must not be empty.
  struct BoundingBox {
    Vec3 lowest_m;
    Vec3 highest_m;
  };
  BoundingBox mesh_bounding_box(const TriangleMesh& mesh);

  // H or V antenna axis for a unit direction d toward the radar and the unit scene
  // vertical u: h = u x d / |u x d|, v = d x h. False when d is parallel to u
  // (|u x d| <= 1e-12).
  bool antenna_axis(const Vec3& toward_radar,
                    const Vec3& up_direction,
                    Polarization polarization,
                    Vec3& axis);

  // (J_t . rx) of the path with unit transmit field along the transmit axis. At each face,
  // with the normal turned toward the incident ray, the field component normal to the
  // incidence plane is scaled by Gamma_h = (c - r) / (c + r) and the in-plane component by
  // Gamma_v = (eps c - r) / (eps c + r), r = sqrt(eps - sin^2), and carried into the
  // outgoing basis; PEC is Gamma_h = -1, Gamma_v = +1. At the exit face
  // J = n x (k_in x E_in + k_out x E_out), k_out specular; its part transverse to the
  // return direction is projected on the receive axis. A non-PEC exit face also radiates
  // M = -n x (E_in + E_out), adding k x (n x (E_in + E_out)). A plate gives 2 cos(theta), so
  // the far-field amplitude of an exit area A with uniform phase is
  // k / sqrt(4 pi) * A * (J_t . rx).
  //
  // face_materials[k] is the material of face k; up_direction is the unit scene
  // vertical. Returns invalid_argument when the transmit or receive direction is
  // parallel to up_direction.
  Status transport_factor(const SequenceGeometry& geometry,
                          const std::vector<const Material*>& face_materials,
                          const Vec3& radar_m,
                          const Vec3& up_direction,
                          const PathHits& hits,
                          Polarization polarization,
                          std::complex<double>& factor);

  struct ReferenceRequest {
    Vec3 radar_m;
    double frequency_hz;
    Vec3 up_direction = {0.0, 0.0, 1.0};  // unit
  };

  // One evaluated face sequence.
  struct ReferencePath {
    int bounce_order;
    std::array<std::int64_t, kMaxBounces> triangles;  // -1 padded
    std::array<Vec3, kMaxBounces> hit_points_m;       // through the largest visible cell
    double path_length_m;
    Vec3 exit_point_m;
    Vec3 equivalent_point_m;  // radar + (L/2) unit(exit - radar)
    std::complex<double> amplitude;
  };

  // The host evaluation of each sequence (order >= 2) seen from request.radar_m:
  // phase cells of the exit triangle clipped to the sequence, accepted when the path
  // through the cell centroid is specular and its legs are unblocked (tracer.occluded),
  // then transport and the Gordon integral. paths holds the sequences with a visible cell,
  // in input order. invalid_argument when a lit path's transmit or receive direction is
  // parallel to up_direction; work_limit when an exit triangle needs more than 4^8 cells;
  // internal for a non-finite path. tracer must be built from mesh.
  Status evaluate_sequences(const TriangleMesh& mesh,
                            const std::vector<Material>& materials,
                            const ReferenceRequest& request,
                            Polarization polarization,
                            const std::vector<FaceSequence>& sequences,
                            Tracer& tracer,
                            std::vector<ReferencePath>& paths);

}  // namespace curf::complex_scene::reference
