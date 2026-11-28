// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GPU checks of the OptiX tracer. First hits of seeded rays are compared with a
// double-precision Moller-Trumbore reference: per procedural mesh, from near-surface
// origins, with clipping, across rebuilds, through the device API on a non-blocking
// stream and on a far-posed mesh. Occlusion of a plate behind a plate is compared with
// its analytic shadow, and invalid rays must be rejected. The first argument names the
// check; ctest registers each as complex_scene.trace.<check>.

#include <functional>
#include <iterator>
#include <map>

#include "mesh/mesh.hpp"
#include "mesh/procedural.hpp"
#include "test_support.hpp"
#include "trace/tracer.hpp"

namespace {

  namespace cs = curf::complex_scene;
  namespace support = complex_scene_test;
  using complex_scene_test::CheckLog;
  using complex_scene_test::Triangle;
  using complex_scene_test::Vec3;

  constexpr int kRayCount = 10000;
  constexpr double kDistanceRelativeTolerance = 1e-5;
  constexpr double kEdgeMarginM = 1e-6;

  // The tracer traverses a float GAS but refines t, u and v against the mesh's exact
  // double vertices, so the reference intersects those same double vertices. Traversal
  // in float can still pick a neighbor within float rounding of an edge, which the edge
  // margin excludes. The seeded rays are float-representable, so float traversal and
  // the double refinement see the same ray.
  std::vector<Triangle> exact_triangles(const cs::TriangleMesh& mesh) {
    return support::mesh_triangles(mesh);
  }

  struct BoundingSphere {
    Vec3 center_m;
    double radius_m;
  };

  BoundingSphere bounding_sphere(const cs::TriangleMesh& mesh) {
    Vec3 minimum{1e300, 1e300, 1e300};
    Vec3 maximum{-1e300, -1e300, -1e300};
    for (const Vec3& vertex : mesh.vertices_m) {
      for (int axis = 0; axis < 3; ++axis) {
        minimum[axis] = std::min(minimum[axis], vertex[axis]);
        maximum[axis] = std::max(maximum[axis], vertex[axis]);
      }
    }
    const Vec3 center = support::scale(support::add(minimum, maximum), 0.5);
    double radius = 0.0;
    for (const Vec3& vertex : mesh.vertices_m) {
      radius = std::max(radius, support::length(support::subtract(vertex, center)));
    }
    return {center, radius};
  }

  // Origins on a sphere of twice the bounding radius, aimed at uniform points in a
  // ball 1.2 times the bounding radius, so most rays hit and some miss.
  std::vector<cs::Ray> seeded_rays(const BoundingSphere& bounds, std::uint64_t seed) {
    support::SeededGenerator generator(seed);
    std::vector<cs::Ray> rays;
    rays.reserve(kRayCount);
    for (int index = 0; index < kRayCount; ++index) {
      const Vec3 offset = support::scale(generator.unit_vector(), 2.0 * bounds.radius_m);
      const Vec3 origin = support::round_to_float(support::add(bounds.center_m, offset));
      const Vec3 target = generator.point_in_ball(bounds.center_m, 1.2 * bounds.radius_m);
      const Vec3 direction =
          support::round_to_float(support::unit(support::subtract(target, origin)));
      rays.push_back({origin, direction, 100.0 * bounds.radius_m});
    }
    return rays;
  }

  int first_hit(const std::string& name, const cs::TriangleMesh& mesh, std::uint64_t seed) {
    CheckLog log("complex_scene.trace.first_hit_" + name);
    cs::Tracer tracer;
    if (!log.status_ok("build", tracer.build(mesh))) {
      return log.finish();
    }
    const std::vector<cs::Ray> rays = seeded_rays(bounding_sphere(mesh), seed);
    std::vector<cs::Hit> hits;
    if (!log.status_ok("trace", tracer.trace(rays, hits))) {
      return log.finish();
    }
    if (!log.equal("hit count", static_cast<std::int64_t>(hits.size()), kRayCount)) {
      return log.finish();
    }

    const std::vector<Triangle> triangles = exact_triangles(mesh);
    std::int64_t excluded = 0;
    std::int64_t compared_hits = 0;
    std::int64_t compared_misses = 0;
    std::int64_t id_mismatches = 0;
    double worst_distance_error = 0.0;
    double worst_cosine = 1.0;
    std::int64_t worst_ray = -1;
    for (int index = 0; index < kRayCount; ++index) {
      const cs::Ray& ray = rays[index];
      const support::ReferenceHit expected = support::reference_first_hit(triangles,
                                                                          ray.origin_m,
                                                                          ray.direction,
                                                                          ray.max_distance_m,
                                                                          kEdgeMarginM);
      if (expected.near_edge) {
        ++excluded;
        continue;
      }
      if (hits[index].triangle != expected.triangle) {
        if (id_mismatches < 5) {
          log.note("ray " + std::to_string(index) + ": triangle " +
                   std::to_string(hits[index].triangle) + " expected " +
                   std::to_string(expected.triangle));
        }
        ++id_mismatches;
        continue;
      }
      if (expected.triangle < 0) {
        ++compared_misses;
        continue;
      }
      ++compared_hits;
      const double error = std::abs(hits[index].distance_m - expected.distance) / expected.distance;
      if (error > worst_distance_error) {
        worst_distance_error = error;
        worst_ray = index;
        const Vec3 normal = support::winding_normal(triangles[expected.triangle]);
        worst_cosine = std::abs(support::dot(normal, support::unit(ray.direction)));
      }
    }

    log.note(std::to_string(mesh.triangles.size()) + " triangles; " +
             std::to_string(compared_hits) + " hits and " + std::to_string(compared_misses) +
             " misses compared; " + std::to_string(excluded) + " rays within " +
             std::to_string(kEdgeMarginM) + " m of an edge excluded");
    if (worst_ray >= 0) {
      log.note("worst distance error at ray " + std::to_string(worst_ray) +
               ", |n.d| = " + std::to_string(worst_cosine));
    }
    log.at_least("rays compared with a hit", static_cast<double>(compared_hits), 0.1 * kRayCount);
    log.equal("triangle ID mismatches (exact; -1 = miss)", id_mismatches, 0);
    log.at_most("max relative first-hit distance error",
                worst_distance_error,
                kDistanceRelativeTolerance);
    return log.finish();
  }

  cs::TriangleMesh translated(cs::TriangleMesh mesh, const Vec3& offset_m) {
    for (Vec3& vertex : mesh.vertices_m) {
      vertex = support::add(vertex, offset_m);
    }
    return mesh;
  }

  cs::TriangleMesh concatenated(const cs::TriangleMesh& first, const cs::TriangleMesh& second) {
    cs::TriangleMesh mesh = first;
    const auto offset = static_cast<std::uint32_t>(first.vertices_m.size());
    mesh.vertices_m.insert(mesh.vertices_m.end(),
                           second.vertices_m.begin(),
                           second.vertices_m.end());
    for (const std::array<std::uint32_t, 3>& triangle : second.triangles) {
      mesh.triangles.push_back({triangle[0] + offset, triangle[1] + offset, triangle[2] + offset});
    }
    mesh.material_ids.insert(mesh.material_ids.end(),
                             second.material_ids.begin(),
                             second.material_ids.end());
    return mesh;
  }

  // Front plate: 1 m x 1 m at z = 0. Back plate: 2 m x 2 m at z = -1. Rays start at
  // z = +5 and pass through grid points c on z = 0 that keep 0.05 m from the front
  // plate's edges, toward the back plate. Analytic expectation:
  //   occluded(max = 0.9999 |T - O|)  blocked iff |c_x| < 0.5 and |c_y| < 0.5
  //   occluded(max = 0.5 |c - O|)     never blocked (the ray stops before z = 0)
  //   trace                           front-plate triangle iff c is inside, else back plate
  int occlusion() {
    CheckLog log("complex_scene.trace.occlusion");
    const cs::TriangleMesh front = cs::make_plate(1.0, 1.0, 2);
    const cs::TriangleMesh back = translated(cs::make_plate(2.0, 2.0, 2), {0.0, 0.0, -1.0});
    const cs::TriangleMesh mesh = concatenated(front, back);
    const auto front_count = static_cast<std::int64_t>(front.triangles.size());

    std::vector<cs::Ray> long_rays;
    std::vector<cs::Ray> short_rays;
    std::vector<bool> expected_blocked;
    const std::array<Vec3, 3> origins{Vec3{0.0, 0.0, 5.0},
                                      Vec3{0.75, -0.5, 5.0},
                                      Vec3{-1.25, 0.25, 5.0}};
    for (const Vec3& origin : origins) {
      for (int ix = 0; ix < 20; ++ix) {
        for (int iy = 0; iy < 20; ++iy) {
          // Crossing points -0.95, -0.85, ..., 0.95: never within 0.05 m of |x| = 0.5.
          const Vec3 crossing{-0.95 + 0.1 * ix, -0.95 + 0.1 * iy, 0.0};
          const Vec3 direction = support::unit(support::subtract(crossing, origin));
          // The ray meets z = -1 at 6/5 of the distance to z = 0.
          const double crossing_distance = support::length(support::subtract(crossing, origin));
          const Vec3 back_point =
              support::add(origin, support::scale(direction, 1.2 * crossing_distance));
          if (std::abs(back_point[0]) >= 0.95 || std::abs(back_point[1]) >= 0.95) {
            continue;  // keep every ray on the back plate, away from its edges
          }
          long_rays.push_back({origin, direction, 0.9999 * 1.2 * crossing_distance});
          short_rays.push_back({origin, direction, 0.5 * crossing_distance});
          expected_blocked.push_back(std::abs(crossing[0]) < 0.5 && std::abs(crossing[1]) < 0.5);
        }
      }
    }

    cs::Tracer tracer;
    if (!log.status_ok("build", tracer.build(mesh))) {
      return log.finish();
    }
    std::vector<std::uint8_t> blocked_long;
    std::vector<std::uint8_t> blocked_short;
    if (!log.status_ok("occluded (to the back plate)", tracer.occluded(long_rays, blocked_long)) ||
        !log.status_ok("occluded (stopping short)", tracer.occluded(short_rays, blocked_short))) {
      return log.finish();
    }
    std::vector<cs::Ray> trace_rays = long_rays;
    for (cs::Ray& ray : trace_rays) {
      ray.max_distance_m = 100.0;
    }
    std::vector<cs::Hit> hits;
    if (!log.status_ok("trace", tracer.trace(trace_rays, hits))) {
      return log.finish();
    }

    const auto ray_count = static_cast<std::int64_t>(long_rays.size());
    const bool counts_match =
        log.equal("occluded result count", std::ssize(blocked_long), ray_count) &&
        log.equal("short result count", std::ssize(blocked_short), ray_count) &&
        log.equal("trace result count", std::ssize(hits), ray_count);
    if (!counts_match) {
      return log.finish();
    }
    std::int64_t blocked_expected = 0;
    std::int64_t long_mismatches = 0;
    std::int64_t short_mismatches = 0;
    std::int64_t trace_mismatches = 0;
    for (std::int64_t index = 0; index < ray_count; ++index) {
      blocked_expected += expected_blocked[index] ? 1 : 0;
      long_mismatches += (blocked_long[index] != 0) != expected_blocked[index] ? 1 : 0;
      short_mismatches += blocked_short[index] != 0 ? 1 : 0;
      const bool on_front = hits[index].triangle >= 0 && hits[index].triangle < front_count;
      const bool on_back = hits[index].triangle >= front_count;
      trace_mismatches += (expected_blocked[index] ? on_front : on_back) ? 0 : 1;
    }
    log.note(std::to_string(ray_count) + " rays, " + std::to_string(blocked_expected) +
             " expected blocked");
    log.equal("occluded mismatches (exact)", long_mismatches, 0);
    log.equal("rays stopping before the front plate reported blocked", short_mismatches, 0);
    log.equal("nearest-hit plate mismatches (exact)", trace_mismatches, 0);
    return log.finish();
  }

  // ---- Robustness checks: near-surface origins, clipping and barycentrics, rebuild,
  // ---- the device API, a far-posed mesh, and ray validation ----

  // Tracer contract: a hit is a double t in (0, max]. An origin exactly on a facet has a
  // double t of rounding size (~1e-16 m / |n.d|) for that facet, of either sign, so the
  // facet is skipped (t <= 0) or reported at t <= kSelfHitToleranceM; both are allowed.
  constexpr double kSelfHitToleranceM = 1e-9;
  constexpr double kSurfaceOffsetM = 1e-6;
  // A far-posed mesh: GAS vertices at |x| ~ 5.8 km round to 2^-11 m = 4.9e-4 m in float.
  constexpr double kFarEdgeMarginM = 2e-3;
  constexpr double kFarDistanceToleranceM = 1e-7;

  // As seeded_rays, with a ray count and optionally double (not float-rounded) rays.
  std::vector<cs::Ray> seeded_ray_set(const BoundingSphere& bounds,
                                      std::uint64_t seed,
                                      int count,
                                      bool float_rounded) {
    support::SeededGenerator generator(seed);
    std::vector<cs::Ray> rays;
    rays.reserve(count);
    for (int index = 0; index < count; ++index) {
      const Vec3 offset = support::scale(generator.unit_vector(), 2.0 * bounds.radius_m);
      Vec3 origin = support::add(bounds.center_m, offset);
      const Vec3 target = generator.point_in_ball(bounds.center_m, 1.2 * bounds.radius_m);
      Vec3 direction = support::unit(support::subtract(target, origin));
      if (float_rounded) {
        origin = support::round_to_float(origin);
        direction = support::round_to_float(direction);
      }
      rays.push_back({origin, direction, 100.0 * bounds.radius_m});
    }
    return rays;
  }

  struct HitComparison {
    std::int64_t compared_hits = 0;
    std::int64_t compared_misses = 0;
    std::int64_t excluded = 0;
    std::int64_t id_mismatches = 0;
    double worst_relative_distance = 0.0;
    double worst_absolute_distance_m = 0.0;
  };

  // surface_triangles[i], when given and >= 0, is the facet ray i starts exactly on:
  // a hit on it with t <= kSelfHitToleranceM is allowed (counted), and otherwise the
  // ray is compared with the reference that skips that facet.
  HitComparison compare_with_reference(CheckLog& log,
                                       const std::string& label,
                                       const std::vector<Triangle>& triangles,
                                       const std::vector<cs::Ray>& rays,
                                       const std::vector<cs::Hit>& hits,
                                       double edge_margin_m,
                                       const std::vector<std::int64_t>& surface_triangles = {}) {
    HitComparison result;
    std::int64_t self_hits = 0;
    for (std::size_t index = 0; index < rays.size(); ++index) {
      const cs::Ray& ray = rays[index];
      const std::int64_t surface = surface_triangles.empty() ? -1 : surface_triangles[index];
      if (surface >= 0 && hits[index].triangle == surface &&
          hits[index].distance_m <= kSelfHitToleranceM) {
        ++self_hits;
        continue;
      }
      const support::ReferenceHit expected = support::reference_first_hit(triangles,
                                                                          ray.origin_m,
                                                                          ray.direction,
                                                                          ray.max_distance_m,
                                                                          edge_margin_m,
                                                                          surface);
      if (expected.near_edge) {
        ++result.excluded;
        continue;
      }
      if (hits[index].triangle != expected.triangle) {
        if (result.id_mismatches < 5) {
          log.note(label + " ray " + std::to_string(index) + ": triangle " +
                   std::to_string(hits[index].triangle) + " (t " +
                   std::to_string(hits[index].distance_m) + ") expected " +
                   std::to_string(expected.triangle) + " (t " + std::to_string(expected.distance) +
                   ")");
        }
        ++result.id_mismatches;
        continue;
      }
      if (expected.triangle < 0) {
        ++result.compared_misses;
        continue;
      }
      ++result.compared_hits;
      const double error_m = std::abs(hits[index].distance_m - expected.distance);
      result.worst_absolute_distance_m = std::max(result.worst_absolute_distance_m, error_m);
      result.worst_relative_distance =
          std::max(result.worst_relative_distance, error_m / expected.distance);
    }
    log.note(label + ": " + std::to_string(result.compared_hits) + " hits and " +
             std::to_string(result.compared_misses) + " misses compared, " +
             std::to_string(result.excluded) + " near-edge rays excluded, " +
             std::to_string(self_hits) + " allowed on-surface self-hits");
    log.equal(label + " triangle ID mismatches (exact; -1 = miss)", result.id_mismatches, 0);
    return result;
  }

  // trace and occluded on the same rays; every ray must agree (hit within max <=> blocked).
  bool trace_and_occlude(CheckLog& log,
                         const std::string& label,
                         cs::Tracer& tracer,
                         const std::vector<cs::Ray>& rays,
                         std::vector<cs::Hit>& hits,
                         std::vector<std::uint8_t>& blocked) {
    if (!log.status_ok(label + " trace", tracer.trace(rays, hits)) ||
        !log.status_ok(label + " occluded", tracer.occluded(rays, blocked)) ||
        !log.equal(label + " hit count", std::ssize(hits), std::ssize(rays)) ||
        !log.equal(label + " occluded count", std::ssize(blocked), std::ssize(rays))) {
      return false;
    }
    std::int64_t disagreements = 0;
    for (std::size_t index = 0; index < rays.size(); ++index) {
      disagreements += (hits[index].triangle >= 0) != (blocked[index] != 0) ? 1 : 0;
    }
    log.equal(label + " trace/occluded disagreements (exact)", disagreements, 0);
    return true;
  }

  // Rays from a facet's centroid, and from 1e-6 m outside and inside it, pointing away
  // from the mesh and across it (toward another facet's centroid behind the start
  // plane). With the tracer contract (hit = double t in (0, max]):
  //   away,   outside -> miss (convex mesh);   away,   inside  -> its own facet
  //   across, inside  -> the far facet;        across, outside -> its own facet
  //   on the facet    -> as without that facet, or that facet at t <= kSelfHitToleranceM
  void convex_near_surface(CheckLog& log,
                           const std::string& name,
                           const cs::TriangleMesh& mesh,
                           std::uint64_t seed) {
    cs::Tracer tracer;
    if (!log.status_ok(name + " build", tracer.build(mesh))) {
      return;
    }
    const std::vector<Triangle> triangles = exact_triangles(mesh);
    support::SeededGenerator generator(seed);
    std::vector<cs::Ray> rays;
    std::vector<std::int64_t> surface_triangles;
    for (int sample = 0; sample < 300; ++sample) {
      const std::size_t start_index = generator.next() % triangles.size();
      const Triangle& start = triangles[start_index];
      const Vec3 centroid = support::triangle_centroid(start);
      const Vec3 normal = support::winding_normal(start);
      Vec3 away = generator.unit_vector();
      while (std::abs(support::dot(away, normal)) < 0.05) {
        away = generator.unit_vector();
      }
      if (support::dot(away, normal) < 0.0) {
        away = support::scale(away, -1.0);
      }
      Vec3 across{0.0, 0.0, 0.0};
      while (true) {
        const Triangle& target = triangles[generator.next() % triangles.size()];
        const Vec3 toward = support::subtract(support::triangle_centroid(target), centroid);
        if (support::dot(toward, normal) < -0.05 * support::length(toward)) {
          across = support::unit(toward);
          break;
        }
      }
      for (const double offset_m : {-kSurfaceOffsetM, 0.0, kSurfaceOffsetM}) {
        const Vec3 origin = support::add(centroid, support::scale(normal, offset_m));
        rays.push_back({origin, away, 100.0});
        rays.push_back({origin, across, 100.0});
        const std::int64_t surface = offset_m == 0.0 ? static_cast<std::int64_t>(start_index) : -1;
        surface_triangles.insert(surface_triangles.end(), 2, surface);
      }
    }

    std::vector<cs::Hit> hits;
    std::vector<std::uint8_t> blocked;
    if (!trace_and_occlude(log, name, tracer, rays, hits, blocked)) {
      return;
    }
    const HitComparison comparison =
        compare_with_reference(log, name, triangles, rays, hits, kEdgeMarginM, surface_triangles);
    log.at_most(name + " max relative distance error",
                comparison.worst_relative_distance,
                kDistanceRelativeTolerance);
  }

  // From the centroid of a triangle on one dihedral plate toward the centroid of a
  // triangle on the other: the hit is on the other plate, or (tracer contract) the start
  // facet itself at t <= kSelfHitToleranceM when its rounded double t is positive.
  void plate_to_plate(CheckLog& log) {
    const cs::TriangleMesh mesh = cs::make_dihedral(1.0, 0.5, 4);
    cs::Tracer tracer;
    if (!log.status_ok("dihedral build", tracer.build(mesh))) {
      return;
    }
    const std::vector<Triangle> triangles = exact_triangles(mesh);
    std::vector<std::size_t> floor;
    std::vector<std::size_t> wall;
    for (std::size_t index = 0; index < triangles.size(); ++index) {
      (support::winding_normal(triangles[index])[2] > 0.5 ? floor : wall).push_back(index);
    }
    support::SeededGenerator generator(211);
    std::vector<cs::Ray> rays;
    std::vector<Vec3> target_normals;
    std::vector<std::int64_t> surface_triangles;
    for (int sample = 0; sample < 400; ++sample) {
      const bool from_floor = sample % 2 == 0;
      const std::vector<std::size_t>& starts = from_floor ? floor : wall;
      const std::vector<std::size_t>& targets = from_floor ? wall : floor;
      const std::size_t start_index = starts[generator.next() % starts.size()];
      const Triangle& start = triangles[start_index];
      const Triangle& target = triangles[targets[generator.next() % targets.size()]];
      const Vec3 origin = support::triangle_centroid(start);
      const Vec3 direction =
          support::unit(support::subtract(support::triangle_centroid(target), origin));
      rays.push_back({origin, direction, 100.0});
      target_normals.push_back(support::winding_normal(target));
      surface_triangles.push_back(static_cast<std::int64_t>(start_index));
    }

    std::vector<cs::Hit> hits;
    std::vector<std::uint8_t> blocked;
    if (!trace_and_occlude(log, "dihedral plate to plate", tracer, rays, hits, blocked)) {
      return;
    }
    std::int64_t off_target_plate = 0;
    for (std::size_t index = 0; index < rays.size(); ++index) {
      const bool self_hit = hits[index].triangle == surface_triangles[index] &&
                            hits[index].distance_m <= kSelfHitToleranceM;
      const bool on_target_plate =
          hits[index].triangle >= 0 &&
          support::dot(support::winding_normal(triangles[hits[index].triangle]),
                       target_normals[index]) > 0.5;
      off_target_plate += on_target_plate || self_hit ? 0 : 1;
    }
    log.equal("dihedral plate to plate: hits neither on the other plate nor allowed self-hits",
              off_target_plate,
              0);
    compare_with_reference(log,
                           "dihedral plate to plate",
                           triangles,
                           rays,
                           hits,
                           kEdgeMarginM,
                           surface_triangles);
  }

  int near_surface_origins() {
    CheckLog log("complex_scene.trace.near_surface_origins");
    convex_near_surface(log, "box", cs::make_box(1.0, 0.6, 0.4), 201);
    convex_near_surface(log, "sphere", cs::make_sphere(0.5, 3), 202);
    plate_to_plate(log);
    return log.finish();
  }

  // max_distance clips trace and occluded, and the float barycentrics reproduce the
  // hit point. A float barycentric is within 2^-24 of the exact (double-refined) one, so
  // the point it rebuilds from the double vertices is within 2^-24 (|b - a| + |c - a|) of
  // origin + t d; the bound below doubles that and adds 1e-9 |x| for the double distance.
  void clipping_and_barycentrics(CheckLog& log,
                                 const std::string& name,
                                 const cs::TriangleMesh& mesh,
                                 std::uint64_t seed) {
    cs::Tracer tracer;
    if (!log.status_ok(name + " build", tracer.build(mesh))) {
      return;
    }
    const std::vector<Triangle> triangles = exact_triangles(mesh);
    const std::vector<cs::Ray> rays = seeded_ray_set(bounding_sphere(mesh), seed, 5000, true);
    std::vector<cs::Hit> hits;
    std::vector<std::uint8_t> blocked;
    if (!trace_and_occlude(log, name, tracer, rays, hits, blocked)) {
      return;
    }

    double worst_barycentric = 0.0;
    double worst_point_excess = -1e300;  // max of (|error| - bound); <= 0 passes
    std::vector<cs::Ray> half_rays;
    std::vector<cs::Ray> short_rays;
    std::vector<cs::Ray> long_rays;
    std::vector<std::int64_t> long_expected;
    std::int64_t grazing = 0;
    for (std::size_t index = 0; index < rays.size(); ++index) {
      const cs::Ray& ray = rays[index];
      const support::ReferenceHit expected = support::reference_first_hit(triangles,
                                                                          ray.origin_m,
                                                                          ray.direction,
                                                                          ray.max_distance_m,
                                                                          kEdgeMarginM);
      if (expected.near_edge || expected.triangle < 0 ||
          hits[index].triangle != expected.triangle) {
        continue;  // ID and miss agreement is the first_hit checks' job
      }
      const cs::Hit& hit = hits[index];
      const Triangle& vertices = triangles[expected.triangle];
      worst_barycentric =
          std::max({worst_barycentric,
                    std::abs(static_cast<double>(hit.barycentric_u) - expected.barycentric_u),
                    std::abs(static_cast<double>(hit.barycentric_v) - expected.barycentric_v)});
      const Vec3 edge1 = support::subtract(vertices[1], vertices[0]);
      const Vec3 edge2 = support::subtract(vertices[2], vertices[0]);
      const Vec3 rebuilt =
          support::add(vertices[0],
                       support::add(support::scale(edge1, static_cast<double>(hit.barycentric_u)),
                                    support::scale(edge2, static_cast<double>(hit.barycentric_v))));
      const Vec3 on_ray = support::add(ray.origin_m, support::scale(ray.direction, hit.distance_m));
      const double bound = 0x1.0p-23 * (support::length(edge1) + support::length(edge2)) +
                           1e-9 * support::length(on_ray);
      worst_point_excess =
          std::max(worst_point_excess, support::length(support::subtract(rebuilt, on_ray)) - bound);

      half_rays.push_back({ray.origin_m, ray.direction, 0.5 * expected.distance});
      const double cosine =
          std::abs(support::dot(support::winding_normal(vertices), support::unit(ray.direction)));
      if (cosine < 0.01) {
        ++grazing;
        continue;
      }
      short_rays.push_back({ray.origin_m, ray.direction, (1.0 - 1e-4) * expected.distance});
      long_rays.push_back({ray.origin_m, ray.direction, (1.0 + 1e-4) * expected.distance});
      long_expected.push_back(expected.triangle);
    }
    log.note(name + ": " + std::to_string(half_rays.size()) + " hits checked, " +
             std::to_string(grazing) + " grazing (|n.d| < 0.01) skipped at the clip boundary");
    log.at_most(name + " max |barycentric - reference|", worst_barycentric, 0x1.0p-23);
    log.at_most(name + " max (|rebuilt point - (o + t d)| - bound) (m)", worst_point_excess, 0.0);

    std::vector<cs::Hit> clipped_hits;
    std::vector<std::uint8_t> clipped_blocked;
    std::int64_t wrong = 0;
    if (trace_and_occlude(log,
                          name + " max = t/2",
                          tracer,
                          half_rays,
                          clipped_hits,
                          clipped_blocked)) {
      wrong = 0;
      for (std::size_t index = 0; index < half_rays.size(); ++index) {
        wrong += clipped_hits[index].triangle >= 0 || clipped_blocked[index] != 0 ? 1 : 0;
      }
      log.equal(name + " max = t/2: hits or blocked (expected none)", wrong, 0);
    }
    if (trace_and_occlude(log,
                          name + " max = (1 - 1e-4) t",
                          tracer,
                          short_rays,
                          clipped_hits,
                          clipped_blocked)) {
      wrong = 0;
      for (std::size_t index = 0; index < short_rays.size(); ++index) {
        wrong += clipped_hits[index].triangle >= 0 || clipped_blocked[index] != 0 ? 1 : 0;
      }
      log.equal(name + " max = (1 - 1e-4) t: hits or blocked (expected none)", wrong, 0);
    }
    if (trace_and_occlude(log,
                          name + " max = (1 + 1e-4) t",
                          tracer,
                          long_rays,
                          clipped_hits,
                          clipped_blocked)) {
      wrong = 0;
      for (std::size_t index = 0; index < long_rays.size(); ++index) {
        wrong += clipped_hits[index].triangle != long_expected[index] || clipped_blocked[index] == 0
                     ? 1
                     : 0;
      }
      log.equal(name + " max = (1 + 1e-4) t: wrong triangle or not blocked", wrong, 0);
    }
  }

  int max_distance_and_barycentrics() {
    CheckLog log("complex_scene.trace.max_distance_and_barycentrics");
    clipping_and_barycentrics(log, "dihedral", cs::make_dihedral(1.0, 0.5, 4), 301);
    clipping_and_barycentrics(log, "sphere", cs::make_sphere(0.5, 3), 302);
    return log.finish();
  }

  // One tracer rebuilt A (small) -> B (larger) -> C (smaller) -> empty -> A: every
  // result matches the reference for the mesh built at that moment.
  int rebuild() {
    CheckLog log("complex_scene.trace.rebuild");
    struct Step {
      std::string name;
      cs::TriangleMesh mesh;
      std::uint64_t seed;
    };
    const std::vector<Step> steps{
        {"A plate", cs::make_plate(1.0, 0.6, 4), 401},
        {"B sphere", cs::make_sphere(0.5, 4), 402},
        {"C box", cs::make_box(1.0, 0.6, 0.4), 403},
        {"empty", cs::TriangleMesh{}, 404},
        {"A plate again", cs::make_plate(1.0, 0.6, 4), 405},
    };
    cs::Tracer tracer;
    for (const Step& step : steps) {
      log.note(step.name + ": " + std::to_string(step.mesh.triangles.size()) + " triangles");
      if (!log.status_ok(step.name + " build", tracer.build(step.mesh))) {
        continue;
      }
      const BoundingSphere bounds = step.mesh.vertices_m.empty()
                                        ? BoundingSphere{{0.0, 0.0, 0.0}, 0.6}
                                        : bounding_sphere(step.mesh);
      const std::vector<cs::Ray> rays = seeded_ray_set(bounds, step.seed, 2000, true);
      std::vector<cs::Hit> hits;
      std::vector<std::uint8_t> blocked;
      if (!trace_and_occlude(log, step.name, tracer, rays, hits, blocked)) {
        continue;
      }
      const std::vector<Triangle> triangles = exact_triangles(step.mesh);
      const HitComparison comparison =
          compare_with_reference(log, step.name, triangles, rays, hits, kEdgeMarginM);
      log.at_most(step.name + " max relative distance error",
                  comparison.worst_relative_distance,
                  kDistanceRelativeTolerance);
      if (step.mesh.triangles.empty()) {
        std::int64_t reported = 0;
        for (std::size_t index = 0; index < rays.size(); ++index) {
          reported += hits[index].triangle != -1 || blocked[index] != 0 ? 1 : 0;
        }
        log.equal("empty mesh: hits or blocked rays (expected none)", reported, 0);
      }
    }
    return log.finish();
  }

  bool cuda_ok(CheckLog& log, const std::string& what, cudaError_t error) {
    return log.is_true(what, error == cudaSuccess, cudaGetErrorString(error));
  }

  // trace_device and occluded_device on a caller-created non-blocking stream give the
  // same bytes as the host API, which is itself checked against the reference.
  int device_stream() {
    CheckLog log("complex_scene.trace.device_stream");
    const cs::TriangleMesh mesh = cs::make_dihedral(1.0, 0.5, 4);
    cs::Tracer tracer;
    if (!log.status_ok("build", tracer.build(mesh))) {
      return log.finish();
    }
    const std::vector<cs::Ray> rays = seeded_ray_set(bounding_sphere(mesh), 501, kRayCount, true);
    std::vector<cs::Hit> host_hits;
    std::vector<std::uint8_t> host_blocked;
    if (!trace_and_occlude(log, "host", tracer, rays, host_hits, host_blocked)) {
      return log.finish();
    }
    const HitComparison comparison =
        compare_with_reference(log, "host", exact_triangles(mesh), rays, host_hits, kEdgeMarginM);
    log.at_most("host max relative distance error",
                comparison.worst_relative_distance,
                kDistanceRelativeTolerance);

    cudaStream_t stream = nullptr;
    cs::Ray* device_rays = nullptr;
    cs::Hit* device_hits = nullptr;
    std::uint8_t* device_blocked = nullptr;
    const std::size_t count = rays.size();
    std::vector<cs::Hit> hits(count);
    std::vector<std::uint8_t> blocked(count);
    bool ok =
        cuda_ok(log,
                "create non-blocking stream",
                cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) &&
        cuda_ok(log,
                "allocate rays",
                cudaMalloc(reinterpret_cast<void**>(&device_rays), count * sizeof(cs::Ray))) &&
        cuda_ok(log,
                "allocate hits",
                cudaMalloc(reinterpret_cast<void**>(&device_hits), count * sizeof(cs::Hit))) &&
        cuda_ok(log,
                "allocate blocked",
                cudaMalloc(reinterpret_cast<void**>(&device_blocked), count)) &&
        cuda_ok(log,
                "copy rays",
                cudaMemcpyAsync(device_rays,
                                rays.data(),
                                count * sizeof(cs::Ray),
                                cudaMemcpyHostToDevice,
                                stream)) &&
        cuda_ok(log,
                "poison outputs",
                cudaMemsetAsync(device_hits, 0xFF, count * sizeof(cs::Hit), stream)) &&
        cuda_ok(log, "poison blocked", cudaMemsetAsync(device_blocked, 0x7F, count, stream));
    ok = ok && log.status_ok("trace_device",
                             tracer.trace_device(device_rays, count, device_hits, stream));
    ok = ok && log.status_ok("occluded_device",
                             tracer.occluded_device(device_rays, count, device_blocked, stream));
    ok = ok &&
         cuda_ok(log,
                 "copy hits",
                 cudaMemcpyAsync(hits.data(),
                                 device_hits,
                                 count * sizeof(cs::Hit),
                                 cudaMemcpyDeviceToHost,
                                 stream)) &&
         cuda_ok(log,
                 "copy blocked",
                 cudaMemcpyAsync(blocked.data(),
                                 device_blocked,
                                 count,
                                 cudaMemcpyDeviceToHost,
                                 stream)) &&
         cuda_ok(log, "synchronize stream", cudaStreamSynchronize(stream));
    if (ok) {
      std::int64_t hit_differences = 0;
      std::int64_t blocked_differences = 0;
      for (std::size_t index = 0; index < count; ++index) {
        const cs::Hit& device = hits[index];
        const cs::Hit& host = host_hits[index];
        const bool same = device.triangle == host.triangle &&
                          (device.distance_m == host.distance_m ||
                           (std::isinf(device.distance_m) && std::isinf(host.distance_m))) &&
                          device.barycentric_u == host.barycentric_u &&
                          device.barycentric_v == host.barycentric_v;
        hit_differences += same ? 0 : 1;
        blocked_differences += blocked[index] != host_blocked[index] ? 1 : 0;
      }
      log.equal("trace_device vs trace: differing hits (bitwise)", hit_differences, 0);
      log.equal("occluded_device vs occluded: differing results", blocked_differences, 0);
    }
    cudaFree(device_rays);
    cudaFree(device_hits);
    cudaFree(device_blocked);
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
    }
    return log.finish();
  }

  // A dihedral posed at (5000, 3000, 100) m. The reference intersects the exact double
  // vertices; the tracer's float GAS rounds them by up to ~2.4e-4 m per coordinate, so
  // the reported distance must come from double vertices. Rays start near the mesh and
  // at the scene origin, about 5.8 km away.
  int far_posed() {
    CheckLog log("complex_scene.trace.far_posed");
    const cs::TriangleMesh mesh =
        translated(cs::make_dihedral(1.0, 0.5, 4), {5000.0, 3000.0, 100.0});
    cs::Tracer tracer;
    if (!log.status_ok("build", tracer.build(mesh))) {
      return log.finish();
    }
    const std::vector<Triangle> triangles = support::mesh_triangles(mesh);
    const BoundingSphere bounds = bounding_sphere(mesh);

    std::vector<cs::Ray> near_rays = seeded_ray_set(bounds, 601, 5000, false);
    std::vector<cs::Ray> distant_rays;
    support::SeededGenerator generator(602);
    for (int index = 0; index < 5000; ++index) {
      const Vec3 target = generator.point_in_ball(bounds.center_m, 1.2 * bounds.radius_m);
      distant_rays.push_back({{0.0, 0.0, 0.0}, support::unit(target), 1e5});
    }

    for (const auto& [label, rays] :
         {std::pair<std::string, const std::vector<cs::Ray>&>{"rays near the mesh", near_rays},
          std::pair<std::string, const std::vector<cs::Ray>&>{"rays from 5.8 km", distant_rays}}) {
      std::vector<cs::Hit> hits;
      std::vector<std::uint8_t> blocked;
      if (!trace_and_occlude(log, label, tracer, rays, hits, blocked)) {
        continue;
      }
      const HitComparison comparison =
          compare_with_reference(log, label, triangles, rays, hits, kFarEdgeMarginM);
      log.at_least(label + " hits compared", static_cast<double>(comparison.compared_hits), 500.0);
      log.at_most(label + " max |distance error| (m)",
                  comparison.worst_absolute_distance_m,
                  kFarDistanceToleranceM);
    }
    return log.finish();
  }

  // occluded_sets_in_frames against occluded_device on the same rays, grouped in cells of
  // kSets sets of kSetRays rays: some rays without length, some too short to reach the
  // mesh, the rest long. Each set up to the cell's stop must be all-clear exactly as the
  // per-ray result says, the stop must be the first set whose all-clear differs from the
  // first set's, a set must stop at its first blocked ray, and no untraced ray may read 1.
  int occluded_sets() {
    CheckLog log("complex_scene.trace.occluded_sets");
    constexpr int kSetRays = 4;
    constexpr int kSets = 4;
    constexpr int kCells = 4000;
    constexpr int kCellRays = kSetRays * kSets;
    const cs::TriangleMesh mesh = cs::make_dihedral(1.0, 0.5, 4);
    cs::Tracer tracer;
    if (!log.status_ok("build", tracer.build(mesh))) {
      return log.finish();
    }
    const BoundingSphere bounds = bounding_sphere(mesh);
    std::vector<cs::Ray> rays = seeded_ray_set(bounds, 701, kCells * kCellRays, true);
    support::SeededGenerator generator(702);
    for (cs::Ray& ray : rays) {
      const double draw = generator.uniform();
      // The origins lie 2 radii from the center, so 0.5 radii never reach the mesh.
      if (draw < 0.15) {
        ray.max_distance_m = 0.0;
      } else if (draw < 0.4) {
        ray.max_distance_m = 0.5 * bounds.radius_m;
      }
    }
    // The host API refuses rays without length; none of them is blocked.
    std::vector<cs::Ray> traced_rays;
    for (const cs::Ray& ray : rays) {
      if (ray.max_distance_m > 0.0) traced_rays.push_back(ray);
    }
    std::vector<std::uint8_t> traced_blocked;
    if (!log.status_ok("occluded", tracer.occluded(traced_rays, traced_blocked))) {
      return log.finish();
    }
    std::vector<std::uint8_t> reference(rays.size(), 0);
    for (std::size_t index = 0, traced = 0; index < rays.size(); ++index) {
      if (rays[index].max_distance_m > 0.0) reference[index] = traced_blocked[traced++];
    }

    const std::size_t count = rays.size();
    cs::Ray* device_rays = nullptr;
    std::uint8_t* device_blocked = nullptr;
    std::vector<std::uint8_t> blocked(count);
    bool ok =
        cuda_ok(log,
                "allocate rays",
                cudaMalloc(reinterpret_cast<void**>(&device_rays), count * sizeof(cs::Ray))) &&
        cuda_ok(log,
                "allocate blocked",
                cudaMalloc(reinterpret_cast<void**>(&device_blocked), count)) &&
        cuda_ok(log,
                "copy rays",
                cudaMemcpy(device_rays,
                           rays.data(),
                           count * sizeof(cs::Ray),
                           cudaMemcpyHostToDevice)) &&
        cuda_ok(log, "poison blocked", cudaMemset(device_blocked, 0x7F, count));
    ok = ok && log.status_ok("occluded_sets_in_frames",
                             tracer.occluded_sets_in_frames(device_rays,
                                                            nullptr,
                                                            kCells,
                                                            kSetRays,
                                                            kSets,
                                                            device_blocked,
                                                            nullptr));
    ok = ok && cuda_ok(log,
                       "copy blocked",
                       cudaMemcpy(blocked.data(), device_blocked, count, cudaMemcpyDeviceToHost));
    log.is_true("frames refused",
                tracer.occluded_sets_in_frames(device_rays,
                                               reinterpret_cast<const std::uint32_t*>(device_rays),
                                               kCells,
                                               kSetRays,
                                               kSets,
                                               device_blocked,
                                               nullptr)
                        .code != curf::StatusCode::ok,
                "a single mesh has no frames");
    log.is_true("empty sets refused",
                tracer.occluded_sets_in_frames(device_rays,
                                               nullptr,
                                               kCells,
                                               0,
                                               kSets,
                                               device_blocked,
                                               nullptr)
                        .code != curf::StatusCode::ok,
                "rays_per_set 0");
    // A cell is one launch index, so its rays must fit in one launch of 2^30 rays; the
    // refusal comes before any ray is read.
    log.is_true("oversized cell refused",
                tracer.occluded_sets_in_frames(device_rays,
                                               nullptr,
                                               1,
                                               1u << 16,
                                               (1u << 14) + 1,
                                               device_blocked,
                                               nullptr)
                        .code == curf::StatusCode::invalid_argument,
                "2^16 rays per set * (2^14 + 1) sets per cell");
    log.is_true("largest cell accepted",
                tracer.occluded_sets_in_frames(device_rays,
                                               nullptr,
                                               0,
                                               1u << 16,
                                               1u << 14,
                                               device_blocked,
                                               nullptr)
                        .code == curf::StatusCode::ok,
                "2^30 rays per cell, no cells");
    cudaFree(device_rays);
    cudaFree(device_blocked);
    if (!ok) {
      return log.finish();
    }

    std::int64_t clear_mismatches = 0;
    std::int64_t stop_mismatches = 0;
    std::int64_t untraced_blocked = 0;
    std::int64_t false_blocked = 0;
    std::int64_t invalid_bytes = 0;
    std::int64_t cells_stopped_early = 0;
    std::int64_t sets_stopped_early = 0;
    for (int cell = 0; cell < kCells; ++cell) {
      bool expected_clear[kSets];
      bool clear[kSets];
      for (int set = 0; set < kSets; ++set) {
        expected_clear[set] = true;
        clear[set] = true;
        bool after_blocked = false;
        for (int ray = 0; ray < kSetRays; ++ray) {
          const std::size_t index = std::size_t(cell * kCellRays + set * kSetRays + ray);
          invalid_bytes += blocked[index] > 1 ? 1 : 0;
          false_blocked += blocked[index] == 1 && reference[index] == 0 ? 1 : 0;
          untraced_blocked += after_blocked && blocked[index] != 0 ? 1 : 0;
          if (after_blocked && reference[index] != 0) ++sets_stopped_early;
          after_blocked = after_blocked || blocked[index] != 0;
          expected_clear[set] = expected_clear[set] && reference[index] == 0;
          clear[set] = clear[set] && blocked[index] == 0;
        }
      }
      int expected_stop = kSets;
      for (int set = 1; set < kSets && expected_stop == kSets; ++set) {
        if (expected_clear[set] != expected_clear[0]) expected_stop = set;
      }
      int stop = kSets;
      for (int set = 1; set < kSets && stop == kSets; ++set) {
        if (clear[set] != clear[0]) stop = set;
      }
      stop_mismatches += stop != expected_stop ? 1 : 0;
      for (int set = 0; set < kSets; ++set) {
        if (set <= expected_stop) {
          clear_mismatches += clear[set] != expected_clear[set] ? 1 : 0;
        } else {
          for (int ray = 0; ray < kSetRays; ++ray) {
            untraced_blocked += blocked[std::size_t(cell * kCellRays + set * kSetRays + ray)];
          }
        }
      }
      cells_stopped_early += expected_stop + 1 < kSets ? 1 : 0;
    }
    log.equal("bytes other than 0 and 1", invalid_bytes, 0);
    log.equal("rays blocked only in the sets result", false_blocked, 0);
    log.equal("untraced rays reading 1", untraced_blocked, 0);
    log.equal("sets whose all-clear differs, up to the cell's stop", clear_mismatches, 0);
    log.equal("cells whose stop differs", stop_mismatches, 0);
    log.at_least("cells stopped before their last set",
                 static_cast<double>(cells_stopped_early),
                 100.0);
    log.at_least("blocked rays left untraced after a blocked ray",
                 static_cast<double>(sets_stopped_early),
                 100.0);
    return log.finish();
  }

  // Invalid rays make trace and occluded fail instead of returning garbage.
  int ray_validation() {
    CheckLog log("complex_scene.trace.ray_validation");
    cs::Tracer tracer;
    if (!log.status_ok("build", tracer.build(cs::make_plate(1.0, 1.0, 1)))) {
      return log.finish();
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const cs::Ray valid{{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, 10.0};
    std::vector<cs::Hit> hits;
    std::vector<std::uint8_t> blocked;
    log.status_ok("valid ray: trace", tracer.trace({valid}, hits));
    log.status_ok("valid ray: occluded", tracer.occluded({valid}, blocked));

    const std::vector<std::pair<std::string, cs::Ray>> invalid{
        {"direction of length 2", {{0.0, 0.0, 1.0}, {0.0, 0.0, -2.0}, 10.0}},
        {"direction of length 0.5", {{0.0, 0.0, 1.0}, {0.0, 0.0, -0.5}, 10.0}},
        {"zero direction", {{0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}, 10.0}},
        {"NaN origin", {{nan, 0.0, 1.0}, {0.0, 0.0, -1.0}, 10.0}},
        {"NaN direction", {{0.0, 0.0, 1.0}, {nan, 0.0, -1.0}, 10.0}},
        {"negative max_distance", {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, -1.0}},
        {"NaN max_distance", {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, nan}},
    };
    for (const auto& [name, ray] : invalid) {
      const std::vector<cs::Ray> rays{valid, ray};
      const curf::Status traced = tracer.trace(rays, hits);
      const curf::Status occluded = tracer.occluded(rays, blocked);
      log.is_true(name + ": trace returns an error",
                  traced.code != curf::StatusCode::ok,
                  "status " + std::to_string(static_cast<int>(traced.code)));
      log.is_true(name + ": occluded returns an error",
                  occluded.code != curf::StatusCode::ok,
                  "status " + std::to_string(static_cast<int>(occluded.code)));
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"first_hit_plate", [] { return first_hit("plate", cs::make_plate(1.0, 0.6, 4), 101); }},
      {"first_hit_box", [] { return first_hit("box", cs::make_box(1.0, 0.6, 0.4), 102); }},
      {"first_hit_dihedral",
       [] { return first_hit("dihedral", cs::make_dihedral(1.0, 0.5, 4), 103); }},
      {"first_hit_trihedral",
       [] { return first_hit("trihedral", cs::make_trihedral(0.5, 4), 104); }},
      {"first_hit_sphere", [] { return first_hit("sphere", cs::make_sphere(0.5, 4), 105); }},
      {"occlusion", occlusion},
      {"near_surface_origins", near_surface_origins},
      {"max_distance_and_barycentrics", max_distance_and_barycentrics},
      {"rebuild", rebuild},
      {"device_stream", device_stream},
      {"occluded_sets", occluded_sets},
      {"far_posed", far_posed},
      {"ray_validation", ray_validation},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_complex_scene_trace_test <check>\n";
    return 2;
  }
  return found->second();
}
