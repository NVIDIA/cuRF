// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Support for the mesh occlusion checks of occlusion_test.cpp: TestMesh, an IRigidMesh over host
// geometry whose mesh_poses records every call; the box, tetra, open and bare meshes; the
// known-segment frames and segments; an FP64 segment-triangle reference with edge and end distances
// and crossing parity; and the random-set generator. It names only the public header, the contracts
// and the CUDA runtime, so the stub test can use it too.

#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <curf/simulation/complex_scene/mesh_occlusion.hpp>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace occlusion_test {

  namespace cs = curf::complex_scene;
  using Vec3 = std::array<double, 3>;
  using Matrix = std::array<std::array<double, 3>, 3>;

  inline Vec3 add(const Vec3& a, const Vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
  inline Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
  inline Vec3 scale(const Vec3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
  inline double dot(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }
  inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  }
  inline double length(const Vec3& a) { return std::sqrt(dot(a, a)); }

  inline Matrix identity() { return {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}}; }
  inline Matrix rotation_z_45() {
    const double c = std::sqrt(0.5);
    return {{{c, -c, 0.0}, {c, c, 0.0}, {0.0, 0.0, 1.0}}};
  }
  inline Matrix rotation_x_90() { return {{{1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}}}; }

  inline Vec3 rotate(const Matrix& rotation, const Vec3& v) {
    return {dot(rotation[0], v), dot(rotation[1], v), dot(rotation[2], v)};
  }

  inline curf::RigidPose rigid_pose(const Matrix& rotation, const Vec3& origin_m) {
    curf::RigidPose pose{};
    for (int i = 0; i < 3; ++i) {
      pose.origin_m[i] = origin_m[i];
      for (int j = 0; j < 3; ++j) pose.rotation[i][j] = rotation[i][j];
    }
    return pose;
  }

  // One mesh_poses call as the mesh saw it.
  struct PoseCall {
    std::int64_t epoch_ns;
    std::vector<double> times_s;
    std::int64_t count;
  };

  // A host IRigidMesh: poses keyed by time (an unknown time is refused with not_supported) and
  // every mesh_poses call recorded.
  class TestMesh final : public curf::IRigidMesh {
   public:
    TestMesh(std::vector<Vec3> vertices,
             std::vector<std::array<std::uint32_t, 3>> triangles,
             std::int64_t label)
        : label_(label) {
      for (const Vec3& vertex : vertices)
        vertices_.insert(vertices_.end(), vertex.begin(), vertex.end());
      for (const auto& triangle : triangles)
        triangles_.insert(triangles_.end(), triangle.begin(), triangle.end());
    }

    void set_pose(double time_s, const Matrix& rotation, const Vec3& origin_m) {
      poses_[time_s] = rigid_pose(rotation, origin_m);
    }
    const curf::RigidPose& pose(double time_s) const { return poses_.at(time_s); }
    const std::vector<PoseCall>& calls() const { return calls_; }

    Vec3 vertex(std::size_t index) const {
      return {vertices_[3 * index], vertices_[3 * index + 1], vertices_[3 * index + 2]};
    }

    std::int64_t mesh_vertex_count() const noexcept override {
      return static_cast<std::int64_t>(vertices_.size() / 3);
    }
    const double* mesh_vertices_m() const noexcept override { return vertices_.data(); }
    std::int64_t mesh_triangle_count() const noexcept override {
      return static_cast<std::int64_t>(triangles_.size() / 3);
    }
    const std::uint32_t* mesh_triangles() const noexcept override { return triangles_.data(); }
    std::int64_t mesh_open_edge_count() const noexcept override {
      std::map<std::pair<std::uint32_t, std::uint32_t>, int> uses;
      for (std::size_t t = 0; t < triangles_.size(); t += 3)
        for (int edge = 0; edge < 3; ++edge) {
          const std::uint32_t a = triangles_[t + edge], b = triangles_[t + (edge + 1) % 3];
          ++uses[{std::min(a, b), std::max(a, b)}];
        }
      std::int64_t open = 0;
      for (const auto& [edge, count] : uses) open += count == 1 ? 1 : 0;
      return open;
    }
    std::int64_t mesh_label() const noexcept override { return label_; }
    const curf::IKinematics* mesh_kinematics() const noexcept override { return nullptr; }
    curf::Status mesh_poses(curf::Epoch epoch,
                            const double* times_s,
                            std::int64_t count,
                            curf::RigidPose* out) const noexcept override {
      calls_.push_back({epoch.gps_ns, std::vector<double>(times_s, times_s + count), count});
      for (std::int64_t index = 0; index < count; ++index) {
        const auto found = poses_.find(times_s[index]);
        if (found == poses_.end())
          return curf::failure(curf::StatusCode::not_supported, "test mesh: unknown time");
        out[index] = found->second;
      }
      return curf::success();
    }

   private:
    std::vector<double> vertices_;
    std::vector<std::uint32_t> triangles_;
    std::int64_t label_;
    std::map<double, curf::RigidPose> poses_;
    mutable std::vector<PoseCall> calls_;
  };

  // [-1, 1]^3, outward triangles.
  inline std::vector<Vec3> box_vertices() {
    return {{-1, -1, -1},
            {1, -1, -1},
            {1, 1, -1},
            {-1, 1, -1},
            {-1, -1, 1},
            {1, -1, 1},
            {1, 1, 1},
            {-1, 1, 1}};
  }
  inline std::vector<std::array<std::uint32_t, 3>> box_triangles() {
    return {{0, 2, 1},
            {0, 3, 2},  // z = -1
            {4, 5, 6},
            {4, 6, 7},  // z = +1
            {0, 1, 5},
            {0, 5, 4},  // y = -1
            {3, 7, 6},
            {3, 6, 2},  // y = +1
            {0, 4, 7},
            {0, 7, 3},  // x = -1
            {1, 2, 6},
            {1, 6, 5}};  // x = +1
  }
  inline TestMesh box(std::int64_t label = 1) {
    return TestMesh(box_vertices(), box_triangles(), label);
  }
  inline TestMesh tetra(std::int64_t label = 2) {
    return TestMesh({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
                    {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}},
                    label);
  }
  inline TestMesh open_box(std::int64_t label = 3) {
    auto triangles = box_triangles();
    triangles.pop_back();
    return TestMesh(box_vertices(), triangles, label);
  }
  inline TestMesh bare(std::int64_t label = 4) { return TestMesh(box_vertices(), {}, label); }
  inline TestMesh empty(std::int64_t label = 5) { return TestMesh({}, {}, label); }

  // The known-segment frames: frame 0 at kTimes[0], frame 1 at kTimes[1]; every scene origin is
  // offset by `offset` (the anchor of frames_and_anchor).
  inline constexpr double kTimes[2] = {0.1, 0.7};
  inline constexpr std::int64_t kEpochNs = 1234567890123;

  inline void pose_box(TestMesh& mesh, const Vec3& offset = {0, 0, 0}) {
    mesh.set_pose(kTimes[0], identity(), add(offset, {10, 0, 0}));
    mesh.set_pose(kTimes[1], rotation_z_45(), add(offset, {10, 0, 0}));
  }
  inline void pose_tetra(TestMesh& mesh, const Vec3& offset = {0, 0, 0}) {
    mesh.set_pose(kTimes[0], identity(), add(offset, {0, 10, 0}));
    mesh.set_pose(kTimes[1], rotation_x_90(), add(offset, {0, 10, 5}));
  }

  struct Segment {
    Vec3 from_m, to_m;
    std::uint32_t frame;
  };

  inline cs::SegmentRay segment_ray(const Segment& segment) {
    const Vec3 span = sub(segment.to_m, segment.from_m);
    const double distance = length(span);
    cs::SegmentRay ray{};
    for (int axis = 0; axis < 3; ++axis) {
      ray.origin_m[axis] = segment.from_m[axis];
      ray.direction[axis] = span[axis] / distance;
    }
    ray.max_distance_m = distance;
    return ray;
  }

  // The nine known segments, then the frozen outcome per frame (blocked; class 0 masked, 1
  // shadowed).
  inline const std::array<std::pair<Vec3, Vec3>, 9>& known_ends() {
    static const std::array<std::pair<Vec3, Vec3>, 9> ends{{
        {{0, 0.5, -0.1}, {20, 0.5, -0.1}},
        {{0, 0, 2}, {20, 0, 2}},
        {{0, 0.5, -0.1}, {8.5, 0.5, -0.1}},
        {{10.2, 0.5, -0.1}, {10.2, 0.5, 50}},
        {{12, 0.5, -0.1}, {30, 0.5, -0.1}},
        {{11.2, -5, 0.3}, {11.2, 5, 0.3}},
        {{0.25, 10.25, -5}, {0.25, 10.25, 5}},
        {{0.6, 10.6, -5}, {0.6, 10.6, 5}},
        {{0.25, 0, 5.25}, {0.25, 20, 5.25}},
    }};
    return ends;
  }
  inline constexpr std::uint8_t kKnownBlocked[2][9] = {{1, 0, 0, 1, 0, 0, 1, 0, 0},
                                                       {1, 0, 0, 1, 0, 1, 0, 0, 1}};
  // -1: not blocked; 0 masked; 1 shadowed.
  inline constexpr int kKnownClass[2][9] = {{1, -1, -1, 0, -1, -1, 1, -1, -1},
                                            {1, -1, -1, 0, -1, 1, -1, -1, 1}};

  // The 18 known segments: the nine in frame 0, then the nine in frame 1.
  inline std::vector<Segment> known_segment_list() {
    std::vector<Segment> segments;
    for (std::uint32_t frame = 0; frame < 2; ++frame)
      for (const auto& [from, to] : known_ends()) segments.push_back({from, to, frame});
    return segments;
  }

  // ---- FP64 reference ----

  struct PosedTriangle {
    Vec3 a, b, c;
    std::size_t mesh;
  };

  // Every mesh's triangles at the pose of `time_s`, in frame coordinates (anchor 0).
  inline std::vector<PosedTriangle> posed_triangles(const std::vector<const TestMesh*>& meshes,
                                                    double time_s) {
    std::vector<PosedTriangle> out;
    for (std::size_t m = 0; m < meshes.size(); ++m) {
      const TestMesh& mesh = *meshes[m];
      const curf::RigidPose& pose = mesh.pose(time_s);
      Matrix rotation{};
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) rotation[i][j] = pose.rotation[i][j];
      const Vec3 origin{pose.origin_m[0], pose.origin_m[1], pose.origin_m[2]};
      const std::uint32_t* triangles = mesh.mesh_triangles();
      for (std::int64_t t = 0; t < mesh.mesh_triangle_count(); ++t) {
        Vec3 corner[3];
        for (int k = 0; k < 3; ++k)
          corner[k] = add(rotate(rotation, mesh.vertex(triangles[3 * t + k])), origin);
        out.push_back({corner[0], corner[1], corner[2], m});
      }
    }
    return out;
  }

  // Moller-Trumbore on the ray origin + t direction: the hit distance t, or a negative value.
  inline double intersect(const Vec3& origin, const Vec3& direction, const PosedTriangle& tri) {
    const Vec3 e1 = sub(tri.b, tri.a), e2 = sub(tri.c, tri.a);
    const Vec3 p = cross(direction, e2);
    const double det = dot(e1, p);
    if (det == 0.0) return -1.0;
    const Vec3 s = sub(origin, tri.a);
    const double u = dot(s, p) / det;
    if (u < 0.0 || u > 1.0) return -1.0;
    const Vec3 q = cross(s, e1);
    const double v = dot(direction, q) / det;
    if (v < 0.0 || u + v > 1.0) return -1.0;
    return dot(e2, q) / det;
  }

  // Closest distance between segments p0-p1 and q0-q1 (Ericson, Real-Time Collision Detection).
  inline double segment_distance(const Vec3& p0, const Vec3& p1, const Vec3& q0, const Vec3& q1) {
    const Vec3 d1 = sub(p1, p0), d2 = sub(q1, q0), r = sub(p0, q0);
    const double a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
    double s = 0.0, t = 0.0;
    const double c = dot(d1, r), b = dot(d1, d2), denominator = a * e - b * b;
    s = denominator > 0.0 ? std::clamp((b * f - c * e) / denominator, 0.0, 1.0) : 0.0;
    t = (b * s + f) / e;
    if (t < 0.0) {
      t = 0.0;
      s = std::clamp(-c / a, 0.0, 1.0);
    } else if (t > 1.0) {
      t = 1.0;
      s = std::clamp((b - c) / a, 0.0, 1.0);
    }
    return length(sub(add(p0, scale(d1, s)), add(q0, scale(d2, t))));
  }

  // Closest distance from point p to triangle tri (Ericson's region test).
  inline double point_triangle_distance(const Vec3& p, const PosedTriangle& tri) {
    const Vec3 &a = tri.a, &b = tri.b, &c = tri.c;
    const Vec3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    const double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return length(ap);
    const Vec3 bp = sub(p, b);
    const double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return length(bp);
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
      return length(sub(p, add(a, scale(ab, d1 / (d1 - d3)))));
    const Vec3 cp = sub(p, c);
    const double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return length(cp);
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
      return length(sub(p, add(a, scale(ac, d2 / (d2 - d6)))));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
      const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
      return length(sub(p, add(b, scale(sub(c, b), w))));
    }
    const double denominator = 1.0 / (va + vb + vc);
    const double v = vb * denominator, w = vc * denominator;
    return length(sub(p, add(a, add(scale(ab, v), scale(ac, w)))));
  }

  // A segment against the posed meshes of its frame.
  struct Reference {
    bool blocked = false;
    bool masked = false;         // some mesh (one closed part each here) crossed an odd number
    double edge_distance_m = 0;  // to the nearest triangle edge
    double end_distance_m = 0;   // nearest end to the nearest triangle
    double smallest_cosine = 1;  // |cos| between the direction and a hit triangle's normal
  };

  inline Reference reference(const cs::SegmentRay& ray,
                             const std::vector<PosedTriangle>& triangles,
                             std::size_t mesh_count) {
    Reference out;
    out.edge_distance_m = out.end_distance_m = 1e300;
    const Vec3 origin{ray.origin_m[0], ray.origin_m[1], ray.origin_m[2]};
    const Vec3 direction{ray.direction[0], ray.direction[1], ray.direction[2]};
    const Vec3 end = add(origin, scale(direction, ray.max_distance_m));
    std::vector<int> crossings(mesh_count, 0);
    for (const PosedTriangle& tri : triangles) {
      const Vec3 corner[3] = {tri.a, tri.b, tri.c};
      for (int k = 0; k < 3; ++k)
        out.edge_distance_m =
            std::min(out.edge_distance_m,
                     segment_distance(origin, end, corner[k], corner[(k + 1) % 3]));
      out.end_distance_m = std::min({out.end_distance_m,
                                     point_triangle_distance(origin, tri),
                                     point_triangle_distance(end, tri)});
      const double t = intersect(origin, direction, tri);
      if (t > 0.0 && t <= ray.max_distance_m) {
        ++crossings[tri.mesh];
        const Vec3 normal = cross(sub(tri.b, tri.a), sub(tri.c, tri.a));
        out.smallest_cosine =
            std::min(out.smallest_cosine, std::fabs(dot(direction, normal)) / length(normal));
      }
    }
    for (const int count : crossings) {
      out.blocked = out.blocked || count > 0;
      out.masked = out.masked || count % 2 == 1;
    }
    return out;
  }

  // The random set: N segments, std::mt19937_64 seed 2026; per segment its frame in {0, 1}, then
  // both ends in [-2, 22] x [-4, 14] x [-3, 8].
  inline std::vector<Segment> random_segments(std::size_t count) {
    std::mt19937_64 generator(2026);
    std::uniform_int_distribution<int> frame(0, 1);
    std::uniform_real_distribution<double> x(-2.0, 22.0), y(-4.0, 14.0), z(-3.0, 8.0);
    std::vector<Segment> segments;
    segments.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      Segment segment{};
      segment.frame = static_cast<std::uint32_t>(frame(generator));
      segment.from_m = {x(generator), y(generator), z(generator)};
      segment.to_m = {x(generator), y(generator), z(generator)};
      segments.push_back(segment);
    }
    return segments;
  }

  // ---- Device arrays and the D2D segment source ----

  template <class T>
  class DeviceArray {
   public:
    explicit DeviceArray(const std::vector<T>& values) : count_(values.size()) {
      if (cudaMalloc(&data_, std::max<std::size_t>(count_, 1) * sizeof(T)) != cudaSuccess) {
        data_ = nullptr;
      } else if (count_ > 0) {
        // The copy is complete on the device before any non-blocking stream reads it.
        if (cudaMemcpy(data_, values.data(), count_ * sizeof(T), cudaMemcpyHostToDevice) !=
                cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
          cudaFree(data_);
          data_ = nullptr;
        }
      }
    }
    ~DeviceArray() { cudaFree(data_); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    T* data() const { return static_cast<T*>(data_); }
    std::size_t size() const { return count_; }

   private:
    void* data_ = nullptr;
    std::size_t count_;
  };

  // Copies precomputed device segments D2D and logs each (first, count). fail_at > 0 fails the
  // fail_at-th call (1-based) with internal.
  class DeviceSegments final : public cs::SegmentSource {
   public:
    explicit DeviceSegments(const std::vector<Segment>& segments, int fail_at = 0)
        : rays_(rays_of(segments)), frames_(frames_of(segments)), fail_at_(fail_at) {
      log_.reserve(1 << 16);
    }
    curf::Status fill(std::int64_t first,
                      std::int64_t count,
                      cs::SegmentRay* rays,
                      std::uint32_t* frames,
                      cudaStream_t stream) const noexcept override {
      log_.push_back({first, count});
      if (fail_at_ > 0 && static_cast<int>(log_.size()) == fail_at_)
        return curf::failure(curf::StatusCode::internal, "test source: failing fill");
      curf::Status status = curf::cuda_status(cudaMemcpyAsync(rays,
                                                              rays_.data() + first,
                                                              count * sizeof(cs::SegmentRay),
                                                              cudaMemcpyDeviceToDevice,
                                                              stream));
      if (curf::is_ok(status))
        status = curf::cuda_status(cudaMemcpyAsync(frames,
                                                   frames_.data() + first,
                                                   count * sizeof(std::uint32_t),
                                                   cudaMemcpyDeviceToDevice,
                                                   stream));
      return status;
    }
    const std::vector<std::pair<std::int64_t, std::int64_t>>& log() const { return log_; }
    void clear_log() { log_.clear(); }
    std::int64_t size() const { return static_cast<std::int64_t>(rays_.size()); }

   private:
    static std::vector<cs::SegmentRay> rays_of(const std::vector<Segment>& segments) {
      std::vector<cs::SegmentRay> rays;
      for (const Segment& segment : segments) rays.push_back(segment_ray(segment));
      return rays;
    }
    static std::vector<std::uint32_t> frames_of(const std::vector<Segment>& segments) {
      std::vector<std::uint32_t> frames;
      for (const Segment& segment : segments) frames.push_back(segment.frame);
      return frames;
    }
    DeviceArray<cs::SegmentRay> rays_;
    DeviceArray<std::uint32_t> frames_;
    int fail_at_;
    mutable std::vector<std::pair<std::int64_t, std::int64_t>> log_;
  };

  // ---- Check log ----

  class Checks {
   public:
    explicit Checks(std::string name) : name_(std::move(name)) {}
    void expect(bool condition, const std::string& what) {
      if (!condition) {
        ++failures_;
        std::cerr << name_ << ": FAILED " << what << "\n";
      }
    }
    void status(curf::Status status, curf::StatusCode code, const std::string& what) {
      expect(status.code == code,
             what + " (status " + std::to_string(static_cast<int>(status.code)) + " '" +
                 (status.message ? status.message : "") + "', expected " +
                 std::to_string(static_cast<int>(code)) + ")");
    }
    void ok(curf::Status value, const std::string& what) {
      status(value, curf::StatusCode::ok, what);
    }
    int finish() const {
      std::cout << name_ << ": " << (failures_ == 0 ? "PASS" : "FAIL") << " (" << failures_
                << " failures)\n";
      return failures_ == 0 ? 0 : 1;
    }

   private:
    std::string name_;
    int failures_ = 0;
  };

}  // namespace occlusion_test
