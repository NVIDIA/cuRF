// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device side of SBR discovery: launch rays from device samples, reflect them hit
 *        by hit with the OptiX tracer, and record each ray's face sequence.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/coordinates/math.hpp>
#include <curf_internal/device_buffer.hpp>

#include "sbr/launch.hpp"
#include "trace/launch_params.hpp"

namespace curf::complex_scene::sbr_detail {
  namespace {

    using sbr_math::FaceSequence;
    using trace_detail::HitRecord;
    using trace_detail::RayRecord;

    constexpr unsigned kThreadsPerBlock = 256;

    static_assert(sizeof(Ray) == sizeof(RayRecord) && sizeof(Hit) == sizeof(HitRecord));
    static_assert(sizeof(FaceSequence) == kMaxBounces * sizeof(std::int32_t));
    static_assert(sizeof(LaunchSample) == 2 * sizeof(double));

    struct DeviceLaunchFrame {
      curf::Vec3 radar_m;
      curf::Vec3 plane_origin_m;
      curf::Vec3 u_axis;
      curf::Vec3 w_axis;
      curf::Vec3 toward_radar;
      double trace_distance_m;
      double bounce_offset_m;
    };

    curf::Vec3 sdk_vector(const Vec3& value) { return {value[0], value[1], value[2]}; }

    __device__ void store_ray(RayRecord& ray,
                              curf::Vec3 origin_m,
                              curf::Vec3 direction,
                              double max_distance_m) {
      ray.origin_m[0] = origin_m.x;
      ray.origin_m[1] = origin_m.y;
      ray.origin_m[2] = origin_m.z;
      ray.direction[0] = direction.x;
      ray.direction[1] = direction.y;
      ray.direction[2] = direction.z;
      ray.max_distance_m = max_distance_m;
    }

    // A ray that cannot hit the mesh: from the launch plane, which lies outside the
    // bounding sphere, straight back toward the radar.
    __device__ void store_escaped_ray(RayRecord& ray, const DeviceLaunchFrame& frame) {
      store_ray(ray, frame.plane_origin_m, frame.toward_radar, frame.bounce_offset_m);
    }

    __global__ void launch_rays_kernel(const LaunchSample* samples,
                                       std::size_t count,
                                       DeviceLaunchFrame frame,
                                       RayRecord* rays,
                                       FaceSequence* sequences) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      for (int bounce = 0; bounce < kMaxBounces; ++bounce) sequences[index].faces[bounce] = -1;
      const LaunchSample sample = samples[index];
      if (!isfinite(sample.u_m) || !isfinite(sample.w_m)) {
        store_escaped_ray(rays[index], frame);
        return;
      }
      const curf::Vec3 origin_m =
          sbr_math::add(frame.plane_origin_m,
                        sbr_math::add(sbr_math::scale(frame.u_axis, sample.u_m),
                                      sbr_math::scale(frame.w_axis, sample.w_m)));
      const curf::Vec3 from_radar_m = curf::subtract(origin_m, frame.radar_m);
      const double range_m = sqrt(curf::dot(from_radar_m, from_radar_m));
      store_ray(rays[index],
                origin_m,
                sbr_math::scale(from_radar_m, 1.0 / range_m),
                frame.trace_distance_m);
    }

    // Records hit `bounce` of each ray and turns the ray into its specular reflection,
    // with the origin lifted off the face toward the incident side. A miss, a repeat of
    // the previous face or a degenerate face ends the ray.
    __global__ void reflect_rays_kernel(RayRecord* rays,
                                        const HitRecord* hits,
                                        FaceSequence* sequences,
                                        std::size_t count,
                                        int bounce,
                                        bool last_bounce,
                                        const double* vertices_m,
                                        const std::uint32_t* indices,
                                        DeviceLaunchFrame frame) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      RayRecord& ray = rays[index];
      const HitRecord hit = hits[index];
      std::int32_t* sequence = sequences[index].faces;
      const std::int32_t previous = bounce > 0 ? sequence[bounce - 1] : -1;
      if (hit.triangle < 0 || (bounce > 0 && (previous < 0 || hit.triangle == previous))) {
        store_escaped_ray(ray, frame);
        return;
      }
      const std::uint32_t* corners = indices + 3 * hit.triangle;
      const curf::Vec3 first_m = sbr_math::load(vertices_m + 3 * std::size_t(corners[0]));
      const curf::Vec3 doubled_area_normal = curf::cross(
          curf::subtract(sbr_math::load(vertices_m + 3 * std::size_t(corners[1])), first_m),
          curf::subtract(sbr_math::load(vertices_m + 3 * std::size_t(corners[2])), first_m));
      const double doubled_area_m2 = sqrt(curf::dot(doubled_area_normal, doubled_area_normal));
      if (!(doubled_area_m2 > 0.0)) {
        store_escaped_ray(ray, frame);
        return;
      }
      sequence[bounce] = static_cast<std::int32_t>(hit.triangle);
      if (last_bounce) {
        store_escaped_ray(ray, frame);
        return;
      }

      const curf::Vec3 direction = sbr_math::load(ray.direction);
      curf::Vec3 normal = sbr_math::scale(doubled_area_normal, 1.0 / doubled_area_m2);
      if (curf::dot(normal, direction) > 0.0) normal = sbr_math::scale(normal, -1.0);
      const curf::Vec3 hit_m =
          sbr_math::add(sbr_math::load(ray.origin_m), sbr_math::scale(direction, hit.distance_m));
      curf::Vec3 reflected =
          curf::subtract(direction, sbr_math::scale(normal, 2.0 * curf::dot(direction, normal)));
      reflected = sbr_math::scale(reflected, 1.0 / sqrt(curf::dot(reflected, reflected)));
      store_ray(ray,
                sbr_math::add(hit_m, sbr_math::scale(normal, frame.bounce_offset_m)),
                reflected,
                frame.trace_distance_m);
    }

    unsigned block_count(std::size_t count) {
      return static_cast<unsigned>((count + kThreadsPerBlock - 1) / kThreadsPerBlock);
    }

  }  // namespace

  struct SbrTraceSession::State {
    RayQueries* queries = nullptr;
    double bounce_offset_m = 0.0;
    internal::DeviceBuffer vertices_m;
    internal::DeviceBuffer indices;
    internal::DeviceBuffer rays;
    internal::DeviceBuffer hits;
  };

  SbrTraceSession::SbrTraceSession() : state_(std::make_unique<State>()) {}

  SbrTraceSession::~SbrTraceSession() = default;

  std::size_t SbrTraceSession::device_bytes(const TriangleMesh& mesh) noexcept {
    return mesh.vertices_m.size() * sizeof(Vec3) +
           mesh.triangles.size() * sizeof(std::array<std::uint32_t, 3>) +
           kPassRays * (sizeof(Ray) + sizeof(Hit));
  }

  Status SbrTraceSession::start(const TriangleMesh& mesh,
                                RayQueries& queries,
                                double bounce_offset_m,
                                cudaStream_t stream) {
    state_->queries = &queries;
    state_->bounce_offset_m = bounce_offset_m;
    // Vec3 and the index triples are contiguous arrays, so they upload as flat arrays.
    static_assert(sizeof(Vec3) == 3 * sizeof(double));
    static_assert(sizeof(std::array<std::uint32_t, 3>) == 3 * sizeof(std::uint32_t));
    const std::size_t vertex_bytes = mesh.vertices_m.size() * sizeof(Vec3);
    const std::size_t index_bytes = mesh.triangles.size() * sizeof(std::array<std::uint32_t, 3>);
    Status status = state_->vertices_m.reserve(vertex_bytes);
    if (is_ok(status)) status = state_->indices.reserve(index_bytes);
    if (is_ok(status)) status = state_->rays.reserve(kPassRays * sizeof(Ray));
    if (is_ok(status)) status = state_->hits.reserve(kPassRays * sizeof(Hit));
    if (is_ok(status) && vertex_bytes > 0)
      status = cuda_status(cudaMemcpyAsync(state_->vertices_m.data(),
                                           mesh.vertices_m.data(),
                                           vertex_bytes,
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (is_ok(status) && index_bytes > 0)
      status = cuda_status(cudaMemcpyAsync(state_->indices.data(),
                                           mesh.triangles.data(),
                                           index_bytes,
                                           cudaMemcpyHostToDevice,
                                           stream));
    return status;
  }

  const double* SbrTraceSession::vertices_m() const noexcept {
    return static_cast<const double*>(state_->vertices_m.data());
  }

  const std::uint32_t* SbrTraceSession::indices() const noexcept {
    return static_cast<const std::uint32_t*>(state_->indices.data());
  }

  Status SbrTraceSession::trace(const LaunchGrid& grid,
                                const LaunchSample* samples,
                                std::size_t count,
                                int max_bounces,
                                FaceSequence* sequences,
                                cudaStream_t stream) {
    if (count == 0) return success();
    if (count > kPassRays)
      return failure(StatusCode::internal, "SBR: a trace pass exceeds the session's ray arrays");
    const DeviceLaunchFrame frame{sdk_vector(grid.radar_m),
                                  sdk_vector(grid.plane_origin_m),
                                  sdk_vector(grid.u_axis),
                                  sdk_vector(grid.w_axis),
                                  sdk_vector(grid.toward_radar),
                                  grid.trace_distance_m,
                                  state_->bounce_offset_m};
    auto* rays = static_cast<RayRecord*>(state_->rays.data());
    auto* hits = static_cast<HitRecord*>(state_->hits.data());
    launch_rays_kernel<<<block_count(count), kThreadsPerBlock, 0, stream>>>(samples,
                                                                            count,
                                                                            frame,
                                                                            rays,
                                                                            sequences);
    Status status = launch_status();
    for (int bounce = 0; is_ok(status) && bounce < max_bounces; ++bounce) {
      status = state_->queries->trace_in_frames(reinterpret_cast<const Ray*>(rays),
                                                nullptr,
                                                count,
                                                reinterpret_cast<Hit*>(hits),
                                                stream);
      if (!is_ok(status)) return status;
      reflect_rays_kernel<<<block_count(count), kThreadsPerBlock, 0, stream>>>(
          rays,
          hits,
          sequences,
          count,
          bounce,
          bounce + 1 == max_bounces,
          vertices_m(),
          indices(),
          frame);
      status = launch_status();
    }
    return status;
  }

}  // namespace curf::complex_scene::sbr_detail
