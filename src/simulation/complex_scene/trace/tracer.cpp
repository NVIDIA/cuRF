// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// OptiX host side of the single-mesh tracer: one triangle GAS in a frame centered on the
// mesh, and its launches (trace/optix_support.hpp holds the shared OptiX setup).

#include "trace/tracer.hpp"

#include <cuda.h>
#include <optix.h>
#include <optix_stubs.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf_internal/device_buffer.hpp>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "trace/launch_params.hpp"
#include "trace/optix_support.hpp"

// Generated in the build directory from trace/programs.optix.cu: kProgramsOptixIr.
#include <complex_scene_programs_optix_ir.hpp>

namespace curf::complex_scene {
  namespace {

    using trace_detail::HitRecord;
    using trace_detail::LaunchParams;
    using trace_detail::RayRecord;

    // The device programs read and write Ray and Hit arrays through these mirrors.
    static_assert(std::is_standard_layout_v<Ray> && std::is_trivially_copyable_v<Ray>);
    static_assert(sizeof(Ray) == sizeof(RayRecord) && alignof(Ray) == alignof(RayRecord));
    static_assert(offsetof(Ray, origin_m) == offsetof(RayRecord, origin_m));
    static_assert(offsetof(Ray, direction) == offsetof(RayRecord, direction));
    static_assert(offsetof(Ray, max_distance_m) == offsetof(RayRecord, max_distance_m));
    static_assert(std::is_standard_layout_v<Hit> && std::is_trivially_copyable_v<Hit>);
    static_assert(sizeof(Hit) == sizeof(HitRecord) && alignof(Hit) == alignof(HitRecord));
    static_assert(offsetof(Hit, distance_m) == offsetof(HitRecord, distance_m));
    static_assert(offsetof(Hit, triangle) == offsetof(HitRecord, triangle));
    static_assert(offsetof(Hit, barycentric_u) == offsetof(HitRecord, barycentric_u));
    static_assert(offsetof(Hit, barycentric_v) == offsetof(HitRecord, barycentric_v));
    static_assert(sizeof(std::array<std::uint32_t, 3>) == 3 * sizeof(std::uint32_t));
    static_assert(sizeof(Vec3) == 3 * sizeof(double));

    OptixPipelineCompileOptions pipeline_compile_options() {
      OptixPipelineCompileOptions options{};
      options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
      options.numPayloadValues = 4;  // triangle, float distance (the ray index in occlusion), u, v
      options.numAttributeValues = 2;
      options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
      options.pipelineLaunchParamsVariableName = "params";
#if OPTIX_VERSION >= 90100
      options.pipelineLaunchParamsSizeInBytes = sizeof(LaunchParams);
#endif
      options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
      return options;
    }

  }  // namespace

  struct Tracer::State {
    bool initialized = false;
    int device = -1;
    cudaStream_t stream = nullptr;  // uploads, GAS builds and host convenience calls
    OptixDeviceContext context = nullptr;
    trace_detail::TracePrograms programs;

    bool built = false;
    std::size_t triangle_count = 0;
    Vec3 frame_center_m{0.0, 0.0, 0.0};    // the GAS frame origin, in the scene frame
    double float_precision_scale_m = 0.0;  // max |vertex - frame_center_m|
    OptixTraversableHandle gas = 0;
    internal::DeviceBuffer gas_vertices_m;  // float x, y, z per vertex relative to frame_center_m
    internal::DeviceBuffer vertices_m;      // double x, y, z per vertex; the refinement input
    internal::DeviceBuffer indices;
    internal::DeviceBuffer gas_storage;

    internal::DeviceBuffer staged_rays;  // host convenience calls only
    internal::DeviceBuffer staged_results;

    State() = default;
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    ~State() { release_optix(); }

    // Destroys the OptiX objects and the stream, so a later initialize starts clean.
    void release_optix() {
      if (stream != nullptr) {
        cudaStreamSynchronize(stream);
      }
      programs.release();
      if (context != nullptr) {
        optixDeviceContextDestroy(context);
      }
      if (stream != nullptr) {
        cudaStreamDestroy(stream);
      }
      context = nullptr;
      stream = nullptr;
      initialized = false;
      built = false;
      gas = 0;
    }

    // OptiX objects are created once, on the device current at the first build. A
    // failure releases everything created so far.
    Status initialize() {
      Status status = create_context();
      if (is_ok(status)) {
        status = programs.create(context,
                                 trace_detail::kProgramsOptixIr,
                                 sizeof(trace_detail::kProgramsOptixIr),
                                 pipeline_compile_options(),
                                 1,
                                 stream);
      }
      if (!is_ok(status)) {
        release_optix();
        return status;
      }
      initialized = true;
      return success();
    }

    Status create_context() {
      Status status = cuda_status(cudaGetDevice(&device));
      if (!is_ok(status)) {
        return status;
      }
      // cudaFree(nullptr) makes the runtime's primary context current for OptiX.
      status = cuda_status(cudaFree(nullptr));
      if (!is_ok(status)) {
        return status;
      }
      status = cuda_status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      if (!is_ok(status)) {
        return status;
      }
      status = trace_detail::initialize_optix();
      if (!is_ok(status)) {
        return status;
      }
      return trace_detail::create_device_context(context,
                                                 "Tracer: optixDeviceContextCreate failed");
    }

    Status check_device() const { return trace_detail::check_current_device(device); }

    Status check_ready() const {
      if (!built) {
        return failure(StatusCode::invalid_argument, "Tracer: build() must succeed first");
      }
      return check_device();
    }

    // Queues the vertex and index uploads on the tracer's stream, ahead of the GAS build.
    // Pageable sources are staged before cudaMemcpyAsync returns.
    Status upload_mesh(const TriangleMesh& mesh, const std::vector<float>& float_vertices_m) {
      Status status = queue_upload(float_vertices_m, gas_vertices_m, stream);
      if (is_ok(status)) {
        status = queue_upload(mesh.vertices_m, vertices_m, stream);
      }
      if (is_ok(status)) {
        status = queue_upload(mesh.triangles, indices, stream);
      }
      return status;
    }

    // One launch per 2^30 launch indices (rays, or in set mode 2^30 / cell_rays cells), each
    // with its own parameter block in stream-ordered memory.
    // One launch index per ray, or with sets_per_cell per cell of sets_per_cell *
    // rays_per_set rays (occlusion only).
    Status launch(bool occlusion,
                  const Ray* rays,
                  std::size_t ray_count,
                  Hit* hits,
                  std::uint8_t* blocked,
                  cudaStream_t launch_stream,
                  unsigned rays_per_set = 0,
                  unsigned sets_per_cell = 0) {
      const std::size_t cell_rays =
          sets_per_cell == 0 ? 1 : std::size_t(rays_per_set) * sets_per_cell;
      return trace_detail::launch_in_chunks<LaunchParams>(
          programs,
          occlusion,
          ray_count / cell_rays,
          launch_stream,
          [&](LaunchParams& launch_params, std::size_t first_cell) {
            const std::size_t first_ray = first_cell * cell_rays;
            launch_params.rays_per_set = rays_per_set;
            launch_params.sets_per_cell = sets_per_cell;
            launch_params.gas = gas;
            for (int axis = 0; axis < 3; ++axis) {
              launch_params.frame_center_m[axis] = frame_center_m[axis];
            }
            launch_params.vertices_m = static_cast<const double*>(vertices_m.data());
            launch_params.indices = static_cast<const unsigned int*>(indices.data());
            launch_params.rays = reinterpret_cast<const RayRecord*>(rays + first_ray);
            launch_params.hits =
                hits != nullptr ? reinterpret_cast<HitRecord*>(hits + first_ray) : nullptr;
            launch_params.blocked = blocked != nullptr ? blocked + first_ray : nullptr;
          },
          trace_detail::kMaxLaunchRays / cell_rays);
    }
  };

  Tracer::Tracer() : state_(std::make_unique<State>()) {}

  Tracer::~Tracer() = default;

  Tracer::Tracer(Tracer&&) noexcept = default;

  Tracer& Tracer::operator=(Tracer&&) noexcept = default;

  Status Tracer::estimate_build_bytes(const TriangleMesh& mesh, std::size_t& bytes) {
    Status status = trace_detail::check_gas_mesh(mesh);
    if (!is_ok(status)) {
      return status;
    }
    const std::size_t vertex_count = mesh.vertices_m.size();
    const std::size_t triangle_total = mesh.triangles.size();
    std::size_t gas_bytes = 0;
    status = trace_detail::estimate_gas_build_bytes(vertex_count, triangle_total, gas_bytes);
    if (!is_ok(status)) {
      return status;
    }
    // Each mesh buffer is at least one byte (internal::DeviceBuffer::reserve).
    bytes = std::max<std::size_t>(vertex_count * sizeof(Vec3), 1) +
            std::max<std::size_t>(vertex_count * 3 * sizeof(float), 1) +
            std::max<std::size_t>(triangle_total * sizeof(mesh.triangles[0]), 1) +
            trace_detail::kPipelineOverheadBytes + gas_bytes;
    return success();
  }

  Status Tracer::build(const TriangleMesh& mesh) {
    const Status checked = trace_detail::check_gas_mesh(mesh);
    if (!is_ok(checked)) {
      return checked;
    }
    // The GAS stores float vertices relative to the bounding-box center, so their
    // rounding scales with the mesh size, not with its distance from the scene origin.
    const trace_detail::GasFrame frame = trace_detail::gas_frame(mesh);
    State& state = *state_;
    if (!state.initialized) {
      const Status status = state.initialize();
      if (!is_ok(status)) {
        return status;
      }
    }
    Status status = state.check_device();
    if (is_ok(status)) {
      status = cuda_status(cudaStreamSynchronize(state.stream));
    }
    if (!is_ok(status)) {
      return status;
    }
    state.built = false;
    state.gas = 0;
    state.triangle_count = 0;
    state.frame_center_m = frame.center_m;
    state.float_precision_scale_m = frame.precision_scale_m;

    status = state.upload_mesh(mesh, frame.vertices_m);
    if (!is_ok(status)) {
      cudaStreamSynchronize(state.stream);
      return status;
    }
    if (mesh.triangles.empty()) {
      status = cuda_status(cudaStreamSynchronize(state.stream));
      if (!is_ok(status)) {
        return status;
      }
      state.gas_storage.release();
    } else {
      status = trace_detail::build_compacted_gas(
          state.context,
          state.stream,
          trace_detail::device_address(state.gas_vertices_m.data()),
          trace_detail::device_address(state.indices.data()),
          mesh.vertices_m.size(),
          mesh.triangles.size(),
          state.gas_storage,
          state.gas);
      if (!is_ok(status)) {
        return status;
      }
    }
    state.triangle_count = mesh.triangles.size();
    state.built = true;
    return success();
  }

  Status Tracer::trace_device(const Ray* rays,
                              std::size_t ray_count,
                              Hit* hits,
                              cudaStream_t stream) {
    State& state = *state_;
    const Status status = state.check_ready();
    if (!is_ok(status)) {
      return status;
    }
    if (ray_count == 0) {
      return success();
    }
    if (rays == nullptr || hits == nullptr) {
      return failure(StatusCode::invalid_argument, "Tracer::trace_device: null device pointer");
    }
    if (state.triangle_count == 0) {
      return trace_detail::fill_misses(hits, ray_count, stream);
    }
    return state.launch(false, rays, ray_count, hits, nullptr, stream);
  }

  Status Tracer::occluded_device(const Ray* rays,
                                 std::size_t ray_count,
                                 std::uint8_t* blocked,
                                 cudaStream_t stream) {
    State& state = *state_;
    const Status status = state.check_ready();
    if (!is_ok(status)) {
      return status;
    }
    if (ray_count == 0) {
      return success();
    }
    if (rays == nullptr || blocked == nullptr) {
      return failure(StatusCode::invalid_argument, "Tracer::occluded_device: null device pointer");
    }
    if (state.triangle_count == 0) {
      return cuda_status(cudaMemsetAsync(blocked, 0, ray_count, stream));
    }
    return state.launch(true, rays, ray_count, nullptr, blocked, stream);
  }

  Status Tracer::trace_in_frames(const Ray* rays,
                                 const std::uint32_t* frames,
                                 std::size_t ray_count,
                                 Hit* hits,
                                 cudaStream_t stream) {
    if (frames != nullptr)
      return failure(StatusCode::invalid_argument, "Tracer: a single mesh has no frames");
    return trace_device(rays, ray_count, hits, stream);
  }

  Status Tracer::occluded_in_frames(const Ray* rays,
                                    const std::uint32_t* frames,
                                    std::size_t ray_count,
                                    std::uint8_t* blocked,
                                    cudaStream_t stream) {
    if (frames != nullptr)
      return failure(StatusCode::invalid_argument, "Tracer: a single mesh has no frames");
    return occluded_device(rays, ray_count, blocked, stream);
  }

  Status Tracer::occluded_sets_in_frames(const Ray* rays,
                                         const std::uint32_t* frames,
                                         std::size_t cell_count,
                                         unsigned rays_per_set,
                                         unsigned sets_per_cell,
                                         std::uint8_t* blocked,
                                         cudaStream_t stream) {
    if (frames != nullptr)
      return failure(StatusCode::invalid_argument, "Tracer: a single mesh has no frames");
    if (rays_per_set == 0 || sets_per_cell == 0)
      return failure(StatusCode::invalid_argument, "Tracer: empty ray sets");
    if (std::size_t(rays_per_set) * sets_per_cell > trace_detail::kMaxLaunchRays)
      return failure(StatusCode::invalid_argument, "Tracer: a cell's ray sets exceed one launch");
    State& state = *state_;
    const Status status = state.check_ready();
    if (!is_ok(status)) return status;
    const std::size_t ray_count = cell_count * rays_per_set * sets_per_cell;
    if (ray_count == 0) return success();
    if (rays == nullptr || blocked == nullptr)
      return failure(StatusCode::invalid_argument, "Tracer: null device pointer");
    if (state.triangle_count == 0)
      return cuda_status(cudaMemsetAsync(blocked, 0, ray_count, stream));
    return state
        .launch(true, rays, ray_count, nullptr, blocked, stream, rays_per_set, sets_per_cell);
  }

  Status Tracer::trace(const std::vector<Ray>& rays, std::vector<Hit>& hits) {
    State& state = *state_;
    Status status = state.check_ready();
    if (is_ok(status)) {
      status = trace_detail::check_rays(rays);
    }
    if (!is_ok(status)) {
      return status;
    }
    return trace_detail::run_staged(
        rays,
        hits,
        state.staged_rays,
        state.staged_results,
        state.stream,
        [&](const Ray* device_rays, Hit* out) {
          return trace_device(device_rays, rays.size(), out, state.stream);
        });
  }

  Status Tracer::occluded(const std::vector<Ray>& rays, std::vector<std::uint8_t>& blocked) {
    State& state = *state_;
    Status status = state.check_ready();
    if (is_ok(status)) {
      status = trace_detail::check_rays(rays);
    }
    if (!is_ok(status)) {
      return status;
    }
    return trace_detail::run_staged(
        rays,
        blocked,
        state.staged_rays,
        state.staged_results,
        state.stream,
        [&](const Ray* device_rays, std::uint8_t* out) {
          return occluded_device(device_rays, rays.size(), out, state.stream);
        });
  }

  std::size_t Tracer::triangle_count() const { return state_->triangle_count; }

  Vec3 Tracer::frame_center_m() const { return state_->frame_center_m; }

  double Tracer::float_precision_scale_m() const { return state_->float_precision_scale_m; }

}  // namespace curf::complex_scene
