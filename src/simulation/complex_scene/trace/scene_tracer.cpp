// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// OptiX host side of the scene tracer: one compacted GAS per mesh, one instance
// structure per frame built once and refit after that, and the launches of
// trace/scene.optix.cu.

#include "trace/scene_tracer.hpp"

#include <cuda.h>
#include <optix.h>
#include <optix_stubs.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <curf_internal/device_buffer.hpp>
#include <limits>
#include <type_traits>
#include <vector>

#include "trace/cuda_resources.hpp"
#include "trace/launch_params.hpp"
#include "trace/optix_support.hpp"
#include "trace/surface_kernels.hpp"

// Generated in the build directory from trace/scene.optix.cu: kSceneOptixIr.
#include <complex_scene_scene_optix_ir.hpp>

namespace curf::complex_scene {
  namespace {

    using trace_detail::HitRecord;
    using trace_detail::InstancePoseRecord;
    using trace_detail::RayRecord;
    using trace_detail::SceneLaunchParams;
    using trace_detail::SurfaceRecord;

    static_assert(std::is_standard_layout_v<InstancePose> &&
                  std::is_trivially_copyable_v<InstancePose>);
    static_assert(sizeof(InstancePose) == sizeof(InstancePoseRecord));
    static_assert(offsetof(InstancePose, rotation) == offsetof(InstancePoseRecord, rotation));
    static_assert(offsetof(InstancePose, origin_m) == offsetof(InstancePoseRecord, origin_m));
    static_assert(sizeof(OptixInstance) % OPTIX_INSTANCE_BYTE_ALIGNMENT == 0);

    OptixPipelineCompileOptions pipeline_compile_options() {
      OptixPipelineCompileOptions options{};
      options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
      options.numPayloadValues = 5;  // triangle, float distance (occlusion: ray index), u, v, mesh
      options.numAttributeValues = 2;
      options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
      options.pipelineLaunchParamsVariableName = "params";
#if OPTIX_VERSION >= 90100
      options.pipelineLaunchParamsSizeInBytes = sizeof(SceneLaunchParams);
#endif
      options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
      return options;
    }

    std::size_t aligned_bytes(std::size_t bytes) {
      constexpr std::size_t kAlignment = OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT;
      return (bytes + kAlignment - 1) / kAlignment * kAlignment;
    }

    // The instance structure input over instance_count instances at `instances` (device),
    // refittable and tuned for tracing.
    struct InstanceStructure {
      OptixBuildInput build_input{};
      OptixAccelBuildOptions build_options{};

      InstanceStructure(CUdeviceptr instances, std::size_t instance_count, bool refit) {
        build_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        build_input.instanceArray.instances = instances;
        build_input.instanceArray.numInstances = static_cast<unsigned int>(instance_count);
        build_options.buildFlags =
            OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        build_options.operation =
            refit ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;
      }
    };

    Status instance_structure_sizes(OptixDeviceContext context,
                                    std::size_t instance_count,
                                    OptixAccelBufferSizes& sizes) {
      // Sizing reads only the count; an aligned placeholder stands in for the instances.
      const InstanceStructure structure(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT, instance_count, false);
      return trace_detail::optix_status(optixAccelComputeMemoryUsage(context,
                                                                     &structure.build_options,
                                                                     &structure.build_input,
                                                                     1,
                                                                     &sizes),
                                        "SceneTracer: optixAccelComputeMemoryUsage failed");
    }

    // One mesh's GAS and the center of its float frame.
    struct MeshStructure {
      Vec3 center_m{0.0, 0.0, 0.0};
      OptixTraversableHandle handle = 0;
      internal::DeviceBuffer storage;
    };

    // The GAS of one surface slot: its grid shape (0 x 0 before its first build), float
    // vertices, index triples and output. A slot refits while its shape stays.
    struct SurfaceStructure {
      std::uint32_t nx = 0;
      std::uint32_t ny = 0;
      OptixTraversableHandle handle = 0;
      internal::DeviceBuffer gas_vertices_m, indices, storage;
    };

    // The triangle input of a surface grid, refittable and tuned for tracing. The input
    // points into this object, so it is filled in place and never copied.
    struct SurfaceInput {
      CUdeviceptr vertex_buffer = 0;
      unsigned int geometry_flags = OPTIX_GEOMETRY_FLAG_NONE;
      OptixBuildInput build_input{};
      OptixAccelBuildOptions build_options{};

      SurfaceInput(CUdeviceptr vertices,
                   CUdeviceptr indices,
                   std::uint32_t nx,
                   std::uint32_t ny,
                   bool refit)
          : vertex_buffer(vertices) {
        build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        OptixBuildInputTriangleArray& triangles = build_input.triangleArray;
        triangles.vertexBuffers = &vertex_buffer;
        triangles.numVertices = (nx + 1) * (ny + 1);
        triangles.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        triangles.vertexStrideInBytes = 3 * sizeof(float);
        triangles.indexBuffer = indices;
        triangles.numIndexTriplets = 2 * nx * ny;
        triangles.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        triangles.indexStrideInBytes = 3 * sizeof(std::uint32_t);
        triangles.flags = &geometry_flags;
        triangles.numSbtRecords = 1;
        build_options.buildFlags =
            OPTIX_BUILD_FLAG_ALLOW_UPDATE | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        build_options.operation =
            refit ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;
      }
      SurfaceInput(const SurfaceInput&) = delete;
      SurfaceInput& operator=(const SurfaceInput&) = delete;
    };

    // What one frame's instance structure was last built from: a refit needs the same
    // instances.
    struct FrameContents {
      bool built = false;
      std::vector<OptixTraversableHandle> instances;
    };

  }  // namespace

  struct SceneTracer::State {
    bool initialized = false;
    int device = -1;
    cudaStream_t stream = nullptr;  // uploads, GAS builds and host convenience calls
    OptixDeviceContext context = nullptr;
    trace_detail::TracePrograms programs;

    bool built = false;
    std::size_t triangle_count = 0;
    std::vector<std::uint32_t> face_offsets;     // per mesh
    std::vector<MeshStructure> meshes;           // per mesh
    std::vector<std::uint32_t> instance_meshes;  // the meshes with triangles, in order
    internal::DeviceBuffer vertices_m;           // double, mesh frames, every mesh in order
    internal::DeviceBuffer indices;              // global vertex indices
    internal::DeviceBuffer device_face_offsets;

    // Frames: one instance structure each, in one buffer at frame_stride_bytes, over the
    // meshes with triangles and up to surfaces_per_frame surface slots.
    std::uint32_t frame_capacity = 0;
    std::uint32_t surfaces_per_frame = 0;
    std::size_t frame_stride_bytes = 0;
    std::size_t scratch_bytes = 0;
    std::vector<FrameContents> frames;
    std::vector<SurfaceStructure> surfaces;  // [frame][surface slot]
    internal::DeviceBuffer frame_storage, frame_scratch, surface_scratch, device_instances,
        device_poses, device_handles, device_surfaces;
    PinnedBuffer host_instances, host_poses, host_handles, host_surfaces;
    CudaEvent poses_uploaded, frames_ready;

    internal::DeviceBuffer staged_rays;  // host convenience calls only
    internal::DeviceBuffer staged_results;

    State() = default;
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    ~State() {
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
    }

    [[nodiscard]] std::size_t mesh_count() const { return meshes.size(); }
    [[nodiscard]] std::size_t instance_count() const { return instance_meshes.size(); }
    // Instances a frame may hold: the meshes with triangles and its surface slots.
    [[nodiscard]] std::size_t frame_instances() const {
      return instance_count() + surfaces_per_frame;
    }

    Status initialize() {
      Status status = cuda_status(cudaGetDevice(&device));
      // cudaFree(nullptr) makes the runtime's primary context current for OptiX.
      if (is_ok(status)) status = cuda_status(cudaFree(nullptr));
      if (is_ok(status))
        status = cuda_status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      if (is_ok(status)) status = trace_detail::initialize_optix();
      if (is_ok(status))
        status =
            trace_detail::create_device_context(context,
                                                "SceneTracer: optixDeviceContextCreate failed");
      if (is_ok(status))
        status = programs.create(context,
                                 trace_detail::kSceneOptixIr,
                                 sizeof(trace_detail::kSceneOptixIr),
                                 pipeline_compile_options(),
                                 2,
                                 stream);
      if (is_ok(status)) status = poses_uploaded.create();
      if (is_ok(status)) status = frames_ready.create();
      if (is_ok(status)) initialized = true;
      return status;
    }

    // The concatenated double vertices, global indices and face offsets of every mesh.
    Status upload_meshes(const std::vector<const TriangleMesh*>& sources) {
      std::vector<Vec3> all_vertices_m;
      std::vector<std::array<std::uint32_t, 3>> all_indices;
      face_offsets.clear();
      std::size_t vertex_offset = 0;
      for (const TriangleMesh* mesh : sources) {
        face_offsets.push_back(static_cast<std::uint32_t>(all_indices.size()));
        all_vertices_m.insert(all_vertices_m.end(),
                              mesh->vertices_m.begin(),
                              mesh->vertices_m.end());
        for (const std::array<std::uint32_t, 3>& triangle : mesh->triangles)
          all_indices.push_back({static_cast<std::uint32_t>(triangle[0] + vertex_offset),
                                 static_cast<std::uint32_t>(triangle[1] + vertex_offset),
                                 static_cast<std::uint32_t>(triangle[2] + vertex_offset)});
        vertex_offset += mesh->vertices_m.size();
      }
      triangle_count = all_indices.size();
      Status status = queue_upload(all_vertices_m, vertices_m, stream);
      if (is_ok(status)) status = queue_upload(all_indices, indices, stream);
      if (is_ok(status)) status = queue_upload(face_offsets, device_face_offsets, stream);
      const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
      return is_ok(status) ? synchronized : status;
    }

    Status build_mesh(const TriangleMesh& mesh, MeshStructure& structure) const {
      const trace_detail::GasFrame frame = trace_detail::gas_frame(mesh);
      structure.center_m = frame.center_m;
      if (mesh.triangles.empty()) return success();
      internal::DeviceBuffer gas_vertices_m;
      internal::DeviceBuffer gas_indices;
      Status status = queue_upload(frame.vertices_m, gas_vertices_m, stream);
      if (is_ok(status)) status = queue_upload(mesh.triangles, gas_indices, stream);
      if (is_ok(status))
        status =
            trace_detail::build_compacted_gas(context,
                                              stream,
                                              trace_detail::device_address(gas_vertices_m.data()),
                                              trace_detail::device_address(gas_indices.data()),
                                              mesh.vertices_m.size(),
                                              mesh.triangles.size(),
                                              structure.storage,
                                              structure.handle);
      // The GAS keeps its own copy; the inputs are freed after the build finished.
      const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
      return is_ok(status) ? synchronized : status;
    }

    Status reserve_frames(std::uint32_t capacity, std::uint32_t surface_slots) {
      frame_capacity = capacity;
      surfaces_per_frame = surface_slots;
      frames.assign(capacity, FrameContents{});
      surfaces = std::vector<SurfaceStructure>(std::size_t{capacity} * surface_slots);
      if (frame_instances() == 0) return success();
      OptixAccelBufferSizes sizes{};
      Status status = instance_structure_sizes(context, frame_instances(), sizes);
      if (!is_ok(status)) return status;
      frame_stride_bytes = aligned_bytes(sizes.outputSizeInBytes);
      scratch_bytes = std::max(sizes.tempSizeInBytes, sizes.tempUpdateSizeInBytes);
      const std::size_t instance_bytes =
          std::size_t{capacity} * frame_instances() * sizeof(OptixInstance);
      const std::size_t pose_bytes = std::size_t{capacity} * mesh_count() * sizeof(InstancePose);
      const std::size_t handle_bytes = std::size_t{capacity} * sizeof(OptixTraversableHandle);
      const std::size_t surface_bytes =
          std::max<std::size_t>(surfaces.size(), 1) * sizeof(SurfaceRecord);
      status = frame_storage.reserve(std::size_t{capacity} * frame_stride_bytes);
      if (is_ok(status)) status = frame_scratch.reserve(scratch_bytes);
      if (is_ok(status)) status = device_instances.reserve(instance_bytes);
      if (is_ok(status)) status = device_poses.reserve(pose_bytes);
      if (is_ok(status)) status = device_handles.reserve(handle_bytes);
      if (is_ok(status)) status = device_surfaces.reserve(surface_bytes);
      if (is_ok(status)) status = allocate_pinned(instance_bytes, host_instances);
      if (is_ok(status)) status = allocate_pinned(pose_bytes, host_poses);
      if (is_ok(status)) status = allocate_pinned(handle_bytes, host_handles);
      if (is_ok(status)) status = allocate_pinned(surface_bytes, host_surfaces);
      return status;
    }

    // The mesh instances of a frame, from instance index 0: mesh instance_meshes[k] with its
    // GAS frame center c moved by the pose, x_frame = R x_gas + (R c + origin).
    void fill_mesh_instances(const InstancePose* poses, std::uint32_t frame) {
      auto* instances = static_cast<OptixInstance*>(host_instances.get());
      for (std::size_t k = 0; k < instance_count(); ++k) {
        const std::uint32_t mesh = instance_meshes[k];
        const InstancePose& pose = poses[std::size_t{frame} * mesh_count() + mesh];
        const Vec3& center_m = meshes[mesh].center_m;
        OptixInstance& instance = instances[std::size_t{frame} * frame_instances() + k];
        instance = OptixInstance{};
        for (int row = 0; row < 3; ++row) {
          const double translation_m = pose.rotation[row][0] * center_m[0] +
                                       pose.rotation[row][1] * center_m[1] +
                                       pose.rotation[row][2] * center_m[2] + pose.origin_m[row];
          for (int column = 0; column < 3; ++column)
            instance.transform[4 * row + column] = static_cast<float>(pose.rotation[row][column]);
          instance.transform[4 * row + 3] = static_cast<float>(translation_m);
        }
        instance.instanceId = mesh;
        instance.visibilityMask = 255;
        instance.flags = OPTIX_INSTANCE_FLAG_NONE;
        instance.traversableHandle = meshes[mesh].handle;
      }
    }

    // Surface slot `slot` of its frame: the grid's float GAS in place (refit while the
    // slot keeps its shape), its record for the any-hit refinement and its instance, a
    // translation to the grid's origin.
    Status place_surface(const FrameSurface& surface,
                         std::uint32_t local_slot,
                         std::size_t instance_index,
                         cudaStream_t build_stream) {
      const std::size_t slot = std::size_t{surface.frame} * surfaces_per_frame + local_slot;
      const SurfaceGrid& grid = surface.grid;
      SurfaceStructure& structure = surfaces[slot];
      const bool refit =
          structure.handle != 0 && structure.nx == grid.nx && structure.ny == grid.ny;
      const std::size_t vertex_count = (grid.nx + 1ull) * (grid.ny + 1ull);
      const std::size_t triangle_count = 2ull * grid.nx * grid.ny;
      Status status = success();
      if (!refit) {
        status = structure.gas_vertices_m.reserve(3 * vertex_count * sizeof(float));
        if (is_ok(status))
          status = structure.indices.reserve(3 * triangle_count * sizeof(std::uint32_t));
        if (is_ok(status))
          status = trace_detail::launch_surface_indices(
              grid.nx,
              grid.ny,
              static_cast<std::uint32_t*>(structure.indices.data()),
              build_stream);
      }
      if (is_ok(status))
        status = trace_detail::launch_surface_vertices(
            grid.vertices_m,
            grid.nx,
            grid.ny,
            static_cast<float*>(structure.gas_vertices_m.data()),
            build_stream);
      const SurfaceInput input(trace_detail::device_address(structure.gas_vertices_m.data()),
                               trace_detail::device_address(structure.indices.data()),
                               grid.nx,
                               grid.ny,
                               refit);
      OptixAccelBufferSizes sizes{};
      if (is_ok(status))
        status =
            trace_detail::optix_status(optixAccelComputeMemoryUsage(context,
                                                                    &input.build_options,
                                                                    &input.build_input,
                                                                    1,
                                                                    &sizes),
                                       "SceneTracer: surface optixAccelComputeMemoryUsage failed");
      const std::size_t temporary_bytes =
          refit ? sizes.tempUpdateSizeInBytes : sizes.tempSizeInBytes;
      if (is_ok(status) && !refit) status = structure.storage.reserve(sizes.outputSizeInBytes);
      if (is_ok(status) && surface_scratch.bytes() < temporary_bytes) {
        // A grown scratch must not be freed under an earlier build on the stream.
        status = cuda_status(cudaStreamSynchronize(build_stream));
        if (is_ok(status)) status = surface_scratch.reserve(temporary_bytes);
      }
      OptixTraversableHandle handle = 0;
      if (is_ok(status))
        status = trace_detail::optix_status(
            optixAccelBuild(context,
                            build_stream,
                            &input.build_options,
                            &input.build_input,
                            1,
                            trace_detail::device_address(surface_scratch.data()),
                            temporary_bytes,
                            trace_detail::device_address(structure.storage.data()),
                            refit ? structure.storage.bytes() : sizes.outputSizeInBytes,
                            &handle,
                            nullptr,
                            0),
            "SceneTracer: surface optixAccelBuild failed");
      if (!is_ok(status)) return status;
      structure.nx = grid.nx;
      structure.ny = grid.ny;
      structure.handle = handle;

      auto* records = static_cast<SurfaceRecord*>(host_surfaces.get());
      records[slot] = SurfaceRecord{grid.vertices_m,
                                    grid.nx,
                                    grid.ny,
                                    {grid.origin_m[0], grid.origin_m[1], grid.origin_m[2]},
                                    grid.face_base};
      auto* instances = static_cast<OptixInstance*>(host_instances.get());
      OptixInstance& instance =
          instances[std::size_t{surface.frame} * frame_instances() + instance_index];
      instance = OptixInstance{};
      for (int row = 0; row < 3; ++row) {
        instance.transform[4 * row + row] = 1.0f;
        instance.transform[4 * row + 3] = static_cast<float>(grid.origin_m[row]);
      }
      instance.instanceId = static_cast<unsigned int>(mesh_count() + slot);
      instance.visibilityMask = 255;
      instance.flags = OPTIX_INSTANCE_FLAG_NONE;
      instance.traversableHandle = handle;
      return success();
    }

    // Waits for the frames on stream, then queues the launches: one per ray, or with
    // sets_per_cell one per cell of sets_per_cell * rays_per_set rays (occlusion only).
    Status launch(bool occlusion,
                  const Ray* rays,
                  const std::uint32_t* frames,
                  std::size_t ray_count,
                  Hit* hits,
                  std::uint8_t* blocked,
                  cudaStream_t launch_stream,
                  unsigned rays_per_set = 0,
                  unsigned sets_per_cell = 0) const {
      const Status status = cuda_status(cudaStreamWaitEvent(launch_stream, frames_ready.get(), 0));
      if (!is_ok(status)) return status;
      const std::size_t cell_rays =
          sets_per_cell == 0 ? 1 : std::size_t(rays_per_set) * sets_per_cell;
      return trace_detail::launch_in_chunks<SceneLaunchParams>(
          programs,
          occlusion,
          ray_count / cell_rays,
          launch_stream,
          [&](SceneLaunchParams& launch_params, std::size_t first_cell) {
            const std::size_t first_ray = first_cell * cell_rays;
            launch_params.rays_per_set = rays_per_set;
            launch_params.sets_per_cell = sets_per_cell;
            launch_params.frames =
                static_cast<const OptixTraversableHandle*>(device_handles.data());
            launch_params.poses = static_cast<const InstancePoseRecord*>(device_poses.data());
            launch_params.mesh_count = static_cast<unsigned int>(mesh_count());
            launch_params.vertices_m = static_cast<const double*>(vertices_m.data());
            launch_params.indices = static_cast<const unsigned int*>(indices.data());
            launch_params.face_offsets =
                static_cast<const unsigned int*>(device_face_offsets.data());
            launch_params.surfaces = static_cast<const SurfaceRecord*>(device_surfaces.data());
            launch_params.rays = reinterpret_cast<const RayRecord*>(rays + first_ray);
            launch_params.ray_frames = frames != nullptr ? frames + first_ray : nullptr;
            launch_params.hits =
                hits != nullptr ? reinterpret_cast<HitRecord*>(hits + first_ray) : nullptr;
            launch_params.blocked = blocked != nullptr ? blocked + first_ray : nullptr;
          },
          trace_detail::kMaxLaunchRays / cell_rays);
    }

    Status check_ready() const {
      if (!built)
        return failure(StatusCode::invalid_argument, "SceneTracer: build() must succeed first");
      return trace_detail::check_current_device(device);
    }
  };

  SceneTracer::SceneTracer() : state_(std::make_unique<State>()) {}

  SceneTracer::~SceneTracer() = default;

  Status SceneTracer::estimate_build_bytes(const std::vector<const TriangleMesh*>& meshes,
                                           std::uint32_t frame_capacity,
                                           std::size_t& bytes) {
    bytes = 0;
    std::size_t total_bytes = trace_detail::kPipelineOverheadBytes;
    std::size_t instance_count = 0;
    for (const TriangleMesh* mesh : meshes) {
      Status status = trace_detail::check_gas_mesh(*mesh);
      std::size_t gas_bytes = 0;
      if (is_ok(status))
        status = trace_detail::estimate_gas_build_bytes(mesh->vertices_m.size(),
                                                        mesh->triangles.size(),
                                                        gas_bytes);
      if (!is_ok(status)) return status;
      instance_count += mesh->triangles.empty() ? 0 : 1;
      total_bytes += gas_bytes + mesh->vertices_m.size() * (sizeof(Vec3) + 3 * sizeof(float)) +
                     2 * mesh->triangles.size() * sizeof(mesh->triangles[0]) +
                     sizeof(std::uint32_t);
    }
    if (instance_count > 0) {
      Status status = trace_detail::initialize_optix();
      OptixDeviceContext context = nullptr;
      if (is_ok(status))
        status = trace_detail::create_device_context(
            context,
            "SceneTracer::estimate_build_bytes: optixDeviceContextCreate failed");
      OptixAccelBufferSizes sizes{};
      if (is_ok(status)) status = instance_structure_sizes(context, instance_count, sizes);
      if (context != nullptr) optixDeviceContextDestroy(context);
      if (!is_ok(status)) return status;
      total_bytes +=
          std::size_t{frame_capacity} *
              (aligned_bytes(sizes.outputSizeInBytes) + instance_count * sizeof(OptixInstance) +
               meshes.size() * sizeof(InstancePose) + sizeof(OptixTraversableHandle)) +
          std::max(sizes.tempSizeInBytes, sizes.tempUpdateSizeInBytes);
    }
    bytes = total_bytes;
    return success();
  }

  Status SceneTracer::build(const std::vector<const TriangleMesh*>& meshes,
                            std::uint32_t frame_capacity,
                            std::uint32_t surfaces_per_frame) {
    if (frame_capacity == 0)
      return failure(StatusCode::invalid_argument, "SceneTracer: frame_capacity must be >= 1");
    std::size_t triangle_total = 0;
    std::size_t vertex_total = 0;
    for (const TriangleMesh* mesh : meshes) {
      if (mesh == nullptr) return failure(StatusCode::invalid_argument, "SceneTracer: null mesh");
      const Status status = trace_detail::check_gas_mesh(*mesh);
      if (!is_ok(status)) return status;
      triangle_total += mesh->triangles.size();
      vertex_total += mesh->vertices_m.size();
    }
    if (vertex_total > std::numeric_limits<std::uint32_t>::max() ||
        triangle_total >= std::numeric_limits<std::uint32_t>::max() ||
        meshes.size() >= std::numeric_limits<std::uint32_t>::max())
      return failure(StatusCode::invalid_argument, "SceneTracer: scene too large");

    // A rebuild starts from a fresh state, so no frame refits against an old structure.
    state_ = std::make_unique<State>();
    State& state = *state_;
    Status status = state.initialize();
    if (!is_ok(status)) return status;
    state.meshes.resize(meshes.size());
    for (std::size_t mesh = 0; mesh < meshes.size() && is_ok(status); ++mesh) {
      status = state.build_mesh(*meshes[mesh], state.meshes[mesh]);
      if (!meshes[mesh]->triangles.empty())
        state.instance_meshes.push_back(static_cast<std::uint32_t>(mesh));
    }
    if (is_ok(status)) status = state.upload_meshes(meshes);
    if (is_ok(status)) status = state.reserve_frames(frame_capacity, surfaces_per_frame);
    if (!is_ok(status)) return status;
    state.built = true;
    return success();
  }

  Status SceneTracer::set_frames(const InstancePose* poses,
                                 std::uint32_t frame_count,
                                 std::span<const FrameSurface> surfaces,
                                 cudaStream_t stream) {
    State& state = *state_;
    Status status = state.check_ready();
    if (!is_ok(status)) return status;
    if (frame_count == 0 || frame_count > state.frame_capacity || poses == nullptr)
      return failure(StatusCode::invalid_argument,
                     "SceneTracer::set_frames: frame_count must be in 1..frame_capacity");
    if (state.frame_instances() == 0)
      return cuda_status(cudaEventRecord(state.frames_ready.get(), stream));

    // The pinned rows are rewritten once the previous call's uploads have read them.
    status = cuda_status(cudaEventSynchronize(state.poses_uploaded.get()));
    if (!is_ok(status)) return status;
    const std::size_t pose_bytes =
        std::size_t{frame_count} * state.mesh_count() * sizeof(InstancePose);
    std::memcpy(state.host_poses.get(), poses, pose_bytes);
    std::vector<std::size_t> instance_counts(frame_count, state.instance_count());
    for (std::uint32_t frame = 0; frame < frame_count; ++frame)
      state.fill_mesh_instances(poses, frame);
    for (std::size_t index = 0; index < surfaces.size() && is_ok(status); ++index) {
      const FrameSurface& surface = surfaces[index];
      if (surface.frame >= frame_count ||
          (index > 0 && surface.frame < surfaces[index - 1].frame) ||
          instance_counts[surface.frame] >= state.frame_instances())
        return failure(StatusCode::invalid_argument,
                       "SceneTracer::set_frames: surfaces must be in frame order, at most "
                       "surfaces_per_frame each");
      const std::size_t local_slot = instance_counts[surface.frame] - state.instance_count();
      status = state.place_surface(surface,
                                   static_cast<std::uint32_t>(local_slot),
                                   instance_counts[surface.frame],
                                   stream);
      ++instance_counts[surface.frame];
    }
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(state.device_poses.data(),
                                           state.host_poses.get(),
                                           pose_bytes,
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(
          state.device_instances.data(),
          state.host_instances.get(),
          std::size_t{frame_count} * state.frame_instances() * sizeof(OptixInstance),
          cudaMemcpyHostToDevice,
          stream));
    if (is_ok(status) && !state.surfaces.empty())
      status = cuda_status(cudaMemcpyAsync(state.device_surfaces.data(),
                                           state.host_surfaces.get(),
                                           state.surfaces.size() * sizeof(SurfaceRecord),
                                           cudaMemcpyHostToDevice,
                                           stream));

    // A frame refits while it keeps its instances; a changed instance list rebuilds it.
    bool handles_changed = false;
    auto* handles = static_cast<OptixTraversableHandle*>(state.host_handles.get());
    const auto* instances = static_cast<const OptixInstance*>(state.host_instances.get());
    for (std::uint32_t frame = 0; frame < frame_count && is_ok(status); ++frame) {
      const OptixInstance* first = instances + std::size_t{frame} * state.frame_instances();
      std::vector<OptixTraversableHandle> contents;
      for (std::size_t k = 0; k < instance_counts[frame]; ++k)
        contents.push_back(first[k].traversableHandle);
      FrameContents& previous = state.frames[frame];
      const bool refit = previous.built && previous.instances == contents;
      const CUdeviceptr device_instances =
          trace_detail::device_address(state.device_instances.data()) +
          std::size_t{frame} * state.frame_instances() * sizeof(OptixInstance);
      const InstanceStructure structure(device_instances, instance_counts[frame], refit);
      OptixTraversableHandle handle = 0;
      status = trace_detail::optix_status(
          optixAccelBuild(state.context,
                          stream,
                          &structure.build_options,
                          &structure.build_input,
                          1,
                          trace_detail::device_address(state.frame_scratch.data()),
                          state.scratch_bytes,
                          trace_detail::device_address(state.frame_storage.data()) +
                              std::size_t{frame} * state.frame_stride_bytes,
                          state.frame_stride_bytes,
                          &handle,
                          nullptr,
                          0),
          "SceneTracer::set_frames: optixAccelBuild failed");
      if (is_ok(status) && (!previous.built || handles[frame] != handle)) {
        handles[frame] = handle;
        handles_changed = true;
      }
      previous.built = is_ok(status);
      previous.instances = std::move(contents);
    }
    if (is_ok(status) && handles_changed)
      status = cuda_status(
          cudaMemcpyAsync(state.device_handles.data(),
                          handles,
                          std::size_t{state.frame_capacity} * sizeof(OptixTraversableHandle),
                          cudaMemcpyHostToDevice,
                          stream));
    // Recorded after a failure too: the next call waits for every pinned read, and the
    // queries for whatever was queued.
    const Status uploaded = cuda_status(cudaEventRecord(state.poses_uploaded.get(), stream));
    status = is_ok(status) ? uploaded : status;
    const Status recorded = cuda_status(cudaEventRecord(state.frames_ready.get(), stream));
    return is_ok(status) ? recorded : status;
  }

  Status SceneTracer::trace_in_frames(const Ray* rays,
                                      const std::uint32_t* frames,
                                      std::size_t ray_count,
                                      Hit* hits,
                                      cudaStream_t stream) {
    State& state = *state_;
    const Status status = state.check_ready();
    if (!is_ok(status)) return status;
    if (ray_count == 0) return success();
    if (rays == nullptr || hits == nullptr)
      return failure(StatusCode::invalid_argument, "SceneTracer: null device pointer");
    if (state.frame_instances() == 0) return trace_detail::fill_misses(hits, ray_count, stream);
    return state.launch(false, rays, frames, ray_count, hits, nullptr, stream);
  }

  Status SceneTracer::occluded_in_frames(const Ray* rays,
                                         const std::uint32_t* frames,
                                         std::size_t ray_count,
                                         std::uint8_t* blocked,
                                         cudaStream_t stream) {
    State& state = *state_;
    const Status status = state.check_ready();
    if (!is_ok(status)) return status;
    if (ray_count == 0) return success();
    if (rays == nullptr || blocked == nullptr)
      return failure(StatusCode::invalid_argument, "SceneTracer: null device pointer");
    if (state.frame_instances() == 0)
      return cuda_status(cudaMemsetAsync(blocked, 0, ray_count, stream));
    return state.launch(true, rays, frames, ray_count, nullptr, blocked, stream);
  }

  Status SceneTracer::occluded_sets_in_frames(const Ray* rays,
                                              const std::uint32_t* frames,
                                              std::size_t cell_count,
                                              unsigned rays_per_set,
                                              unsigned sets_per_cell,
                                              std::uint8_t* blocked,
                                              cudaStream_t stream) {
    State& state = *state_;
    const Status status = state.check_ready();
    if (!is_ok(status)) return status;
    if (rays_per_set == 0 || sets_per_cell == 0)
      return failure(StatusCode::invalid_argument, "SceneTracer: empty ray sets");
    if (std::size_t(rays_per_set) * sets_per_cell > trace_detail::kMaxLaunchRays)
      return failure(StatusCode::invalid_argument,
                     "SceneTracer: a cell's ray sets exceed one launch");
    const std::size_t ray_count = cell_count * rays_per_set * sets_per_cell;
    if (ray_count == 0) return success();
    if (rays == nullptr || blocked == nullptr)
      return failure(StatusCode::invalid_argument, "SceneTracer: null device pointer");
    if (state.frame_instances() == 0)
      return cuda_status(cudaMemsetAsync(blocked, 0, ray_count, stream));
    return state.launch(true,
                        rays,
                        frames,
                        ray_count,
                        nullptr,
                        blocked,
                        stream,
                        rays_per_set,
                        sets_per_cell);
  }

  Status SceneTracer::trace(const std::vector<Ray>& rays, std::vector<Hit>& hits) {
    State& state = *state_;
    Status status = state.check_ready();
    if (is_ok(status)) status = trace_detail::check_rays(rays);
    if (!is_ok(status)) return status;
    return trace_detail::run_staged(
        rays,
        hits,
        state.staged_rays,
        state.staged_results,
        state.stream,
        [&](const Ray* device_rays, Hit* out) {
          return trace_in_frames(device_rays, nullptr, rays.size(), out, state.stream);
        });
  }

  Status SceneTracer::occluded(const std::vector<Ray>& rays, std::vector<std::uint8_t>& blocked) {
    State& state = *state_;
    Status status = state.check_ready();
    if (is_ok(status)) status = trace_detail::check_rays(rays);
    if (!is_ok(status)) return status;
    return trace_detail::run_staged(
        rays,
        blocked,
        state.staged_rays,
        state.staged_results,
        state.stream,
        [&](const Ray* device_rays, std::uint8_t* out) {
          return occluded_in_frames(device_rays, nullptr, rays.size(), out, state.stream);
        });
  }

  const double* SceneTracer::vertices_m() const {
    return static_cast<const double*>(state_->vertices_m.data());
  }

  const std::uint32_t* SceneTracer::indices() const {
    return static_cast<const std::uint32_t*>(state_->indices.data());
  }

  std::size_t SceneTracer::mesh_count() const { return state_->mesh_count(); }

  std::size_t SceneTracer::triangle_count() const { return state_->triangle_count; }

  std::size_t SceneTracer::face_offset(std::size_t mesh) const {
    return state_->face_offsets[mesh];
  }

  std::uint32_t SceneTracer::frame_capacity() const { return state_->frame_capacity; }

}  // namespace curf::complex_scene
