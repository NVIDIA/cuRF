// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host setup shared by the single-mesh Tracer and the SceneTracer: OptiX status
 *        mapping, the device context, one program set (module, programs, pipeline and
 *        shader binding table), the float GAS frame of a mesh, compacted triangle GAS
 *        builds, chunked launches and the staged host calls.
 */
#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <optix_types.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf_internal/device_buffer.hpp>
#include <utility>
#include <vector>

#include "mesh/geometry.hpp"
#include "mesh/mesh.hpp"
#include "trace/ray_queries.hpp"

namespace curf::complex_scene::trace_detail {

  // OptiX limits one launch to 2^30 indices.
  inline constexpr std::size_t kMaxLaunchRays = std::size_t{1} << 30;

  // Shader binding table, launch parameters, OptiX module and pipeline (including its
  // per-thread stack memory) and allocation rounding. An allowance, not a measurement;
  // a pipeline with maxTraceDepth 1 and four small programs needs far less.
  inline constexpr std::size_t kPipelineOverheadBytes = std::size_t{32} << 20;

  // OptixResult as a Status: out_of_memory for OptiX allocation failures, internal
  // otherwise. A failure is also printed with its code.
  Status optix_status(OptixResult result, const char* message);

  CUdeviceptr device_address(const void* pointer);

  // Loads the driver's OptiX library into the process-wide function table once.
  Status initialize_optix();

  // An OptiX device context on the current CUDA context, logging errors to stderr.
  Status create_device_context(OptixDeviceContext& context, const char* message);

  // invalid_argument unless the current CUDA device is `device` (the one built on).
  Status check_current_device(int device);

  // A mesh one GAS can hold: finite vertices, indices in range, counts below 2^32.
  Status check_gas_mesh(const TriangleMesh& mesh);

  // Host-side ray check: a finite origin, a unit direction (within 1e-6) and a finite
  // max_distance_m > 0.
  Status check_rays(const std::vector<Ray>& rays);

  // A mesh in the float frame of its GAS: the bounding-box center (the origin for an empty
  // mesh), the vertices relative to it in float, and the largest |vertex - center|. Float
  // rounding then scales with the mesh size, not with its distance from the scene origin.
  struct GasFrame {
    Vec3 center_m{0.0, 0.0, 0.0};
    double precision_scale_m = 0.0;
    std::vector<float> vertices_m;  // x, y, z per vertex
  };
  GasFrame gas_frame(const TriangleMesh& mesh);

  // Queues a miss (triangle -1, distance +infinity) into each of hits[0 .. count).
  Status fill_misses(Hit* hits, std::size_t count, cudaStream_t stream);

  // A host convenience call: copies rays to staged device memory, runs
  // device_call(device_rays, device_results) on stream, copies the results back into
  // results (resized to the ray count) and waits for stream.
  template <class Result, class DeviceCall>
  Status run_staged(const std::vector<Ray>& rays,
                    std::vector<Result>& results,
                    internal::DeviceBuffer& staged_rays,
                    internal::DeviceBuffer& staged_results,
                    cudaStream_t stream,
                    DeviceCall device_call) {
    std::vector<Result> staged(rays.size());
    if (!rays.empty()) {
      Status status = staged_rays.reserve(rays.size() * sizeof(Ray));
      if (is_ok(status)) status = staged_results.reserve(rays.size() * sizeof(Result));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(staged_rays.data(),
                                             rays.data(),
                                             rays.size() * sizeof(Ray),
                                             cudaMemcpyHostToDevice,
                                             stream));
      if (is_ok(status))
        status = device_call(static_cast<const Ray*>(staged_rays.data()),
                             static_cast<Result*>(staged_results.data()));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(staged.data(),
                                             staged_results.data(),
                                             rays.size() * sizeof(Result),
                                             cudaMemcpyDeviceToHost,
                                             stream));
      const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
      status = is_ok(status) ? synchronized : status;
      if (!is_ok(status)) return status;
    }
    results = std::move(staged);
    return success();
  }

  /**
   * One OptiX module from embedded OptiX IR with the programs every tracer uses:
   * __raygen__nearest, __raygen__occluded, __miss__none and one hit group of
   * __closesthit__nearest and __anyhit__in_range, linked into a pipeline with trace depth
   * 1, and the shader binding table of both ray kinds. Nearest-hit rays use the hit
   * group's closest-hit program, occlusion rays disable it; both use its any-hit filter.
   */
  class TracePrograms {
   public:
    TracePrograms() = default;
    TracePrograms(const TracePrograms&) = delete;
    TracePrograms& operator=(const TracePrograms&) = delete;
    ~TracePrograms() { release(); }

    // The SBT upload runs on stream, which is synchronized before return. A failure
    // leaves nothing created.
    Status create(OptixDeviceContext context,
                  const unsigned char* optix_ir,
                  std::size_t optix_ir_bytes,
                  const OptixPipelineCompileOptions& compile_options,
                  unsigned max_traversable_graph_depth,
                  cudaStream_t stream);
    void release();

    // Queues one launch of `width` rays whose launch parameters are at params (device).
    Status launch(bool occlusion,
                  CUdeviceptr params,
                  std::size_t params_bytes,
                  unsigned width,
                  cudaStream_t stream) const;

   private:
    // Record order in the shader binding table buffer.
    enum Slot : std::size_t { kRaygenNearest, kRaygenOccluded, kMiss, kHitGroup, kSlotCount };

    Status create_module(OptixDeviceContext context,
                         const unsigned char* optix_ir,
                         std::size_t optix_ir_bytes,
                         const OptixPipelineCompileOptions& compile_options);
    Status create_program_groups(OptixDeviceContext context);
    Status create_pipeline(OptixDeviceContext context,
                           const OptixPipelineCompileOptions& compile_options,
                           unsigned max_traversable_graph_depth);
    Status create_shader_binding_table(cudaStream_t stream);

    OptixModule module_ = nullptr;
    std::array<OptixProgramGroup, kSlotCount> groups_{};
    OptixPipeline pipeline_ = nullptr;
    internal::DeviceBuffer sbt_;
    OptixShaderBindingTable nearest_table_{};
    OptixShaderBindingTable occluded_table_{};
  };

  // The triangle GAS build input and options of one mesh: float vertices, unsigned index
  // triples, no culling or forced opacity (the any-hit filter runs for every candidate),
  // fast trace and compaction. The input points into this object, so it is filled in
  // place and never copied.
  struct GasDescription {
    CUdeviceptr vertex_buffer = 0;
    unsigned int geometry_flags = 0;
    OptixBuildInput build_input{};
    OptixAccelBuildOptions build_options{};

    GasDescription(CUdeviceptr vertices,
                   CUdeviceptr indices,
                   std::size_t vertex_count,
                   std::size_t triangle_count);
    GasDescription(const GasDescription&) = delete;
    GasDescription& operator=(const GasDescription&) = delete;
  };

  // Builds the GAS of float vertices and index triples already queued on stream, compacts
  // it and waits for stream, so later launches on any stream see the complete GAS.
  Status build_compacted_gas(OptixDeviceContext context,
                             cudaStream_t stream,
                             CUdeviceptr vertices,
                             CUdeviceptr indices,
                             std::size_t vertex_count,
                             std::size_t triangle_count,
                             internal::DeviceBuffer& storage,
                             OptixTraversableHandle& handle);

  // Peak device bytes of build_compacted_gas for a mesh of this size: scratch, the
  // uncompacted output, the compacted-size word and the compacted copy. Uses the current
  // CUDA device and a temporary OptiX context; 0 for an empty mesh.
  Status estimate_gas_build_bytes(std::size_t vertex_count,
                                  std::size_t triangle_count,
                                  std::size_t& bytes);

  /**
   * Queues launches of at most chunk_rays_limit launch indices (rays, or cells of rays) each on
   * stream, each chunk with its own parameter block in stream-ordered memory.
   * fill(params, first) sets one chunk's block, first being its first launch index (a ray, or a
   * cell in set mode); LaunchParams::ray_count then receives the chunk's count of indices.
   */
  template <class LaunchParams, class Fill>
  Status launch_in_chunks(const TracePrograms& programs,
                          bool occlusion,
                          std::size_t ray_count,
                          cudaStream_t stream,
                          Fill fill,
                          std::size_t chunk_rays_limit = kMaxLaunchRays) {
    const std::size_t chunk_count = (ray_count + chunk_rays_limit - 1) / chunk_rays_limit;
    std::vector<LaunchParams> chunk_params(chunk_count);
    for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
      const std::size_t first_ray = chunk * chunk_rays_limit;
      const std::size_t chunk_rays = std::min(chunk_rays_limit, ray_count - first_ray);
      fill(chunk_params[chunk], first_ray);
      chunk_params[chunk].ray_count = static_cast<unsigned int>(chunk_rays);
    }

    const std::size_t params_bytes = chunk_count * sizeof(LaunchParams);
    void* device_params = nullptr;
    Status status = cuda_status(cudaMallocAsync(&device_params, params_bytes, stream));
    if (!is_ok(status)) return status;
    // A pageable source is staged before cudaMemcpyAsync returns.
    status = cuda_status(cudaMemcpyAsync(device_params,
                                         chunk_params.data(),
                                         params_bytes,
                                         cudaMemcpyHostToDevice,
                                         stream));
    for (std::size_t chunk = 0; chunk < chunk_count && is_ok(status); ++chunk)
      status = programs.launch(occlusion,
                               device_address(device_params) + chunk * sizeof(LaunchParams),
                               sizeof(LaunchParams),
                               chunk_params[chunk].ray_count,
                               stream);
    const Status freed = cuda_status(cudaFreeAsync(device_params, stream));
    return is_ok(status) ? freed : status;
  }

}  // namespace curf::complex_scene::trace_detail
