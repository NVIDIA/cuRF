// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// OptiX host setup shared by the tracers. This file owns the OptiX function table
// (optix_function_table_definition.h); no other file of the library may include it.

#include "trace/optix_support.hpp"

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>

namespace curf::complex_scene::trace_detail {
  namespace {

    struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
      char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    };

    // Like optix_status, and prints the compiler or linker log on failure.
    Status optix_status_with_log(OptixResult result,
                                 const char* message,
                                 const char* log,
                                 std::size_t log_bytes) {
      if (result != OPTIX_SUCCESS && log_bytes > 1 && log[0] != '\0') {
        std::fprintf(stderr, "complex_scene tracer: OptiX log: %s\n", log);
      }
      return optix_status(result, message);
    }

    // Host-side ray check: |direction| may differ from 1 by float rounding only.
    constexpr double kUnitDirectionTolerance = 1e-6;

    bool finite(const Vec3& value) {
      return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
    }

    void log_callback(unsigned int level,
                      const char* tag,
                      const char* message,
                      void* /*callback_data*/) {
      std::fprintf(stderr,
                   "complex_scene tracer: OptiX[%u] %s: %s\n",
                   level,
                   tag != nullptr ? tag : "",
                   message != nullptr ? message : "");
    }

  }  // namespace

  Status optix_status(OptixResult result, const char* message) {
    if (result == OPTIX_SUCCESS) {
      return success();
    }
    std::fprintf(stderr,
                 "complex_scene tracer: %s (OptixResult %d)\n",
                 message,
                 static_cast<int>(result));
    const bool out_of_memory =
        result == OPTIX_ERROR_HOST_OUT_OF_MEMORY || result == OPTIX_ERROR_DEVICE_OUT_OF_MEMORY;
    return failure(out_of_memory ? StatusCode::out_of_memory : StatusCode::internal, message);
  }

  CUdeviceptr device_address(const void* pointer) {
    return static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(pointer));
  }

  Status initialize_optix() {
    static const OptixResult kOptixInitResult = optixInit();
    return optix_status(kOptixInitResult,
                        "Tracer: optixInit failed (driver incompatible with selected OptiX SDK?)");
  }

  Status create_device_context(OptixDeviceContext& context, const char* message) {
    OptixDeviceContextOptions context_options{};
    context_options.logCallbackFunction = &log_callback;
    context_options.logCallbackLevel = 2;  // errors
    // A null CUcontext selects the current one.
    return optix_status(optixDeviceContextCreate(nullptr, &context_options, &context), message);
  }

  Status check_current_device(int device) {
    int current_device = -1;
    const Status status = cuda_status(cudaGetDevice(&current_device));
    if (!is_ok(status)) {
      return status;
    }
    if (current_device != device) {
      return failure(StatusCode::invalid_argument,
                     "Tracer: the current CUDA device differs from the one it was built on");
    }
    return success();
  }

  Status check_gas_mesh(const TriangleMesh& mesh) {
    if (mesh.vertices_m.size() > std::numeric_limits<unsigned int>::max() ||
        mesh.triangles.size() >= std::numeric_limits<unsigned int>::max()) {
      return failure(StatusCode::invalid_argument, "Tracer: mesh too large for one GAS");
    }
    for (const Vec3& vertex : mesh.vertices_m) {
      if (!finite(vertex)) {
        return failure(StatusCode::invalid_argument, "Tracer: non-finite vertex");
      }
    }
    for (const std::array<std::uint32_t, 3>& triangle : mesh.triangles) {
      for (const std::uint32_t index : triangle) {
        if (index >= mesh.vertices_m.size()) {
          return failure(StatusCode::invalid_argument, "Tracer: vertex index out of range");
        }
      }
    }
    return success();
  }

  Status check_rays(const std::vector<Ray>& rays) {
    for (const Ray& ray : rays) {
      if (!finite(ray.origin_m) || !finite(ray.direction) ||
          !(std::abs(norm(ray.direction) - 1.0) <= kUnitDirectionTolerance) ||
          !std::isfinite(ray.max_distance_m) || !(ray.max_distance_m > 0.0)) {
        return failure(StatusCode::invalid_argument,
                       "Tracer: a ray needs a finite origin, a unit direction and a finite "
                       "max_distance_m > 0");
      }
    }
    return success();
  }

  GasFrame gas_frame(const TriangleMesh& mesh) {
    GasFrame frame;
    if (!mesh.vertices_m.empty()) {
      Vec3 lowest_m = mesh.vertices_m.front();
      Vec3 highest_m = mesh.vertices_m.front();
      for (const Vec3& vertex_m : mesh.vertices_m) {
        for (int axis = 0; axis < 3; ++axis) {
          lowest_m[axis] = std::min(lowest_m[axis], vertex_m[axis]);
          highest_m[axis] = std::max(highest_m[axis], vertex_m[axis]);
        }
      }
      frame.center_m = scaled(sum(lowest_m, highest_m), 0.5);
    }
    frame.vertices_m.reserve(3 * mesh.vertices_m.size());
    for (const Vec3& vertex : mesh.vertices_m) {
      const Vec3 relative_m = difference(vertex, frame.center_m);
      frame.precision_scale_m = std::max(frame.precision_scale_m, norm(relative_m));
      for (const double coordinate_m : relative_m) {
        frame.vertices_m.push_back(static_cast<float>(coordinate_m));
      }
    }
    return frame;
  }

  Status fill_misses(Hit* hits, std::size_t count, cudaStream_t stream) {
    const Hit miss{std::numeric_limits<double>::infinity(), -1, 0.0f, 0.0f};
    const std::vector<Hit> misses(count, miss);
    // A pageable source is staged before cudaMemcpyAsync returns.
    return cuda_status(
        cudaMemcpyAsync(hits, misses.data(), count * sizeof(Hit), cudaMemcpyHostToDevice, stream));
  }

  Status TracePrograms::create(OptixDeviceContext context,
                               const unsigned char* optix_ir,
                               std::size_t optix_ir_bytes,
                               const OptixPipelineCompileOptions& compile_options,
                               unsigned max_traversable_graph_depth,
                               cudaStream_t stream) {
    Status status = create_module(context, optix_ir, optix_ir_bytes, compile_options);
    if (is_ok(status)) status = create_program_groups(context);
    if (is_ok(status))
      status = create_pipeline(context, compile_options, max_traversable_graph_depth);
    if (is_ok(status)) status = create_shader_binding_table(stream);
    if (!is_ok(status)) release();
    return status;
  }

  void TracePrograms::release() {
    if (pipeline_ != nullptr) {
      optixPipelineDestroy(pipeline_);
    }
    for (OptixProgramGroup& group : groups_) {
      if (group != nullptr) {
        optixProgramGroupDestroy(group);
      }
      group = nullptr;
    }
    if (module_ != nullptr) {
      optixModuleDestroy(module_);
    }
    sbt_.release();
    pipeline_ = nullptr;
    module_ = nullptr;
  }

  Status TracePrograms::create_module(OptixDeviceContext context,
                                      const unsigned char* optix_ir,
                                      std::size_t optix_ir_bytes,
                                      const OptixPipelineCompileOptions& compile_options) {
    std::array<char, 4096> log{};
    std::size_t log_bytes = log.size();
    OptixModuleCompileOptions module_options{};
    module_options.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    const OptixResult result = optixModuleCreate(context,
                                                 &module_options,
                                                 &compile_options,
                                                 reinterpret_cast<const char*>(optix_ir),
                                                 optix_ir_bytes,
                                                 log.data(),
                                                 &log_bytes,
                                                 &module_);
    return optix_status_with_log(result, "Tracer: optixModuleCreate failed", log.data(), log_bytes);
  }

  Status TracePrograms::create_program_groups(OptixDeviceContext context) {
    std::array<OptixProgramGroupDesc, kSlotCount> descriptions{};
    descriptions[kRaygenNearest].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descriptions[kRaygenNearest].raygen.module = module_;
    descriptions[kRaygenNearest].raygen.entryFunctionName = "__raygen__nearest";
    descriptions[kRaygenOccluded].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descriptions[kRaygenOccluded].raygen.module = module_;
    descriptions[kRaygenOccluded].raygen.entryFunctionName = "__raygen__occluded";
    descriptions[kMiss].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    descriptions[kMiss].miss.module = module_;
    descriptions[kMiss].miss.entryFunctionName = "__miss__none";
    descriptions[kHitGroup].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descriptions[kHitGroup].hitgroup.moduleCH = module_;
    descriptions[kHitGroup].hitgroup.entryFunctionNameCH = "__closesthit__nearest";
    descriptions[kHitGroup].hitgroup.moduleAH = module_;
    descriptions[kHitGroup].hitgroup.entryFunctionNameAH = "__anyhit__in_range";
    const OptixProgramGroupOptions group_options{};
    std::array<char, 4096> log{};
    std::size_t log_bytes = log.size();
    const OptixResult result = optixProgramGroupCreate(context,
                                                       descriptions.data(),
                                                       kSlotCount,
                                                       &group_options,
                                                       log.data(),
                                                       &log_bytes,
                                                       groups_.data());
    return optix_status_with_log(result,
                                 "Tracer: optixProgramGroupCreate failed",
                                 log.data(),
                                 log_bytes);
  }

  Status TracePrograms::create_pipeline(OptixDeviceContext context,
                                        const OptixPipelineCompileOptions& compile_options,
                                        unsigned max_traversable_graph_depth) {
    OptixPipelineLinkOptions link_options{};
    link_options.maxTraceDepth = 1;
#if OPTIX_VERSION >= 90100
    link_options.maxTraversableGraphDepth = max_traversable_graph_depth;
#endif
    std::array<char, 4096> log{};
    std::size_t log_bytes = log.size();
    const OptixResult result = optixPipelineCreate(context,
                                                   &compile_options,
                                                   &link_options,
                                                   groups_.data(),
                                                   kSlotCount,
                                                   log.data(),
                                                   &log_bytes,
                                                   &pipeline_);
    Status status =
        optix_status_with_log(result, "Tracer: optixPipelineCreate failed", log.data(), log_bytes);
    if (!is_ok(status)) {
      return status;
    }

    OptixStackSizes stack_sizes{};
    for (OptixProgramGroup group : groups_) {
      status = optix_status(optixUtilAccumulateStackSizes(group, &stack_sizes, pipeline_),
                            "Tracer: optixUtilAccumulateStackSizes failed");
      if (!is_ok(status)) {
        return status;
      }
    }
    unsigned int callable_from_traversal_bytes = 0;
    unsigned int callable_from_state_bytes = 0;
    unsigned int continuation_bytes = 0;
    status = optix_status(optixUtilComputeStackSizes(&stack_sizes,
                                                     link_options.maxTraceDepth,
                                                     0,
                                                     0,
                                                     &callable_from_traversal_bytes,
                                                     &callable_from_state_bytes,
                                                     &continuation_bytes),
                          "Tracer: optixUtilComputeStackSizes failed");
    if (!is_ok(status)) {
      return status;
    }
    return optix_status(optixPipelineSetStackSize(pipeline_,
                                                  callable_from_traversal_bytes,
                                                  callable_from_state_bytes,
                                                  continuation_bytes,
                                                  max_traversable_graph_depth),
                        "Tracer: optixPipelineSetStackSize failed");
  }

  Status TracePrograms::create_shader_binding_table(cudaStream_t stream) {
    std::array<SbtRecord, kSlotCount> records{};
    for (std::size_t slot = 0; slot < kSlotCount; ++slot) {
      const Status status = optix_status(optixSbtRecordPackHeader(groups_[slot], &records[slot]),
                                         "Tracer: optixSbtRecordPackHeader failed");
      if (!is_ok(status)) {
        return status;
      }
    }
    Status status = sbt_.reserve(sizeof(records));
    if (is_ok(status)) {
      status = cuda_status(cudaMemcpyAsync(sbt_.data(),
                                           records.data(),
                                           sizeof(records),
                                           cudaMemcpyHostToDevice,
                                           stream));
    }
    if (is_ok(status)) {
      status = cuda_status(cudaStreamSynchronize(stream));
    }
    if (!is_ok(status)) {
      return status;
    }

    const CUdeviceptr sbt_base = device_address(sbt_.data());
    OptixShaderBindingTable table{};
    table.missRecordBase = sbt_base + kMiss * sizeof(SbtRecord);
    table.missRecordStrideInBytes = sizeof(SbtRecord);
    table.missRecordCount = 1;
    table.hitgroupRecordBase = sbt_base + kHitGroup * sizeof(SbtRecord);
    table.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
    table.hitgroupRecordCount = 1;
    nearest_table_ = table;
    nearest_table_.raygenRecord = sbt_base + kRaygenNearest * sizeof(SbtRecord);
    occluded_table_ = table;
    occluded_table_.raygenRecord = sbt_base + kRaygenOccluded * sizeof(SbtRecord);
    return success();
  }

  Status TracePrograms::launch(bool occlusion,
                               CUdeviceptr params,
                               std::size_t params_bytes,
                               unsigned width,
                               cudaStream_t stream) const {
    return optix_status(optixLaunch(pipeline_,
                                    stream,
                                    params,
                                    params_bytes,
                                    occlusion ? &occluded_table_ : &nearest_table_,
                                    width,
                                    1,
                                    1),
                        "Tracer: optixLaunch failed");
  }

  GasDescription::GasDescription(CUdeviceptr vertices,
                                 CUdeviceptr indices,
                                 std::size_t vertex_count,
                                 std::size_t triangle_count)
      : vertex_buffer(vertices), geometry_flags(OPTIX_GEOMETRY_FLAG_NONE) {
    build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    OptixBuildInputTriangleArray& triangles = build_input.triangleArray;
    triangles.vertexBuffers = &vertex_buffer;
    triangles.numVertices = static_cast<unsigned int>(vertex_count);
    triangles.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    triangles.vertexStrideInBytes = 3 * sizeof(float);
    triangles.indexBuffer = indices;
    triangles.numIndexTriplets = static_cast<unsigned int>(triangle_count);
    triangles.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    triangles.indexStrideInBytes = sizeof(std::array<std::uint32_t, 3>);
    triangles.flags = &geometry_flags;
    triangles.numSbtRecords = 1;
    build_options.buildFlags =
        OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    build_options.operation = OPTIX_BUILD_OPERATION_BUILD;
  }

  Status build_compacted_gas(OptixDeviceContext context,
                             cudaStream_t stream,
                             CUdeviceptr vertices,
                             CUdeviceptr indices,
                             std::size_t vertex_count,
                             std::size_t triangle_count,
                             internal::DeviceBuffer& storage,
                             OptixTraversableHandle& handle) {
    const GasDescription description(vertices, indices, vertex_count, triangle_count);
    const OptixBuildInput& build_input = description.build_input;
    const OptixAccelBuildOptions& build_options = description.build_options;
    OptixAccelBufferSizes sizes{};
    Status status =
        optix_status(optixAccelComputeMemoryUsage(context, &build_options, &build_input, 1, &sizes),
                     "Tracer::build: optixAccelComputeMemoryUsage failed");
    if (!is_ok(status)) {
      return status;
    }

    internal::DeviceBuffer scratch;
    internal::DeviceBuffer output;
    internal::DeviceBuffer compacted_size;
    status = scratch.reserve(sizes.tempSizeInBytes);
    if (is_ok(status)) {
      status = output.reserve(sizes.outputSizeInBytes);
    }
    if (is_ok(status)) {
      status = compacted_size.reserve(sizeof(std::uint64_t));
    }
    if (!is_ok(status)) {
      return status;
    }
    OptixAccelEmitDesc emitted{};
    emitted.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emitted.result = device_address(compacted_size.data());
    OptixTraversableHandle built = 0;
    status = optix_status(optixAccelBuild(context,
                                          stream,
                                          &build_options,
                                          &build_input,
                                          1,
                                          device_address(scratch.data()),
                                          sizes.tempSizeInBytes,
                                          device_address(output.data()),
                                          sizes.outputSizeInBytes,
                                          &built,
                                          &emitted,
                                          1),
                          "Tracer::build: optixAccelBuild failed");
    std::uint64_t compacted_bytes = 0;
    if (is_ok(status)) {
      status = cuda_status(cudaMemcpyAsync(&compacted_bytes,
                                           compacted_size.data(),
                                           sizeof(compacted_bytes),
                                           cudaMemcpyDeviceToHost,
                                           stream));
    }
    // Also waits for the uploads, so the scratch buffers may be freed on return.
    const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
    status = is_ok(status) ? synchronized : status;
    if (!is_ok(status)) {
      return status;
    }

    if (compacted_bytes < sizes.outputSizeInBytes) {
      internal::DeviceBuffer compacted;
      status = compacted.reserve(compacted_bytes);
      if (is_ok(status)) {
        status = optix_status(optixAccelCompact(context,
                                                stream,
                                                built,
                                                device_address(compacted.data()),
                                                compacted_bytes,
                                                &built),
                              "Tracer::build: optixAccelCompact failed");
      }
      const Status compact_synchronized = cuda_status(cudaStreamSynchronize(stream));
      status = is_ok(status) ? compact_synchronized : status;
      if (!is_ok(status)) {
        return status;
      }
      output = std::move(compacted);
    }

    storage = std::move(output);
    handle = built;
    return success();
  }

  Status estimate_gas_build_bytes(std::size_t vertex_count,
                                  std::size_t triangle_count,
                                  std::size_t& bytes) {
    bytes = 0;
    if (triangle_count == 0) return success();
    Status status = cuda_status(cudaFree(nullptr));
    if (is_ok(status)) {
      status = initialize_optix();
    }
    OptixDeviceContext context = nullptr;
    if (is_ok(status)) {
      status =
          create_device_context(context,
                                "Tracer::estimate_build_bytes: optixDeviceContextCreate failed");
    }
    OptixAccelBufferSizes sizes{};
    if (is_ok(status)) {
      // Sizing reads only counts and formats; the buffers are never accessed, so
      // aligned placeholder addresses stand in for them.
      constexpr CUdeviceptr kPlaceholderAddress = OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT;
      const GasDescription description(kPlaceholderAddress,
                                       kPlaceholderAddress,
                                       vertex_count,
                                       triangle_count);
      status = optix_status(optixAccelComputeMemoryUsage(context,
                                                         &description.build_options,
                                                         &description.build_input,
                                                         1,
                                                         &sizes),
                            "Tracer::estimate_build_bytes: optixAccelComputeMemoryUsage failed");
    }
    if (context != nullptr) {
      optixDeviceContextDestroy(context);
    }
    if (!is_ok(status)) {
      return status;
    }
    // Peak of build_compacted_gas: scratch, the uncompacted output and the compacted-size
    // word, plus the compacted copy (at most the output size) while both are alive.
    bytes = sizes.tempSizeInBytes + 2 * sizes.outputSizeInBytes + sizeof(std::uint64_t);
    return success();
  }

}  // namespace curf::complex_scene::trace_detail
