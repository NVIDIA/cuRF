// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the GPU terrain tests: the built plug-in loaded into a
// registry, curf.terrain.surface made from YAML normalized against the registered schema,
// prepare with a CUDA memory pool, reserve_samples and sample() with host copies, a census of a
// captured graph, an allocator that counts calls, and per-check output directories. The model
// is only measured here; no expected value comes from it.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <curf/core/allocator.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/plugin.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "check_log.hpp"
#include "layer_files.hpp"
#include "layer_reference.hpp"
#include "scenes.hpp"

namespace terrain_test {

  inline constexpr char kSurfaceModelName[] = "curf.terrain.surface";

  // The contract bits equal the host constants.
  static_assert(curf::kEnvElevation == kBitElevation);
  static_assert(curf::kEnvSlope == kBitSlope);
  static_assert(curf::kEnvWetness == kBitWetness);
  static_assert(curf::kEnvLandCover == kBitLandCover);
  static_assert(curf::kEnvCanopy == kBitCanopy);
  static_assert(curf::kEnvSoilRoughness == kBitSoilRoughness);
  static_assert(curf::kEnvRowDirection == kBitRowDirection);

  // ---- CUDA resources ----

  inline bool cuda_ok(CheckLog& log, const std::string& what, cudaError_t error) {
    if (error == cudaSuccess) {
      return true;
    }
    log.is_true(what, false, cudaGetErrorString(error));
    return false;
  }

  class CudaStream {
   public:
    CudaStream() = default;
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    ~CudaStream() {
      if (stream_ != nullptr) {
        cudaStreamDestroy(stream_);
      }
    }
    bool create(CheckLog& log) {
      return cuda_ok(log,
                     "create stream",
                     cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    cudaStream_t get() const { return stream_; }

   private:
    cudaStream_t stream_ = nullptr;
  };

  template <typename Value>
  class DeviceArray {
   public:
    DeviceArray() = default;
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    ~DeviceArray() {
      if (data_ != nullptr) {
        cudaFree(data_);
      }
    }
    bool allocate(CheckLog& log, std::size_t count) {
      count_ = count;
      return cuda_ok(log,
                     "allocate device memory",
                     cudaMalloc(reinterpret_cast<void**>(&data_),
                                std::max<std::size_t>(count, 1) * sizeof(Value)));
    }
    Value* data() const { return data_; }
    std::size_t count() const { return count_; }

   private:
    Value* data_ = nullptr;
    std::size_t count_ = 0;
  };

  template <typename Value>
  bool upload(CheckLog& log,
              const std::vector<Value>& host,
              DeviceArray<Value>& device,
              cudaStream_t stream) {
    std::vector<Value> padded = host;
    if (padded.empty()) {
      padded.push_back(Value{});
    }
    return device.allocate(log, padded.size()) &&
           cuda_ok(log,
                   "upload",
                   cudaMemcpyAsync(device.data(),
                                   padded.data(),
                                   padded.size() * sizeof(Value),
                                   cudaMemcpyHostToDevice,
                                   stream)) &&
           cuda_ok(log, "synchronize the upload", cudaStreamSynchronize(stream));
  }

  inline bool download(CheckLog& log,
                       const DeviceArray<float>& device,
                       std::size_t count,
                       cudaStream_t stream,
                       std::vector<float>& host) {
    host.assign(count, 0.0F);
    return cuda_ok(log,
                   "download",
                   cudaMemcpyAsync(host.data(),
                                   device.data(),
                                   count * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream)) &&
           cuda_ok(log, "synchronize the download", cudaStreamSynchronize(stream));
  }

  // ---- The plug-in, a registry and created models ----

  class CreatedModel {
   public:
    CreatedModel() = default;
    CreatedModel(const CreatedModel&) = delete;
    CreatedModel& operator=(const CreatedModel&) = delete;
    ~CreatedModel() { reset(); }

    void reset() {
      if (handle.object != nullptr) {
        curf::destroy_model(handle);
      }
      handle = curf::ModelObject{};
      if (document != nullptr) {
        curf::config::destroy_document(document);
        document = nullptr;
      }
    }

    curf::IEnvironmentModel* environment() const {
      return dynamic_cast<curf::IEnvironmentModel*>(handle.object);
    }

    curf::ModelObject handle{};
    curf::config::Document* document = nullptr;
  };

  // Where a configuration stopped: schema normalization (config::parse_yaml) or the factory.
  struct CreateOutcome {
    bool normalized = false;
    curf::Status status{curf::StatusCode::ok, "ok"};
    curf::config::Error error{};

    bool created() const { return normalized && curf::is_ok(status); }
    std::string detail() const {
      return std::string(error.path) + " " + error.message + " " +
             (status.message != nullptr ? status.message : "");
    }
  };

  class TerrainPlugin {
   public:
    TerrainPlugin() : loader_(registry_) {}
    TerrainPlugin(const TerrainPlugin&) = delete;
    TerrainPlugin& operator=(const TerrainPlugin&) = delete;

    bool load(CheckLog& log, const std::string& path) {
      curf::PluginError error{};
      const curf::Status loaded = loader_.load({path.c_str()}, error);
      if (!curf::is_ok(loaded)) {
        log.is_true("load the plug-in " + path, false, error.message);
        return false;
      }
      curf::RegisteredType registered{};
      if (!quiet_status_ok(log,
                           std::string("find ") + kSurfaceModelName,
                           registry_.find(kSurfaceModelName, registered))) {
        return false;
      }
      if (!log.is_true("the registered type is a model",
                       registered.kind == curf::RegisteredKind::model &&
                           registered.model != nullptr && registered.schema != nullptr)) {
        return false;
      }
      registration_ = registered.model;
      schema_ = registered.schema;
      return true;
    }

    const curf::ModelRegistration& registration() const { return *registration_; }

    CreateOutcome create(const std::string& yaml, CreatedModel& model) const {
      model.reset();
      CreateOutcome outcome;
      outcome.status = curf::config::parse_yaml(*schema_,
                                                {yaml.data(), yaml.size()},
                                                model.document,
                                                outcome.error);
      if (!curf::is_ok(outcome.status)) {
        model.document = nullptr;
        return outcome;
      }
      outcome.normalized = true;
      outcome.status = registry_.create_model(kSurfaceModelName,
                                              curf::config::params(*model.document),
                                              model.handle);
      return outcome;
    }

   private:
    curf::Registry registry_;
    curf::PluginLoader loader_;
    const curf::ModelRegistration* registration_ = nullptr;
    const curf::ParamSchema* schema_ = nullptr;
  };

  // ---- Run and call contexts ----

  // The GPU may be shared: the pool budget stays at 4 GiB, far above the largest test scene.
  inline constexpr std::size_t kPoolBudgetBytes = std::size_t{4} << 30;

  class ModelRuntime {
   public:
    bool create(CheckLog& log) {
      curf::PoolOptions options;
      options.device = curf::Device::cuda;
      options.device_id = 0;
      options.budget_bytes = kPoolBudgetBytes;
      return quiet_status_ok(log,
                             "create the memory pool",
                             curf::MemoryPool::create(options, pool_)) &&
             stream_.create(log);
    }

    curf::RunContext run_context() { return {1, 0, &pool_, nullptr, nullptr}; }

    bool lease_workspace(CheckLog& log, const curf::IModel& model) {
      const curf::WorkspaceRequirements requirements = model.workspace_requirements(1);
      if (requirements.minimum_bytes == 0 ||
          (workspace_ != nullptr && requirements.minimum_bytes <= workspace_->count())) {
        return true;
      }
      workspace_view_ = curf::TensorView{};
      workspace_ = std::make_unique<DeviceArray<unsigned char>>();
      if (!workspace_->allocate(log, requirements.minimum_bytes)) {
        return false;
      }
      workspace_view_.data = workspace_->data();
      workspace_view_.dtype = curf::DType::u8;
      workspace_view_.device = curf::Device::cuda;
      workspace_view_.rank = 1;
      workspace_view_.device_id = 0;
      workspace_view_.shape[0] = static_cast<std::int64_t>(requirements.minimum_bytes);
      return true;
    }

    curf::ExecCtx context() {
      return {stream_.get(), 0, &pool_, workspace_view_, curf::RngKey{0, 0}, &limits_};
    }

    cudaStream_t stream() const { return stream_.get(); }

   private:
    curf::MemoryPool pool_;
    CudaStream stream_;
    std::unique_ptr<DeviceArray<unsigned char>> workspace_;
    curf::TensorView workspace_view_{};
    curf::WorkLimits limits_{std::numeric_limits<std::int64_t>::max(),
                             std::numeric_limits<std::int64_t>::max(),
                             std::numeric_limits<std::int64_t>::max()};
  };

  struct ModelSetup {
    ModelRuntime runtime;
    TerrainPlugin plugin;
  };

  inline std::string plugin_path;  // argv[2]

  inline bool start(CheckLog& log, ModelSetup& setup) {
    return setup.runtime.create(log) && setup.plugin.load(log, plugin_path);
  }

  inline bool create_model(CheckLog& log,
                           ModelSetup& setup,
                           const std::string& yaml,
                           CreatedModel& model) {
    const CreateOutcome outcome = setup.plugin.create(yaml, model);
    if (!outcome.created()) {
      log.is_true("create the model", false, outcome.detail() + "\n" + yaml);
      return false;
    }
    return log.is_true("the created model is an IEnvironmentModel", model.environment() != nullptr);
  }

  // create, prepare (generation and any export) and lease the workspace.
  inline bool create_prepared(CheckLog& log,
                              ModelSetup& setup,
                              const TerrainScene& scene,
                              CreatedModel& model) {
    return create_model(log, setup, scene_yaml(scene), model) &&
           quiet_status_ok(log,
                           "prepare (seed " + std::to_string(scene.seed) + ")",
                           model.handle.object->prepare(setup.runtime.run_context())) &&
           cuda_ok(log,
                   "synchronize after prepare",
                   cudaStreamSynchronize(setup.runtime.stream())) &&
           setup.runtime.lease_workspace(log, *model.handle.object);
  }

  inline bool reserve_samples(CheckLog& log,
                              curf::IEnvironmentModel& model,
                              ModelRuntime& runtime,
                              const curf::EnvSampleCapacity& capacity) {
    return quiet_status_ok(log,
                           "reserve_samples(" + std::to_string(capacity.max_points) + " points, " +
                               std::to_string(capacity.max_times) + " times, fields " +
                               std::to_string(capacity.fields) + ")",
                           model.reserve_samples(capacity, runtime.context())) &&
           cuda_ok(log, "synchronize after reserve", cudaStreamSynchronize(runtime.stream()));
  }

  // ---- Output directories (under the test's working directory) ----

  inline std::filesystem::path fresh_directory(const std::string& name) {
    const std::filesystem::path directory =
        std::filesystem::current_path() / "terrain_test_output" / name;
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory.parent_path());
    return directory;
  }

  // Removes a check's outputs once it passed (regenerable; kept on failure for the record).
  inline void remove_if_passed(const CheckLog& log, const std::filesystem::path& directory) {
    if (!log.failed()) {
      std::filesystem::remove_all(directory);
    }
  }

  // Generates a scene, exports it to `directory` and reads it back.
  inline bool generate_layers(CheckLog& log,
                              ModelSetup& setup,
                              TerrainScene scene,
                              const std::filesystem::path& directory,
                              HostLayers& layers) {
    scene.layers_export = directory.string();
    CreatedModel model;
    return create_prepared(log, setup, scene, model) && read_layers(log, directory, layers);
  }

  // ---- Point queries ----

  // Points relative to an anchor (z ignored by the terrain), with a time table and index.
  struct PointQuery {
    std::array<double, 3> anchor{};
    std::vector<std::array<float, 3>> points;
    std::vector<double> times_s{0.0};
    std::vector<std::uint32_t> time_index;  // empty: every point uses entry 0

    Point position(std::size_t point) const {
      return {anchor[0] + static_cast<double>(points[point][0]),
              anchor[1] + static_cast<double>(points[point][1])};
    }
  };

  struct DeviceQuery {
    DeviceArray<float> points;
    DeviceArray<double> anchor;
    DeviceArray<double> times_s;
    DeviceArray<std::uint32_t> time_index;
    std::int64_t point_count = 0;
    std::int64_t time_count = 0;

    bool upload_query(CheckLog& log, const PointQuery& query, cudaStream_t stream) {
      std::vector<float> flat;
      flat.reserve(3 * query.points.size());
      for (const auto& point : query.points) {
        flat.insert(flat.end(), point.begin(), point.end());
      }
      std::vector<std::uint32_t> index = query.time_index;
      if (index.empty()) {
        index.assign(query.points.size(), 0u);
      }
      const std::vector<double> anchor_values(query.anchor.begin(), query.anchor.end());
      point_count = static_cast<std::int64_t>(query.points.size());
      time_count = static_cast<std::int64_t>(query.times_s.size());
      return upload(log, flat, points, stream) && upload(log, anchor_values, anchor, stream) &&
             upload(log, query.times_s, times_s, stream) && upload(log, index, time_index, stream);
    }

    static curf::TensorView view(void* data,
                                 curf::DType dtype,
                                 std::int64_t d0,
                                 std::int64_t d1,
                                 int rank) {
      curf::TensorView out{};
      out.data = data;
      out.dtype = dtype;
      out.device = curf::Device::cuda;
      out.rank = static_cast<std::uint8_t>(rank);
      out.device_id = 0;
      out.shape[0] = d0;
      out.shape[1] = d1;
      return out;
    }
    curf::TensorView points_view() const {
      return view(points.data(), curf::DType::f32, point_count, 3, 2);
    }
    curf::TensorView anchor_view() const { return view(anchor.data(), curf::DType::f64, 3, 0, 1); }
    curf::TensorView times_view() const {
      return view(times_s.data(), curf::DType::f64, time_count, 0, 1);
    }
    curf::TensorView index_view() const {
      return view(time_index.data(), curf::DType::u32, point_count, 0, 1);
    }
  };

  inline curf::TensorView output_view(const DeviceArray<float>& output,
                                      std::int64_t rows,
                                      int columns) {
    return DeviceQuery::view(output.data(), curf::DType::f32, rows, columns, 2);
  }

  inline constexpr std::int64_t kModelEpoch_ns = 1400000000000000000;

  // sample() of `mask` for an uploaded query into host [N, K].
  inline bool sample_device(CheckLog& log,
                            const curf::IEnvironmentModel& model,
                            ModelRuntime& runtime,
                            const DeviceQuery& device,
                            std::uint32_t mask,
                            const std::string& what,
                            std::vector<float>& host,
                            curf::Epoch epoch = {kModelEpoch_ns}) {
    const int columns = terrain_columns(mask);
    DeviceArray<float> output;
    const std::size_t values = static_cast<std::size_t>(device.point_count) * columns;
    return output.allocate(log, values) &&
           quiet_status_ok(log,
                           what,
                           model.sample(mask,
                                        epoch,
                                        device.points_view(),
                                        device.anchor_view(),
                                        device.times_view(),
                                        device.index_view(),
                                        curf::EnvSampleOptions{},
                                        output_view(output, device.point_count, columns),
                                        runtime.context())) &&
           download(log, output, values, runtime.stream(), host);
  }

  inline bool sample_query(CheckLog& log,
                           const curf::IEnvironmentModel& model,
                           ModelRuntime& runtime,
                           const PointQuery& query,
                           std::uint32_t mask,
                           const std::string& what,
                           std::vector<float>& host) {
    DeviceQuery device;
    return device.upload_query(log, query, runtime.stream()) &&
           sample_device(log, model, runtime, device, mask, what, host);
  }

  // grid() of one field into host [ny, nx, k].
  inline bool grid_field(CheckLog& log,
                         const curf::IEnvironmentModel& model,
                         ModelRuntime& runtime,
                         std::uint32_t bit,
                         const curf::GridSpec& spec,
                         std::vector<float>& host) {
    const int components = terrain_components(bit);
    const std::size_t values = static_cast<std::size_t>(spec.nx) * spec.ny * components;
    DeviceArray<float> output;
    curf::TensorView view{};
    view.data = nullptr;
    if (!output.allocate(log, values)) {
      return false;
    }
    view.data = output.data();
    view.dtype = curf::DType::f32;
    view.device = curf::Device::cuda;
    view.rank = 3;
    view.device_id = 0;
    view.shape[0] = spec.ny;
    view.shape[1] = spec.nx;
    view.shape[2] = components;
    return quiet_status_ok(log,
                           "grid(field " + std::to_string(bit) + ")",
                           model.grid(static_cast<curf::EnvField>(bit),
                                      spec,
                                      curf::Epoch{kModelEpoch_ns},
                                      0.0,
                                      view,
                                      runtime.context())) &&
           download(log, output, values, runtime.stream(), host);
  }

  // ---- An allocator that counts the calls it forwards ----

  class CountingAllocator final : public curf::IAllocator {
   public:
    explicit CountingAllocator(curf::IAllocator* inner) : inner_(inner) {}
    void* allocate(std::size_t bytes, cudaStream_t stream) noexcept override {
      allocations_.fetch_add(1);
      return inner_->allocate(bytes, stream);
    }
    void deallocate(void* pointer, std::size_t bytes, cudaStream_t stream) noexcept override {
      deallocations_.fetch_add(1);
      inner_->deallocate(pointer, bytes, stream);
    }
    std::int64_t allocations() const { return allocations_.load(); }
    std::int64_t deallocations() const { return deallocations_.load(); }

   private:
    curf::IAllocator* inner_;
    std::atomic<std::int64_t> allocations_{0};
    std::atomic<std::int64_t> deallocations_{0};
  };

  // ---- Host work in a captured graph ----

  struct GraphCensus {
    std::int64_t nodes = 0;
    std::int64_t kernels = 0;
    std::int64_t host_nodes = 0;
    std::int64_t allocation_nodes = 0;
    std::int64_t host_copies = 0;
    std::int64_t unknown_copies = 0;
    bool inspected = true;
  };

  inline bool device_pointer(const void* pointer) {
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, pointer) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return attributes.type == cudaMemoryTypeDevice;
  }

  inline void take_census(cudaGraph_t graph, GraphCensus& census) {
    std::size_t count = 0;
    if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess) {
      census.inspected = false;
      return;
    }
    std::vector<cudaGraphNode_t> nodes(count);
    if (count > 0 && cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess) {
      census.inspected = false;
      return;
    }
    for (const cudaGraphNode_t node : nodes) {
      cudaGraphNodeType type{};
      if (cudaGraphNodeGetType(node, &type) != cudaSuccess) {
        census.inspected = false;
        continue;
      }
      ++census.nodes;
      switch (type) {
        case cudaGraphNodeTypeKernel:
          ++census.kernels;
          break;
        case cudaGraphNodeTypeHost:
          ++census.host_nodes;
          break;
        case cudaGraphNodeTypeMemAlloc:
        case cudaGraphNodeTypeMemFree:
          ++census.allocation_nodes;
          break;
        case cudaGraphNodeTypeMemcpy: {
          cudaMemcpy3DParms parameters{};
          if (cudaGraphMemcpyNodeGetParams(node, &parameters) != cudaSuccess) {
            ++census.unknown_copies;
            break;
          }
          const bool device_ends =
              parameters.srcArray == nullptr && parameters.dstArray == nullptr &&
              device_pointer(parameters.srcPtr.ptr) && device_pointer(parameters.dstPtr.ptr);
          if (parameters.kind == cudaMemcpyHostToDevice ||
              parameters.kind == cudaMemcpyDeviceToHost ||
              parameters.kind == cudaMemcpyHostToHost) {
            ++census.host_copies;
          } else if (parameters.kind != cudaMemcpyDeviceToDevice && !device_ends) {
            ++census.host_copies;
          }
          break;
        }
        case cudaGraphNodeTypeGraph: {
          cudaGraph_t child = nullptr;
          if (cudaGraphChildGraphNodeGetGraph(node, &child) == cudaSuccess) {
            take_census(child, census);
          } else {
            census.inspected = false;
          }
          break;
        }
        default:
          break;  // memset, empty, event record and wait: device-side
      }
    }
  }

  // ---- Check dispatch ----

  struct NamedCheck {
    const char* name;
    int (*run)();
  };

  template <std::size_t N>
  int dispatch(int argc, char** argv, const std::array<NamedCheck, N>& checks, bool needs_plugin) {
    if (argc < 2 || (needs_plugin && argc < 3)) {
      std::cerr << "usage: " << argv[0] << " <check>" << (needs_plugin ? " <plugin path>" : "")
                << '\n';
      return 2;
    }
    if (needs_plugin) {
      plugin_path = argv[2];
    }
    for (const NamedCheck& check : checks) {
      if (std::string(argv[1]) == check.name) {
        return check.run();
      }
    }
    std::cerr << "unknown check " << argv[1] << '\n';
    return 2;
  }

}  // namespace terrain_test
