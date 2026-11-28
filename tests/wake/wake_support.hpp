// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers for the wake model checks: plug-ins
// loaded into one registry, models created through their registered schema and factory, a
// wake model bound to test models through its slots (found by name), the run context the
// simulation models expect, the columns of a field mask including the wake bits, sample() with
// an explicit time table, a counting allocator, the census of a captured CUDA graph, and the
// diagnostics records of curf.wake.vessels read from stderr. It reuses the ocean-surface
// test helpers (CheckLog, ModelRuntime, DeviceQuery, StderrCapture). Expected values never come
// from the plug-ins.

#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/core/allocator.hpp>
#include <curf/simulation/conventions.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/plugin.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf/simulator/stage.hpp>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "fakes.hpp"
#include "model_support.hpp"
#include "test_support.hpp"

namespace wake_test {

  namespace support = ocean_surface_test;
  using support::CheckLog;
  using support::DeviceArray;

  inline constexpr char kWakeModel[] = "curf.wake.vessels";
  inline constexpr char kOceanSea[] = "curf.ocean_surface.sea";
  inline constexpr char kComponentsSea[] = "curf.ocean_surface.components";
  inline constexpr char kSeakeepingModel[] = "curf.simulation.platform.seakeeping";
  inline constexpr char kDiagnosticsLine[] = "curf.wake.vessels diagnostics ";

  // ---- Plug-ins and created models ----

  class Plugins {
   public:
    Plugins() : loader_(registry_) {}
    Plugins(const Plugins&) = delete;
    Plugins& operator=(const Plugins&) = delete;

    bool load(CheckLog& log, const std::string& path) {
      curf::PluginError error{};
      const curf::Status loaded = loader_.load({path.c_str()}, error);
      return log.is_true("load the plug-in " + path, curf::is_ok(loaded), error.message);
    }

    // The registration of a model type, or null.
    const curf::ModelRegistration* registration(const char* name) const {
      curf::RegisteredType registered{};
      if (!curf::is_ok(registry_.find(name, registered)) ||
          registered.kind != curf::RegisteredKind::model)
        return nullptr;
      return registered.model;
    }

    // parse_yaml against the registered schema (the composer's normalization), then the
    // factory. outcome.normalized tells which step stopped.
    support::CreateOutcome create(const char* name,
                                  const std::string& yaml,
                                  support::CreatedModel& model) const {
      model.reset();
      support::CreateOutcome outcome;
      curf::RegisteredType registered{};
      outcome.status = registry_.find(name, registered);
      if (!curf::is_ok(outcome.status)) return outcome;
      outcome.status = curf::config::parse_yaml(*registered.schema,
                                                {yaml.data(), yaml.size()},
                                                model.document,
                                                outcome.error);
      if (!curf::is_ok(outcome.status)) {
        model.document = nullptr;
        return outcome;
      }
      outcome.normalized = true;
      outcome.status =
          registry_.create_model(name, curf::config::params(*model.document), model.handle);
      return outcome;
    }

   private:
    curf::Registry registry_;
    curf::PluginLoader loader_;
  };

  inline bool create(CheckLog& log,
                     const Plugins& plugins,
                     const char* name,
                     const std::string& yaml,
                     support::CreatedModel& model) {
    const support::CreateOutcome outcome = plugins.create(name, yaml, model);
    if (!curf::is_ok(outcome.status)) log.note(std::string(name) + ": " + outcome.detail());
    return log.status_ok(std::string("create ") + name, outcome.status);
  }

  // The index of a named slot in a registration, or -1.
  inline std::int64_t slot_index(const curf::ModelRegistration& registration, const char* name) {
    for (std::int32_t slot = 0; slot < registration.model_count; ++slot)
      if (std::strcmp(registration.models[slot].name, name) == 0) return slot;
    return -1;
  }

  // ---- Run context (as the pipeline gives every model; the simulation models check both) ----

  struct CompleteContext {
    curf::SceneSnapshot scene{};
    curf::ClockReference clock{1, 0, curf::Epoch{kCollectionEpochNs}};
    curf::PhaseReference phase{1, 1, curf::Epoch{kCollectionEpochNs}, 0.0};
    curf::PhaseReferenceStore phases{&clock, 1, &phase, 1};

    CompleteContext() {
      using curf::Device;
      using curf::DType;
      scene.contract = curf::kSceneSnapshotId;
      scene.scenario_id = 991;
      scene.version = 17;
      scene.instances.instance_id = {nullptr, DType::i64, Device::host, 1, 0, -1, {0}};
      scene.instances.class_id = {nullptr, DType::u16, Device::host, 1, 0, -1, {0}};
      scene.instances.kinematics_entity = {nullptr, DType::u64, Device::host, 1, 0, -1, {0}};
      scene.instances.pose = {nullptr, DType::f64, Device::host, 3, 0, -1, {0, 4, 4}};
      scene.clouds = {nullptr,
                      DType::u8,
                      Device::host,
                      2,
                      0,
                      -1,
                      {0, static_cast<std::int64_t>(sizeof(curf::ScattererCloud))}};
    }
    CompleteContext(const CompleteContext&) = delete;
    CompleteContext& operator=(const CompleteContext&) = delete;

    curf::RunContext run(support::ModelRuntime& runtime) const {
      curf::RunContext context = runtime.run_context();
      context.scene = &scene;
      context.phases = &phases;
      return context;
    }
  };

  // ---- The wake model's parameters ----

  // The model's parameters. Components default off here: every wake.model check runs with all of
  // them off.
  struct WakeParams {
    bool kelvin = false, film = false, bubbles = false, foam = false;
    std::optional<double> max_age_s = 30.0;
    bool diagnostics = false;
    std::string extra;  // more YAML lines, appended verbatim
  };

  inline std::string flag(bool value) { return value ? "true" : "false"; }

  inline std::string wake_yaml(const WakeParams& params) {
    std::string yaml = "components: {kelvin: " + flag(params.kelvin) +
                       ", film: " + flag(params.film) + ", bubbles: " + flag(params.bubbles) +
                       ", foam: " + flag(params.foam) + "}\n";
    if (params.max_age_s) yaml += "max_age_s: " + support::yaml_real(*params.max_age_s) + "\n";
    yaml += "diagnostics: " + flag(params.diagnostics) + "\n";
    return yaml + params.extra;
  }

  // A created curf.wake.vessels and its interfaces.
  struct Wake {
    support::CreatedModel model;
    curf::IEnvironmentModel* environment = nullptr;
    curf::IModelBinder* binder = nullptr;
    const curf::IEnvironmentLayer* layer = nullptr;
    Bindings bindings;

    bool create(CheckLog& log, const Plugins& plugins, const WakeParams& params) {
      return create_yaml(log, plugins, wake_yaml(params));
    }

    bool create_yaml(CheckLog& log, const Plugins& plugins, const std::string& yaml) {
      if (!wake_test::create(log, plugins, kWakeModel, yaml, model)) return false;
      environment = dynamic_cast<curf::IEnvironmentModel*>(model.handle.object);
      binder = dynamic_cast<curf::IModelBinder*>(model.handle.object);
      layer = dynamic_cast<const curf::IEnvironmentLayer*>(model.handle.object);
      return log.is_true(
          "the wake model is an IEnvironmentModel, IModelBinder and "
          "IEnvironmentLayer",
          environment != nullptr && binder != nullptr && layer != nullptr);
    }

    // bind() with the slots found by name; null models and empty vessel lists are left out.
    curf::Status bind(const Plugins& plugins,
                      curf::IModel* sea,
                      const std::vector<curf::IModel*>& vessels,
                      curf::IModel* timeline) {
      const curf::ModelRegistration* registration = plugins.registration(kWakeModel);
      if (registration == nullptr)
        return curf::failure(curf::StatusCode::internal, "no wake registration");
      const std::int64_t sea_slot = slot_index(*registration, "sea");
      const std::int64_t vessels_slot = slot_index(*registration, "vessels");
      const std::int64_t timeline_slot = slot_index(*registration, "timeline");
      if (sea_slot < 0 || vessels_slot < 0 || timeline_slot < 0)
        return curf::failure(curf::StatusCode::internal, "wake slots not found");
      bindings = Bindings{};
      bindings.add(static_cast<std::uint32_t>(sea_slot), sea);
      for (curf::IModel* vessel : vessels)
        bindings.add(static_cast<std::uint32_t>(vessels_slot), vessel);
      bindings.add(static_cast<std::uint32_t>(timeline_slot), timeline);
      return binder->bind(bindings.view());
    }
  };

  // ---- Columns of a field mask (interfaces.hpp, with the wake bits) ----

  inline int field_components(std::uint32_t bit) {
    switch (bit) {
      case curf::kEnvSlope:
      case curf::kEnvWindVelocity:
      case curf::kEnvDisplacement:
        return 2;
      case curf::kEnvSoilRoughness:
      case curf::kEnvAmbientSlope:
        return 2;
      case curf::kEnvOrbitalVelocity:
        return 3;
      case curf::kEnvCanopy:
        return 4;
      default:
        return 1;  // elevation, wetness, rain rate, Jacobian, divergence, land cover, row
                   // direction and the wake bits
    }
  }

  inline int mask_columns(std::uint32_t mask) {
    int columns = 0;
    for (int bit = 0; bit < 32; ++bit)
      if (((mask >> bit) & 1u) != 0) columns += field_components(1u << bit);
    return columns;
  }

  inline std::vector<std::uint32_t> mask_bits(std::uint32_t mask) {
    std::vector<std::uint32_t> bits;
    for (int bit = 0; bit < 32; ++bit)
      if (((mask >> bit) & 1u) != 0) bits.push_back(1u << bit);
    return bits;
  }

  // ---- sample() with an explicit time table ----

  // Points, a time table, each point's index into it (an index >= M is allowed: the contract's
  // NaN row), and which rows the contract makes NaN (a NaN table time, an index >= M, or a
  // nonfinite anchor).
  struct Query {
    support::PointQuery points;  // only anchor and points are used
    support::TimeTable table;
    std::vector<bool> invalid;  // per point
  };

  // f32 [N, mask_columns(mask)] from sample(), copied to host; returns the call's status.
  inline curf::Status sample_into(CheckLog& log,
                                  const curf::IEnvironmentModel& model,
                                  support::ModelRuntime& runtime,
                                  std::uint32_t mask,
                                  const Query& query,
                                  curf::Epoch epoch,
                                  const curf::EnvSampleOptions& options,
                                  std::vector<float>& host) {
    support::DeviceQuery device;
    if (!device.upload_table(log, query.points, query.table, runtime.stream()))
      return curf::failure(curf::StatusCode::internal, "upload");
    const int columns = mask_columns(mask);
    const std::size_t count = query.points.points.size() * static_cast<std::size_t>(columns);
    DeviceArray<float> output;
    if (!output.allocate(log, std::max<std::size_t>(1, count)) ||
        !support::cuda_ok(log,
                          "poison the output",
                          cudaMemsetAsync(output.data(),
                                          0xA5,
                                          std::max<std::size_t>(1, count) * 4,
                                          runtime.stream())))
      return curf::failure(curf::StatusCode::internal, "allocate");
    const curf::Status status = model.sample(
        mask,
        epoch,
        device.points_view(),
        device.anchor_view(),
        device.times_view(),
        device.index_view(),
        options,
        support::device_view(output.data(), curf::DType::f32, {device.point_count, columns}),
        runtime.context());
    if (!curf::is_ok(status)) return status;
    if (!support::download(log, output, count, runtime.stream(), host))
      return curf::failure(curf::StatusCode::internal, "download");
    return status;
  }

  inline bool positive_zero(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    return bits == 0u;
  }

  // ---- A counting allocator and the census of a captured graph ----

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

  struct GraphCensus {
    std::int64_t nodes = 0;
    std::int64_t kernels = 0;
    std::int64_t host_nodes = 0;        // cudaGraphNodeTypeHost
    std::int64_t allocation_nodes = 0;  // cudaGraphNodeTypeMemAlloc or MemFree
    std::int64_t host_copies = 0;       // memcpy nodes that touch host memory
    std::int64_t unknown_copies = 0;    // memcpy nodes whose endpoints could not be resolved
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
          const bool device_kind = parameters.kind == cudaMemcpyDeviceToDevice;
          const bool device_ends =
              parameters.srcArray == nullptr && parameters.dstArray == nullptr &&
              device_pointer(parameters.srcPtr.ptr) && device_pointer(parameters.dstPtr.ptr);
          if (parameters.kind == cudaMemcpyHostToDevice ||
              parameters.kind == cudaMemcpyDeviceToHost ||
              parameters.kind == cudaMemcpyHostToHost || (!device_kind && !device_ends))
            ++census.host_copies;
          break;
        }
        case cudaGraphNodeTypeGraph: {
          cudaGraph_t child = nullptr;
          if (cudaGraphChildGraphNodeGetGraph(node, &child) == cudaSuccess)
            take_census(child, census);
          else
            census.inspected = false;
          break;
        }
        default:
          break;  // memset, empty, event record and wait: device-side
      }
    }
  }

  // ---- Diagnostics records ----

  // One reserve_samples record: the union of the queried regions (absent when unbounded:
  // JSON null) and the history length in use.
  struct ReserveRecord {
    bool found = false;
    bool bounded = false;
    double region_min_m[2]{};
    double region_max_m[2]{};
    double max_age_s = std::numeric_limits<double>::quiet_NaN();
  };

  // The text after `"key":` (spaces allowed), or npos.
  inline std::size_t json_value(const std::string& record, const std::string& key) {
    const std::size_t at = record.find("\"" + key + "\"");
    if (at == std::string::npos) return at;
    std::size_t value = record.find(':', at + key.size() + 2);
    if (value == std::string::npos) return value;
    ++value;
    while (value < record.size() && record[value] == ' ') ++value;
    return value;
  }

  // Parses "[x, y]" at `at` into out; false for null or a malformed pair.
  inline bool json_pair(const std::string& record, std::size_t at, double (&out)[2]) {
    if (at == std::string::npos || at >= record.size() || record[at] != '[') return false;
    const char* begin = record.c_str() + at + 1;
    char* end = nullptr;
    out[0] = std::strtod(begin, &end);
    if (end == begin) return false;
    while (*end == ' ' || *end == ',') ++end;
    const char* second = end;
    out[1] = std::strtod(second, &end);
    return end != second;
  }

  // The last reserve_samples record in captured stderr text.
  inline ReserveRecord last_reserve_record(const std::string& text) {
    ReserveRecord result;
    std::size_t start = 0;
    while (start < text.size()) {
      std::size_t stop = text.find('\n', start);
      if (stop == std::string::npos) stop = text.size();
      const std::string line = text.substr(start, stop - start);
      start = stop + 1;
      const std::size_t prefix = line.find(kDiagnosticsLine);
      if (prefix == std::string::npos) continue;
      const std::string record = line.substr(prefix + std::strlen(kDiagnosticsLine));
      const std::size_t event = json_value(record, "event");
      if (event == std::string::npos || record.compare(event, 17, "\"reserve_samples\"") != 0)
        continue;
      ReserveRecord parsed;
      parsed.found = true;
      const std::size_t low = json_value(record, "region_min_m");
      const std::size_t high = json_value(record, "region_max_m");
      parsed.bounded = json_pair(record, low, parsed.region_min_m) &&
                       json_pair(record, high, parsed.region_max_m);
      const std::size_t age = json_value(record, "max_age_s");
      if (age != std::string::npos) parsed.max_age_s = std::strtod(record.c_str() + age, nullptr);
      result = parsed;
    }
    return result;
  }

  // An EnvSampleCapacity with a region box (scene frame, m).
  inline curf::EnvSampleCapacity capacity_box(std::int64_t points,
                                              std::int32_t times,
                                              std::uint32_t fields,
                                              double min_x,
                                              double min_y,
                                              double max_x,
                                              double max_y) {
    curf::EnvSampleCapacity capacity{points, times, fields};
    capacity.region_min_m[0] = min_x;
    capacity.region_min_m[1] = min_y;
    capacity.region_max_m[0] = max_x;
    capacity.region_max_m[1] = max_y;
    return capacity;
  }

  inline bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
  }

  inline std::string message_of(const curf::Status& status) {
    return status.message != nullptr ? status.message : "";
  }

}  // namespace wake_test
