// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Harness of the terrain clutter mechanism checks:
//   - PluginModels: the built plug-in loaded into a registry; curf.terrain.surface and
//     curf.terrain.clutter made from YAML normalized against their registered schemas, as
//     the pipeline makes them (the clutter's dynamic_cast to the surface's TerrainLayers then
//     happens inside the plug-in);
//   - CraftedScene: analytic layers and an instance table written in the layer format and
//     imported by the surface (layers_import), so every expected value has a closed form;
//   - test timeline, waveform and platform models and a non-terrain environment (error paths);
//   - TestSink: an ICarrierSink with storage for every sub-batch, sized once (capture-safe);
//   - Block: a PulseBlock of monostatic rows (host slice in pinned memory, device caches,
//     optional SAR scene reference points);
//   - Series: the carriers of a run keyed by their labels, per row;
//   - an allocator that counts calls and bytes, and the graph census of device_support.hpp.
// One GPU, through the caller's CUDA_VISIBLE_DEVICES; the device is logical 0. Expected
// values never come from the plug-in.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <curf/contracts/data.hpp>
#include <curf/contracts/validation.hpp>
#include <curf/core/allocator.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/plugin.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf/simulator/stage.hpp>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check_log.hpp"
#include "device_support.hpp"
#include "layer_files.hpp"
#include "mechanism_reference.hpp"
#include "scenes.hpp"

namespace terrain_test::mechanism {

  namespace mref = terrain_test::mechanism_reference;
  using mref::Vec3;

  inline constexpr char kClutterModelName[] = "curf.terrain.clutter";
  inline constexpr char kSurfaceName[] = "curf.terrain.surface";

  // Slot indices of curf.terrain.clutter, in registration order.
  inline constexpr std::uint32_t kTerrainSlot = 0;
  inline constexpr std::uint32_t kTimelineSlot = 1;
  inline constexpr std::uint32_t kWaveformSlot = 2;
  inline constexpr std::uint32_t kPlatformSlot = 3;
  inline constexpr std::uint32_t kObjectsSlot = 4;

  // Blocks start 1000 s after the model epoch, on a whole GPS second (a knot of every tau).
  inline constexpr std::int64_t kBlockEpochNs = kModelEpoch_ns + 1000000000000LL;
  inline constexpr std::uint64_t kScenario = 303;
  inline constexpr std::uint64_t kSceneVersion = 3;
  inline constexpr std::uint64_t kCollectionId = 77;

  // Frozen tolerance terms.
  inline const double kTableRel = std::pow(10.0, 0.025 / 10.0) - 1.0;  // table bound <= 0.025 dB
  inline constexpr double kReflectivityRel = 0.01;                     // table reflectivity bound
  inline constexpr double kPowerFp32Rel = 2e-5;                        // FP32 sqrt and products
  inline constexpr double kEpsilonMax_m = 0.01;                        // self-shadow guard bound
  inline constexpr double kTrSwitch = 1.0 - 1e-6;  // "shadowed" state of a carrier

  // ---- Labels ----

  enum Component : int { kGround = 0, kCanopy = 1, kTrunk = 2 };

  struct Label {
    std::uint16_t class_id = 0;
    std::int64_t instance_id = 0;
    std::uint8_t bounce = 0;

    int component() const { return class_id >> 8; }
    int land_class() const { return class_id & 0xFF; }   // ground
    int layer() const { return (class_id >> 4) & 0xF; }  // canopy
    int template_id() const { return class_id & 0xF; }   // canopy and trunk
  };

  inline std::uint16_t ground_class_id(int land_class) {
    return static_cast<std::uint16_t>(land_class);
  }
  inline std::uint16_t canopy_class_id(int layer, int template_id) {
    return static_cast<std::uint16_t>((kCanopy << 8) | (layer << 4) | template_id);
  }
  inline std::uint16_t trunk_class_id(int template_id) {
    return static_cast<std::uint16_t>((kTrunk << 8) | template_id);
  }

  using Key = std::pair<std::uint16_t, std::int64_t>;

  // ---- Memory ----

  template <typename T>
  class DeviceBuffer {
   public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { reset(); }
    bool allocate(CheckLog& log, std::size_t count) {
      reset();
      count_ = count;
      return count == 0 || cuda_ok(log,
                                   "cudaMalloc",
                                   cudaMalloc(reinterpret_cast<void**>(&data_), sizeof(T) * count));
    }
    bool upload(CheckLog& log, const std::vector<T>& host, cudaStream_t stream) {
      return (count_ >= host.size() || allocate(log, host.size())) &&
             (host.empty() || cuda_ok(log,
                                      "upload",
                                      cudaMemcpyAsync(data_,
                                                      host.data(),
                                                      sizeof(T) * host.size(),
                                                      cudaMemcpyHostToDevice,
                                                      stream)));
    }
    void reset() {
      if (data_ != nullptr) cudaFree(data_);
      data_ = nullptr;
      count_ = 0;
    }
    T* data() const { return data_; }
    std::size_t count() const { return count_; }

   private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
  };

  template <typename T>
  class PinnedBuffer {
   public:
    PinnedBuffer() = default;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    ~PinnedBuffer() {
      if (data_ != nullptr) cudaFreeHost(data_);
    }
    bool allocate(CheckLog& log, std::size_t count) {
      if (data_ != nullptr) cudaFreeHost(data_);
      data_ = nullptr;
      if (count == 0) return true;
      if (!cuda_ok(log,
                   "cudaMallocHost",
                   cudaMallocHost(reinterpret_cast<void**>(&data_), sizeof(T) * count)))
        return false;
      std::memset(static_cast<void*>(data_), 0, sizeof(T) * count);
      return true;
    }
    T* data() const { return data_; }

   private:
    T* data_ = nullptr;
  };

  inline curf::TensorView view(void* data,
                               curf::DType dtype,
                               curf::Device device,
                               std::initializer_list<std::int64_t> shape) {
    curf::TensorView v{};
    v.data = data;
    v.dtype = dtype;
    v.device = device;
    v.rank = static_cast<std::uint8_t>(shape.size());
    v.device_id = device == curf::Device::cuda ? 0 : -1;
    int axis = 0;
    for (const std::int64_t extent : shape) v.shape[axis++] = extent;
    return v;
  }

  // Counts the calls and bytes it forwards (prepare-time memory, evaluate allocations).
  class ByteCountingAllocator final : public curf::IAllocator {
   public:
    explicit ByteCountingAllocator(curf::IAllocator* inner) : inner_(inner) {}
    void* allocate(std::size_t bytes, cudaStream_t stream) noexcept override {
      calls_.fetch_add(1);
      bytes_.fetch_add(static_cast<std::int64_t>(bytes));
      return inner_->allocate(bytes, stream);
    }
    void deallocate(void* pointer, std::size_t bytes, cudaStream_t stream) noexcept override {
      calls_.fetch_add(1);
      inner_->deallocate(pointer, bytes, stream);
    }
    std::int64_t calls() const { return calls_.load(); }
    std::int64_t bytes() const { return bytes_.load(); }

   private:
    curf::IAllocator* inner_;
    std::atomic<std::int64_t> calls_{0};
    std::atomic<std::int64_t> bytes_{0};
  };

  class Runtime {
   public:
    bool create(CheckLog& log) {
      curf::PoolOptions options;
      options.device = curf::Device::cuda;
      options.device_id = 0;
      options.budget_bytes = kPoolBudgetBytes;
      if (!quiet_status_ok(log, "create the memory pool", curf::MemoryPool::create(options, pool_)))
        return false;
      counter_ = std::make_unique<ByteCountingAllocator>(&pool_);
      return stream_.create(log);
    }
    curf::RunContext run_context(const curf::SceneSnapshot* scene) {
      return {1, 0, counter_.get(), scene, nullptr};
    }
    // No workspace: the mechanism declares none and owns its scratch.
    curf::ExecCtx context() {
      return {stream_.get(), 0, counter_.get(), curf::TensorView{}, curf::RngKey{0, 0}, &limits_};
    }
    cudaStream_t stream() const { return stream_.get(); }
    const ByteCountingAllocator& counter() const { return *counter_; }

   private:
    curf::MemoryPool pool_;
    std::unique_ptr<ByteCountingAllocator> counter_;
    CudaStream stream_;
    curf::WorkLimits limits_{std::numeric_limits<std::int64_t>::max(),
                             std::numeric_limits<std::int64_t>::max(),
                             std::numeric_limits<std::int64_t>::max()};
  };

  // An empty scene snapshot (the terrain mechanism reads no scene instances).
  struct Scene {
    curf::SceneSnapshot snapshot{};
    Scene() {
      using curf::Device;
      using curf::DType;
      snapshot.contract = curf::kSceneSnapshotId;
      snapshot.scenario_id = kScenario;
      snapshot.version = kSceneVersion;
      snapshot.instances.instance_id = {nullptr, DType::i64, Device::host, 1, 0, -1, {0}};
      snapshot.instances.class_id = {nullptr, DType::u16, Device::host, 1, 0, -1, {0}};
      snapshot.instances.kinematics_entity = {nullptr, DType::u64, Device::host, 1, 0, -1, {0}};
      snapshot.instances.pose = {nullptr, DType::f64, Device::host, 3, 0, -1, {0, 4, 4}};
      snapshot
          .clouds = {nullptr, DType::u8, Device::host, 2, 0, -1, {0, sizeof(curf::ScattererCloud)}};
    }
  };

  // ---- The plug-in: both terrain models from one registry ----

  class PluginModels {
   public:
    PluginModels() : loader_(registry_) {}
    PluginModels(const PluginModels&) = delete;
    PluginModels& operator=(const PluginModels&) = delete;

    bool load(CheckLog& log) {
      curf::PluginError error{};
      const curf::Status loaded = loader_.load({plugin_path.c_str()}, error);
      if (!curf::is_ok(loaded))
        return log.is_true("load the plug-in " + plugin_path, false, error.message);
      curf::RegisteredType registered{};
      return quiet_status_ok(log,
                             std::string("find ") + kSurfaceName,
                             registry_.find(kSurfaceName, registered)) &&
             quiet_status_ok(log,
                             std::string("find ") + kClutterModelName,
                             registry_.find(kClutterModelName, registered));
    }

    const curf::ModelRegistration* registration(const char* name) const {
      curf::RegisteredType registered{};
      if (!curf::is_ok(registry_.find(name, registered)) ||
          registered.kind != curf::RegisteredKind::model) {
        return nullptr;
      }
      return registered.model;
    }

    // Normalize against the registered schema, then create; the outcome names the failing step.
    CreateOutcome create(const char* name, const std::string& yaml, CreatedModel& model) const {
      model.reset();
      CreateOutcome outcome;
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

  // ---- Test models for the timeline, waveform and platform slots ----

  template <typename T>
  T* host_rows(const curf::TensorView& v) {
    return static_cast<T*>(v.data);
  }

  // Monostatic windows n = 0 .. planned - 1 at t_n = first_time_s + n pri_s after the block
  // epoch; window and transmission IDs are first_window + n and kTransmissionBase + n.
  inline constexpr std::int64_t kTransmissionBase = 5000000;

  struct TimelineConfig {
    curf::Domain domain = curf::Domain::fast_time;
    std::int32_t sample_count = 1000000;  // with axis_step 1e-6: a 1 s receive span, nothing culled
    double axis0 = 0.0;
    double axis_step = 1e-6;
    double carrier_hz = 9.65e9;
    std::int64_t first_window = 0;
    std::int64_t planned_windows = -1;  // unbounded unless a check needs the collection
    double pri_s = 1e-3;
    double first_time_s = 0.0;
  };

  class TestTimeline final : public curf::ITimeline {
   public:
    explicit TestTimeline(const TimelineConfig& config = {}) : config_(config) {}
    curf::ModelInfo info() const noexcept override {
      return {"test.timeline", "ITimeline", 1, 0, 0};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    curf::Status describe(curf::TimelineDescription& out) const noexcept override {
      out = {};
      out.domain = config_.domain;
      out.sample_count = config_.sample_count;
      out.axis0 = config_.axis0;
      out.axis_step = config_.axis_step;
      out.collection_id = kCollectionId;
      out.collection_epoch = {kBlockEpochNs};
      out.first_window = config_.first_window;
      out.planned_windows = config_.planned_windows;
      out.carrier_hz = config_.carrier_hz;
      out.pri_s = config_.pri_s;
      out.lookback_s = 0.0;
      out.tx_loss = 1.0;
      out.nominal_rx_jones = {curf::c64(1.0F, 0.0F), curf::c64(0.0F, 0.0F)};
      out.bounded = config_.planned_windows >= 0;
      out.uniform_pri = true;
      out.constant_carrier = true;
      return curf::success();
    }
    std::int64_t total_windows() const noexcept override { return config_.planned_windows; }
    double time_of(std::int64_t window, curf::Epoch epoch) const {
      return config_.first_time_s +
             static_cast<double>(window - config_.first_window) * config_.pri_s +
             static_cast<double>(kBlockEpochNs - epoch.gps_ns) * 1e-9;
    }
    curf::Status transmit_history(std::int64_t first,
                                  std::int32_t count,
                                  curf::Epoch epoch,
                                  curf::TransmitSlice& out) const noexcept override {
      return fill_transmissions(first, count, epoch, out);
    }
    curf::Status units(std::int64_t from_window,
                       std::int32_t max_units,
                       curf::TimelineUnit* out,
                       std::int32_t* unit_count) const noexcept override {
      if (out == nullptr || unit_count == nullptr || max_units < 1) {
        return curf::failure(curf::StatusCode::invalid_argument, "test timeline units");
      }
      const std::int64_t remaining =
          config_.planned_windows < 0
              ? 1024
              : config_.first_window + config_.planned_windows - from_window;
      out[0] = {from_window,
                static_cast<std::int32_t>(std::clamp<std::int64_t>(remaining, 0, 1 << 20))};
      *unit_count = remaining > 0 ? 1 : 0;
      return curf::success();
    }
    curf::Status windows(std::int64_t first,
                         std::int32_t count,
                         curf::Epoch epoch,
                         curf::Windows& windows,
                         curf::WindowSar&) const noexcept override {
      if (!in_range(first, count))
        return curf::failure(curf::StatusCode::invalid_argument, "test timeline range");
      for (std::int32_t n = 0; n < count; ++n) {
        const std::int64_t w = first + n;
        if (auto* p = host_rows<std::int64_t>(windows.NominalTx))
          p[n] = kTransmissionBase + (w - config_.first_window);
        if (auto* p = host_rows<double>(windows.RcvTime)) p[n] = time_of(w, epoch);
        if (auto* p = host_rows<double>(windows.SC0)) p[n] = config_.axis0;
        if (auto* p = host_rows<double>(windows.SCSS)) p[n] = config_.axis_step;
      }
      return curf::success();
    }
    curf::Status transmissions(curf::Epoch t0,
                               curf::Epoch t1,
                               curf::Epoch epoch,
                               curf::TransmitSlice& out) const noexcept override {
      // Windows whose time lies in [t0, t1).
      const double start = time_of(config_.first_window, epoch);
      const double low = static_cast<double>(t0.gps_ns - epoch.gps_ns) * 1e-9;
      const double high = static_cast<double>(t1.gps_ns - epoch.gps_ns) * 1e-9;
      std::int64_t first =
          config_.first_window +
          static_cast<std::int64_t>(std::ceil((low - start) / config_.pri_s - 1e-9));
      first = std::max(first, config_.first_window);
      std::int64_t last =
          config_.first_window +
          static_cast<std::int64_t>(std::ceil((high - start) / config_.pri_s - 1e-9));
      if (config_.planned_windows >= 0)
        last = std::min(last, config_.first_window + config_.planned_windows);
      return fill_transmissions(first,
                                static_cast<std::int32_t>(std::max<std::int64_t>(0, last - first)),
                                epoch,
                                out);
    }

   private:
    bool in_range(std::int64_t first, std::int32_t count) const {
      return first >= config_.first_window && count >= 0 &&
             (config_.planned_windows < 0 ||
              first + count <= config_.first_window + config_.planned_windows);
    }
    curf::Status fill_transmissions(std::int64_t first,
                                    std::int32_t count,
                                    curf::Epoch epoch,
                                    curf::TransmitSlice& out) const noexcept {
      if (!in_range(first, count))
        return curf::failure(curf::StatusCode::invalid_argument, "test timeline range");
      if (out.count < count)
        return curf::failure(curf::StatusCode::work_limit, "test timeline capacity");
      for (std::int32_t n = 0; n < count; ++n) {
        const std::int64_t w = first + n;
        if (auto* p = host_rows<std::int64_t>(out.transmission_id))
          p[n] = kTransmissionBase + (w - config_.first_window);
        if (auto* p = host_rows<double>(out.TxTime)) p[n] = time_of(w, epoch);
        if (auto* p = host_rows<double>(out.carrier_hz)) p[n] = config_.carrier_hz;
        if (auto* p = host_rows<std::uint32_t>(out.transmitter_id)) p[n] = 0;
        if (auto* p = host_rows<std::uint32_t>(out.waveform_id)) p[n] = 0;
        if (auto* p = host_rows<float>(out.peak_power_w)) p[n] = 1.0F;
      }
      out.count = count;
      return curf::success();
    }
    TimelineConfig config_;
  };

  inline curf::WaveformForm rectangular_form(double duration_s, double bandwidth_hz) {
    curf::WaveformForm form{};
    form.family = curf::WaveformFamily::rectangular;
    form.sample_origin_s = 0.0;
    form.support_end_s = duration_s;
    form.energy_s = duration_s;
    form.bandwidth_hz = bandwidth_hz;
    form.rectangular.duration_s = duration_s;
    return form;
  }

  class TestWaveform final : public curf::IWaveform {
   public:
    explicit TestWaveform(double duration_s = 1e-6, double bandwidth_hz = 500e6) {
      forms_.push_back(rectangular_form(duration_s, bandwidth_hz));
    }
    curf::ModelInfo info() const noexcept override {
      return {"test.waveform", "IWaveform", 1, 0, 0};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::int32_t count() const noexcept override {
      return static_cast<std::int32_t>(forms_.size());
    }
    curf::WaveformInfo describe(std::uint32_t) const noexcept override { return {}; }
    curf::Status form(std::uint32_t id, curf::WaveformForm& out) const noexcept override {
      if (id >= forms_.size())
        return curf::failure(curf::StatusCode::invalid_argument, "test waveform id");
      out = forms_[id];
      return curf::success();
    }
    curf::Status samples(std::uint32_t,
                         double,
                         curf::TensorView,
                         const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "test waveform");
    }
    curf::Status spectrum(std::uint32_t,
                          const curf::TensorView&,
                          curf::TensorView,
                          const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "test waveform");
    }
    curf::Status phase(std::uint32_t,
                       const curf::TensorView&,
                       curf::TensorView,
                       const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "test waveform");
    }

   private:
    std::vector<curf::WaveformForm> forms_;
  };

  // A straight constant-velocity track: position(t) = start + velocity t, t in s after the
  // block epoch (host tensors only).
  class TestPlatform final : public curf::IKinematics {
   public:
    TestPlatform(Vec3 start, Vec3 velocity) : start_(start), velocity_(velocity) {}
    curf::ModelInfo info() const noexcept override {
      return {"test.platform", "IKinematics", 1, 0, 0};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint64_t entity_id() const noexcept override { return 7; }
    curf::Status pose(curf::Epoch epoch,
                      const curf::TensorView& t_s,
                      curf::TensorView pos,
                      curf::TensorView vel,
                      curf::TensorView attitude,
                      curf::TensorView angular_velocity) const noexcept override {
      if (t_s.device == curf::Device::cuda || pos.device == curf::Device::cuda) {
        return curf::failure(curf::StatusCode::not_supported, "test platform: host tensors only");
      }
      const auto* t = host_rows<const double>(t_s);
      const std::int64_t n = t_s.shape[0];
      const double offset = static_cast<double>(epoch.gps_ns - kBlockEpochNs) * 1e-9;
      for (std::int64_t i = 0; i < n; ++i) {
        const Vec3 p = start_ + (t[i] + offset) * velocity_;
        if (auto* q = host_rows<double>(pos)) {
          q[3 * i] = p.x;
          q[3 * i + 1] = p.y;
          q[3 * i + 2] = p.z;
        }
        if (auto* q = host_rows<double>(vel)) {
          q[3 * i] = velocity_.x;
          q[3 * i + 1] = velocity_.y;
          q[3 * i + 2] = velocity_.z;
        }
        if (auto* q = host_rows<double>(attitude)) {
          q[4 * i] = 1.0;
          q[4 * i + 1] = q[4 * i + 2] = q[4 * i + 3] = 0.0;
        }
        if (auto* q = host_rows<double>(angular_velocity))
          q[3 * i] = q[3 * i + 1] = q[3 * i + 2] = 0.0;
      }
      return curf::success();
    }
    Vec3 at(double t_s) const { return start_ + t_s * velocity_; }
    Vec3 velocity() const { return velocity_; }

   private:
    Vec3 start_;
    Vec3 velocity_;
  };

  // An IEnvironmentModel that is not curf.terrain.surface (refused at bind).
  class PlainEnvironment final : public curf::IEnvironmentModel {
   public:
    curf::ModelInfo info() const noexcept override {
      return {"test.plain_environment",
              "IEnvironmentModel",
              1,
              0,
              curf::kEnvElevation | curf::kEnvSlope};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint32_t fields() const noexcept override { return curf::kEnvElevation | curf::kEnvSlope; }
    curf::Status reserve_samples(const curf::EnvSampleCapacity&,
                                 const curf::ExecCtx&) noexcept override {
      return curf::success();
    }
    curf::Status sample(std::uint32_t,
                        curf::Epoch,
                        const curf::TensorView&,
                        const curf::TensorView&,
                        const curf::TensorView&,
                        const curf::TensorView&,
                        const curf::EnvSampleOptions&,
                        curf::TensorView,
                        const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "plain environment");
    }
    curf::Status grid(curf::EnvField,
                      const curf::GridSpec&,
                      curf::Epoch,
                      double,
                      curf::TensorView,
                      const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "plain environment");
    }
    curf::Status spectral_moments(const curf::SpectralBand&,
                                  curf::TensorView,
                                  const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "plain environment");
    }
  };

  // ---- Crafted scenes in the layer format, imported by the surface ----

  struct InstanceRow {
    double x = 0.0;
    double y = 0.0;
    float ground = 0.0F;
    float height = 0.0F;
    float semi_major = 0.0F;
    float semi_minor = 0.0F;
    float rotation = 0.0F;
    float base = 0.0F;
    float lean_azimuth = 0.0F;
    float lean = 0.0F;
    float trunk = 0.0F;
    std::uint8_t template_id = kShrubTemplate;
    std::uint8_t process_id = kIsolated;
    std::uint64_t id = 0;
  };

  inline constexpr float kNominalMoisture = 0.20F;
  inline constexpr float kNominalRms = 0.01575F;
  inline constexpr float kNominalCorrelation = 0.055F;

  struct CraftedScene {
    LayerGrid grid;
    std::vector<float> elevation, canopy_top, canopy_base, canopy_density, soil_moisture, soil_rms,
        soil_corr, rows;
    // Imported as 1 everywhere unless a check sets it, so the crafted canopy keeps sigma_v V.
    std::vector<float> canopy_gain;
    std::vector<std::uint8_t> land_cover, canopy_template;
    std::vector<InstanceRow> instances;

    CraftedScene(double x0, double y0, double spacing, int nx, int ny) {
      grid.x0 = x0;
      grid.y0 = y0;
      grid.spacing = spacing;
      grid.nx = nx;
      grid.ny = ny;
      const std::size_t n = grid.cells();
      elevation.assign(n, 0.0F);
      canopy_top.assign(n, 0.0F);
      canopy_base.assign(n, 0.0F);
      canopy_density.assign(n, 0.0F);
      soil_moisture.assign(n, kNominalMoisture);
      soil_rms.assign(n, kNominalRms);
      soil_corr.assign(n, kNominalCorrelation);
      rows.assign(n, std::numeric_limits<float>::quiet_NaN());
      canopy_gain.assign(n, 1.0F);
      land_cover.assign(n, kGrass);
      canopy_template.assign(n, kNoTemplate);
    }

    std::size_t index(int i, int j) const { return cell_index(grid, i, j); }
    double cx(int i) const { return grid.x0 + (i + 0.5) * grid.spacing; }
    double cy(int j) const { return grid.y0 + (j + 0.5) * grid.spacing; }
    double x1() const { return grid.x0 + grid.nx * grid.spacing; }
    double y1() const { return grid.y0 + grid.ny * grid.spacing; }

    template <typename F>
    void for_cells(F&& f) {
      for (int j = 0; j < grid.ny; ++j)
        for (int i = 0; i < grid.nx; ++i) f(i, j, index(i, j), cx(i), cy(j));
    }

    void set_elevation(const std::function<double(double, double)>& z) {
      for_cells([&](int, int, std::size_t c, double x, double y) {
        elevation[c] = static_cast<float>(z(x, y));
      });
    }
    void set_class(std::uint8_t land_class, const std::function<bool(double, double)>& where) {
      for_cells([&](int, int, std::size_t c, double x, double y) {
        if (where(x, y)) {
          land_cover[c] = land_class;
          rows[c] = land_class == kCrop ? 0.5F : std::numeric_limits<float>::quiet_NaN();
        }
      });
    }
    // Constant base and top over the cells whose center satisfies `where`, density 1.
    void set_canopy(std::uint8_t template_id,
                    float base,
                    float top,
                    const std::function<bool(double, double)>& where) {
      for_cells([&](int, int, std::size_t c, double x, double y) {
        if (where(x, y)) {
          canopy_template[c] = template_id;
          canopy_base[c] = base;
          canopy_top[c] = top;
          canopy_density[c] = 1.0F;
        }
      });
    }
    // A vertical cylinder crown: cells whose center lies within `radius` of the stem.
    void add_cylinder_crown(double sx,
                            double sy,
                            double radius,
                            std::uint8_t template_id,
                            float base,
                            float top) {
      set_canopy(template_id, base, top, [&](double x, double y) {
        return std::hypot(x - sx, y - sy) < radius;
      });
    }
    // A spheroid crown (horizontal semi-axis radius, vertical semi-axis half_height, center
    // `center` above ground): base and top are the spheroid's surfaces at each cell center.
    void add_spheroid_crown(double sx,
                            double sy,
                            double radius,
                            double center,
                            double half_height,
                            std::uint8_t template_id) {
      for_cells([&](int, int, std::size_t c, double x, double y) {
        const double r = std::hypot(x - sx, y - sy);
        if (r < radius) {
          const double h = half_height * std::sqrt(1.0 - r * r / (radius * radius));
          canopy_template[c] = template_id;
          canopy_base[c] = static_cast<float>(center - h);
          canopy_top[c] = static_cast<float>(center + h);
          canopy_density[c] = 1.0F;
        }
      });
    }
    void add_tree(std::uint64_t id,
                  double x,
                  double y,
                  std::uint8_t template_id,
                  float height,
                  float base,
                  float trunk_diameter,
                  float crown_radius) {
      InstanceRow row;
      row.id = id;
      row.x = x;
      row.y = y;
      const auto [i, j] = nearest_cell(grid, x, y);
      row.ground = elevation[index(i, j)];
      row.height = height;
      row.base = base;
      row.trunk = trunk_diameter;
      row.semi_major = row.semi_minor = crown_radius;
      row.template_id = template_id;
      row.process_id = kIsolated;
      instances.push_back(row);
    }
    // A shrub instance (no trunk carrier); every crafted scene lists at least one row so the
    // surface imports the table instead of generating instances.
    void add_shrub(std::uint64_t id, double x, double y) {
      InstanceRow row;
      row.id = id;
      row.x = x;
      row.y = y;
      row.height = 1.5F;
      row.base = 0.0F;
      row.semi_major = row.semi_minor = 0.5F;
      row.template_id = kShrubTemplate;
      row.process_id = kIsolated;
      instances.push_back(row);
    }
    // Crown cells of the given templates (all when empty) for the chord reference.
    mref::CrownCells crowns(std::initializer_list<std::uint8_t> templates = {}) const {
      mref::CrownCells cells;
      cells.x0 = grid.x0;
      cells.y0 = grid.y0;
      cells.spacing = grid.spacing;
      cells.nx = grid.nx;
      cells.ny = grid.ny;
      cells.ground_z = 0.0;
      cells.base = canopy_base;
      cells.top = canopy_top;
      cells.template_id = canopy_template;
      if (templates.size() > 0) {
        for (auto& t : cells.template_id) {
          if (std::find(templates.begin(), templates.end(), t) == templates.end())
            t = mref::kNoTemplate;
        }
      }
      return cells;
    }
    double max_surface() const {
      double z = -std::numeric_limits<double>::infinity();
      for (std::size_t c = 0; c < elevation.size(); ++c)
        z = std::max(z, static_cast<double>(elevation[c] + canopy_top[c]));
      return z;
    }
    double min_elevation() const { return *std::min_element(elevation.begin(), elevation.end()); }
  };

  template <typename V>
  void append_bytes(std::vector<std::uint8_t>& bytes, const V& value) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&value);
    bytes.insert(bytes.end(), p, p + sizeof(V));
  }

  // Writes the eleven layers, instances.bin and layers.json.
  inline bool write_scene(CheckLog& log,
                          const std::filesystem::path& directory,
                          const CraftedScene& scene) {
    std::filesystem::create_directories(directory);
    const std::vector<std::pair<std::string, std::vector<std::uint8_t>>> layers{
        {"elevation", bytes_of(scene.elevation)},
        {"land_cover", scene.land_cover},
        {"canopy_top", bytes_of(scene.canopy_top)},
        {"canopy_base", bytes_of(scene.canopy_base)},
        {"canopy_density", bytes_of(scene.canopy_density)},
        {"canopy_template", scene.canopy_template},
        {"soil_moisture", bytes_of(scene.soil_moisture)},
        {"soil_rms_height", bytes_of(scene.soil_rms)},
        {"soil_correlation_length", bytes_of(scene.soil_corr)},
        {"row_direction", bytes_of(scene.rows)},
        {"canopy_gain", bytes_of(scene.canopy_gain)}};
    std::string entries;
    for (const auto& [name, bytes] : layers) {
      const LayerSpec* spec = layer_spec(name);
      if (!write_file(directory / (name + ".bin"), bytes.data(), bytes.size())) {
        return log.is_true("write layer " + name, false);
      }
      entries += std::string(entries.empty() ? "" : ", ") + "{\"name\": " + json_string(name) +
                 ", \"dtype\": " + json_string(spec->dtype) +
                 ", \"units\": " + json_string(spec->units) +
                 ", \"file\": " + json_string(name + ".bin") + "}";
    }
    std::vector<std::uint8_t> table;
    for (const InstanceRow& r : scene.instances) {
      append_bytes(table, r.x);
      append_bytes(table, r.y);
      append_bytes(table, r.ground);
      append_bytes(table, r.height);
      append_bytes(table, r.semi_major);
      append_bytes(table, r.semi_minor);
      append_bytes(table, r.rotation);
      append_bytes(table, r.base);
      append_bytes(table, r.lean_azimuth);
      append_bytes(table, r.lean);
      append_bytes(table, r.trunk);
      append_bytes(table, r.template_id);
      append_bytes(table, r.process_id);
      append_bytes(table, r.id);
    }
    if (!write_file(directory / "instances.bin", table.data(), table.size())) {
      return log.is_true("write instances.bin", false);
    }
    const std::array<std::pair<const char*, const char*>, 14> columns{
        {{"x_m", "f64"},
         {"y_m", "f64"},
         {"ground_elevation_m", "f32"},
         {"height_m", "f32"},
         {"crown_semi_major_m", "f32"},
         {"crown_semi_minor_m", "f32"},
         {"crown_rotation_rad", "f32"},
         {"crown_base_m", "f32"},
         {"lean_azimuth_rad", "f32"},
         {"lean_angle_rad", "f32"},
         {"trunk_diameter_m", "f32"},
         {"template_id", "u8"},
         {"process_id", "u8"},
         {"instance_id", "u64"}}};
    std::string column_text;
    for (const auto& [name, dtype] : columns) {
      column_text += std::string(column_text.empty() ? "" : ", ") +
                     "{\"name\": " + json_string(name) + ", \"dtype\": " + json_string(dtype) + "}";
    }
    const LayerGrid& g = scene.grid;
    const std::string manifest =
        "{\"format\": \"curf.terrain.layers\", \"version\": 1, \"georeference\": "
        "{\"latitude_deg\": 47.25, "
        "\"longitude_deg\": -122.5, \"height_m\": 12.5, \"crs\": \"EPSG:4326\"}, \"origin_m\": [" +
        json_number(g.x0) + ", " + json_number(g.y0) +
        "], \"spacing_m\": " + json_number(g.spacing) + ", \"nx\": " + std::to_string(g.nx) +
        ", \"ny\": " + std::to_string(g.ny) + ", \"layers\": [" + entries +
        "], \"instances\": {\"file\": \"instances.bin\", \"count\": " +
        std::to_string(scene.instances.size()) + ", \"columns\": [" + column_text +
        "]}, \"generator\": \"imported\"}\n";
    return log.is_true("write layers.json", write_text(directory / "layers.json", manifest));
  }

  // curf.terrain.surface importing every crafted layer and the instance table.
  inline std::string surface_yaml(const CraftedScene& scene,
                                  const std::filesystem::path& directory) {
    TerrainScene s;
    s.seed = 1;
    s.origin_m = {scene.grid.x0, scene.grid.y0};
    s.extent_m = {scene.grid.nx * scene.grid.spacing, scene.grid.ny * scene.grid.spacing};
    s.spacing_m = scene.grid.spacing;
    s.preset = "flat_farmland";
    s.layers_import = directory.string();
    return scene_yaml(s);
  }

  // ---- curf.terrain.clutter parameters ----

  struct MechanismConfig {
    std::uint64_t seed = 1;
    std::array<double, 2> origin_m{0.0, 0.0};
    std::array<double, 2> extent_m{0.0, 0.0};
    std::optional<double> patch_spacing_m;  // empty: the key is omitted, which means auto
    int canopy_layers = 2;
    bool ground = true, canopy = true, trunk = true, shadow = true, motion = true;
    double wind_mps = 4.0;
    std::optional<std::int64_t> visibility_interval_ns = 0;  // empty: omitted, auto
    std::optional<double> footprint_radius_m;
    std::optional<std::int64_t> max_tile_carriers;
    std::optional<std::int64_t> max_trunks;
    std::optional<std::int64_t> max_block_rows;
    std::string extra;     // raw YAML lines appended (error paths)
    std::string raw_yaml;  // when set, replaces the whole document (error paths)
  };

  inline MechanismConfig whole_scene(const CraftedScene& scene) {
    MechanismConfig c;
    c.origin_m = {scene.grid.x0, scene.grid.y0};
    c.extent_m = {scene.grid.nx * scene.grid.spacing, scene.grid.ny * scene.grid.spacing};
    c.patch_spacing_m = scene.grid.spacing;
    return c;
  }

  inline std::string clutter_yaml(const MechanismConfig& c) {
    if (!c.raw_yaml.empty()) return c.raw_yaml;
    const auto flag = [](bool v) { return v ? "true" : "false"; };
    std::string yaml = "seed: " + std::to_string(c.seed) + "\n";
    yaml += "region: {origin_m: [" + yaml_real(c.origin_m[0]) + ", " + yaml_real(c.origin_m[1]) +
            "], extent_m: [" + yaml_real(c.extent_m[0]) + ", " + yaml_real(c.extent_m[1]) + "]}\n";
    // An absent patch_spacing_m or visibility_interval_ns means auto.
    if (c.patch_spacing_m) yaml += "patch_spacing_m: " + yaml_real(*c.patch_spacing_m) + "\n";
    yaml += "canopy_layers: " + std::to_string(c.canopy_layers) + "\n";
    yaml += std::string("components: {ground: ") + flag(c.ground) + ", canopy: " + flag(c.canopy) +
            ", trunk: " + flag(c.trunk) + ", shadow: " + flag(c.shadow) +
            ", motion: " + flag(c.motion) + "}\n";
    yaml += "wind_mps: " + yaml_real(c.wind_mps) + "\n";
    if (c.visibility_interval_ns)
      yaml += "visibility_interval_ns: " + std::to_string(*c.visibility_interval_ns) + "\n";
    if (c.footprint_radius_m)
      yaml += "footprint_radius_m: " + yaml_real(*c.footprint_radius_m) + "\n";
    if (c.max_tile_carriers)
      yaml += "max_tile_carriers: " + std::to_string(*c.max_tile_carriers) + "\n";
    if (c.max_trunks) yaml += "max_trunks: " + std::to_string(*c.max_trunks) + "\n";
    if (c.max_block_rows) yaml += "max_block_rows: " + std::to_string(*c.max_block_rows) + "\n";
    return yaml + c.extra;
  }

  // ---- The sink: storage for every sub-batch of one block ----

  class TestSink final : public curf::ICarrierSink {
   public:
    bool size(CheckLog& log, std::int64_t rows, std::int64_t carriers, std::int32_t sub_batches) {
      rows_ = rows;
      carriers_ = carriers;
      sub_batches_ = sub_batches;
      const std::size_t cells = static_cast<std::size_t>(rows * carriers) * sub_batches;
      const std::size_t labels = static_cast<std::size_t>(carriers) * sub_batches;
      return anchor_.allocate(log, 3 * static_cast<std::size_t>(sub_batches)) &&
             position_.allocate(log, 3 * cells) && velocity_.allocate(log, 3 * cells) &&
             amplitude_.allocate(log, 2 * cells) && instance_.allocate(log, labels) &&
             class_.allocate(log, labels) && bounce_.allocate(log, labels) && poison(log);
    }
    // NaN anchors, positions and amplitudes and 0x7F labels: whatever the mechanism does not
    // write shows in the checks.
    bool poison(CheckLog& log) {
      const std::size_t cells = static_cast<std::size_t>(rows_ * carriers_) * sub_batches_;
      const std::size_t labels = static_cast<std::size_t>(carriers_) * sub_batches_;
      reserved.assign(static_cast<std::size_t>(sub_batches_), {});
      submitted.clear();
      reserves = submits = cancels = 0;
      return cuda_ok(log,
                     "poison",
                     cudaMemset(anchor_.data(), 0xFF, 3 * sub_batches_ * sizeof(double))) &&
             cuda_ok(log,
                     "poison",
                     cudaMemset(position_.data(), 0xFF, 3 * cells * sizeof(double))) &&
             cuda_ok(log,
                     "poison",
                     cudaMemset(velocity_.data(), 0xFF, 3 * cells * sizeof(float))) &&
             cuda_ok(log,
                     "poison",
                     cudaMemset(amplitude_.data(), 0xFF, 2 * cells * sizeof(curf::c64))) &&
             cuda_ok(log,
                     "poison",
                     cudaMemset(instance_.data(), 0x7F, labels * sizeof(std::int64_t))) &&
             cuda_ok(log,
                     "poison",
                     cudaMemset(class_.data(), 0x7F, labels * sizeof(std::uint16_t))) &&
             cuda_ok(log, "poison", cudaMemset(bounce_.data(), 0x7F, labels)) &&
             cuda_ok(log, "poison", cudaDeviceSynchronize());
    }
    curf::Status reserve(const curf::CarrierBatchHeader& header,
                         const curf::SpectralCurveBinding&,
                         curf::CarrierReservation* out,
                         const curf::ExecCtx&) noexcept override {
      ++reserves;
      const std::int32_t b = header.sub_batch;
      if (out == nullptr || b < 0 || b >= sub_batches_ || header.n_tx > rows_ ||
          header.n_carriers > carriers_ || header.n_tx < 0 || header.n_carriers < 0) {
        return curf::failure(curf::StatusCode::work_limit, "test sink capacity");
      }
      reserved[static_cast<std::size_t>(b)] = header;
      const std::int64_t t = header.n_tx;
      const std::int64_t c = header.n_carriers;
      const std::size_t cell0 = static_cast<std::size_t>(rows_ * carriers_) * b;
      const std::size_t label0 = static_cast<std::size_t>(carriers_) * b;
      out->token = static_cast<std::uint64_t>(b) + 1;
      curf::CarrierArrays& a = out->arrays;
      a = {};
      using curf::Device;
      using curf::DType;
      a.anchor = view(anchor_.data() + 3 * b, DType::f64, Device::cuda, {3});
      a.entry_pos = view(position_.data() + 3 * cell0, DType::f64, Device::cuda, {t, c, 3});
      a.velocity = view(velocity_.data() + 3 * cell0, DType::f32, Device::cuda, {t, c, 3});
      a.amplitude = view(amplitude_.data() + 2 * cell0, DType::c64, Device::cuda, {t, c, 2});
      a.instance_id = view(instance_.data() + label0, DType::i64, Device::cuda, {c});
      a.class_id = view(class_.data() + label0, DType::u16, Device::cuda, {c});
      a.bounce_order = view(bounce_.data() + label0, DType::u8, Device::cuda, {c});
      return curf::success();
    }
    curf::Status submit(const curf::CarrierBatchHeader& header,
                        std::uint64_t token,
                        const curf::ExecCtx&) noexcept override {
      ++submits;
      if (token != static_cast<std::uint64_t>(header.sub_batch) + 1) {
        return curf::failure(curf::StatusCode::invalid_argument, "test sink token");
      }
      submitted.push_back(header);
      return curf::success();
    }
    curf::Status cancel(std::uint64_t, const curf::ExecCtx&) noexcept override {
      ++cancels;
      return curf::success();
    }

    std::int64_t rows() const { return rows_; }
    std::int64_t carriers() const { return carriers_; }
    const double* anchor(std::int32_t b) const { return anchor_.data() + 3 * b; }
    const double* position(std::int32_t b) const { return position_.data() + 3 * cell0(b); }
    const float* velocity(std::int32_t b) const { return velocity_.data() + 3 * cell0(b); }
    const curf::c64* amplitude(std::int32_t b) const { return amplitude_.data() + 2 * cell0(b); }
    const std::int64_t* instance(std::int32_t b) const { return instance_.data() + carriers_ * b; }
    const std::uint16_t* class_id(std::int32_t b) const { return class_.data() + carriers_ * b; }
    const std::uint8_t* bounce(std::int32_t b) const { return bounce_.data() + carriers_ * b; }

    std::vector<curf::CarrierBatchHeader> reserved;
    std::vector<curf::CarrierBatchHeader> submitted;
    int reserves = 0, submits = 0, cancels = 0;

   private:
    std::size_t cell0(std::int32_t b) const {
      return static_cast<std::size_t>(rows_ * carriers_) * b;
    }
    std::int64_t rows_ = 0, carriers_ = 0;
    std::int32_t sub_batches_ = 0;
    DeviceBuffer<double> anchor_, position_;
    DeviceBuffer<float> velocity_;
    DeviceBuffer<curf::c64> amplitude_;
    DeviceBuffer<std::int64_t> instance_;
    DeviceBuffer<std::uint16_t> class_;
    DeviceBuffer<std::uint8_t> bounce_;
  };

  // ---- Pulse blocks ----

  struct Row {
    double t_s = 0.0;  // since the block epoch
    Vec3 tx;           // scene frame
    Vec3 velocity;
    std::int64_t id = 0;
    double carrier_hz = 9.65e9;
    std::optional<Vec3> srp;  // SAR scene reference point of the row's window
  };

  // TX at `slant` from `center` at incidence theta and horizontal look azimuth phi (radar to
  // scene, from +x): the radar sits on the -look side.
  inline Vec3 tx_for(double theta, double phi, double slant, Vec3 center = {}) {
    return {center.x - slant * std::sin(theta) * std::cos(phi),
            center.y - slant * std::sin(theta) * std::sin(phi),
            center.z + slant * std::cos(theta)};
  }

  inline std::vector<Row> static_rows(const Vec3& tx,
                                      int count,
                                      double pri_s,
                                      double carrier_hz = 9.65e9,
                                      double first_s = 0.0) {
    std::vector<Row> rows;
    for (int n = 0; n < count; ++n) {
      Row r;
      r.t_s = first_s + n * pri_s;
      r.tx = tx;
      r.id = kTransmissionBase + n;
      r.carrier_hz = carrier_hz;
      rows.push_back(r);
    }
    return rows;
  }

  inline std::vector<Row> track_rows(const TestPlatform& platform,
                                     const std::vector<double>& times,
                                     std::int64_t first_id,
                                     double carrier_hz = 9.65e9) {
    std::vector<Row> rows;
    for (std::size_t n = 0; n < times.size(); ++n) {
      Row r;
      r.t_s = times[n];
      r.tx = platform.at(times[n]);
      r.velocity = platform.velocity();
      r.id = first_id + static_cast<std::int64_t>(n);
      r.carrier_hz = carrier_hz;
      rows.push_back(r);
    }
    return rows;
  }

  class Block {
   public:
    bool build(CheckLog& log,
               const std::vector<Row>& rows,
               std::int64_t block_index,
               cudaStream_t stream,
               const Vec3& anchor = {}) {
      const std::int64_t t = static_cast<std::int64_t>(rows.size());
      const std::size_t n = rows.size();
      const bool sar = n > 0 && std::all_of(rows.begin(), rows.end(), [](const Row& r) {
                         return r.srp.has_value();
                       });
      std::vector<std::int64_t> id(n);
      std::vector<double> time(n), pos(3 * n), carrier(n), zero_times(n, 0.0), srp(3 * n);
      std::vector<float> vel(3 * n, 0.0F), att(4 * n, 0.0F), power(n, 1.0F);
      std::vector<std::uint32_t> zeros(n, 0);
      std::vector<std::int32_t> nominal(n);
      const double a[3] = {anchor.x, anchor.y, anchor.z};
      for (std::size_t i = 0; i < n; ++i) {
        const double p[3] = {rows[i].tx.x, rows[i].tx.y, rows[i].tx.z};
        const double v[3] = {rows[i].velocity.x, rows[i].velocity.y, rows[i].velocity.z};
        id[i] = rows[i].id;
        time[i] = rows[i].t_s;
        for (int k = 0; k < 3; ++k) {
          pos[3 * i + k] = p[k] - a[k];
          vel[3 * i + k] = static_cast<float>(v[k]);
        }
        if (sar) {
          const double s[3] = {rows[i].srp->x, rows[i].srp->y, rows[i].srp->z};
          for (int k = 0; k < 3; ++k) srp[3 * i + k] = s[k] - a[k];
        }
        carrier[i] = rows[i].carrier_hz;
        att[4 * i] = 1.0F;
        nominal[i] = static_cast<std::int32_t>(i);
      }
      if (!h_id_.allocate(log, n) || !h_time_.allocate(log, n) || !h_pos_.allocate(log, 3 * n) ||
          !h_vel_.allocate(log, 3 * n) || !h_att_.allocate(log, 4 * n) ||
          !h_u32_.allocate(log, n) || !h_kind_.allocate(log, n) || !h_carrier_.allocate(log, n) ||
          !h_power_.allocate(log, n) || !h_sc0_.allocate(log, n) || !h_scss_.allocate(log, n) ||
          !h_srp_.allocate(log, 3 * n) || !h_channel_.allocate(log, 1) || !h_pol_.allocate(log, 1))
        return false;
      for (std::size_t i = 0; i < n; ++i) {
        h_id_.data()[i] = rows[i].id;
        h_time_.data()[i] = rows[i].t_s;
        h_pos_.data()[3 * i] = rows[i].tx.x;
        h_pos_.data()[3 * i + 1] = rows[i].tx.y;
        h_pos_.data()[3 * i + 2] = rows[i].tx.z;
        h_vel_.data()[3 * i] = rows[i].velocity.x;
        h_vel_.data()[3 * i + 1] = rows[i].velocity.y;
        h_vel_.data()[3 * i + 2] = rows[i].velocity.z;
        h_att_.data()[4 * i] = 1.0;
        h_carrier_.data()[i] = rows[i].carrier_hz;
        h_power_.data()[i] = 1.0F;
        if (sar) {
          h_srp_.data()[3 * i] = rows[i].srp->x;
          h_srp_.data()[3 * i + 1] = rows[i].srp->y;
          h_srp_.data()[3 * i + 2] = rows[i].srp->z;
        }
      }
      const std::vector<double> anchor_values = {anchor.x, anchor.y, anchor.z};
      if (!d_anchor_.upload(log, anchor_values, stream) || !d_id_.upload(log, id, stream) ||
          !d_time_.upload(log, time, stream) || !d_pos_.upload(log, pos, stream) ||
          !d_vel_.upload(log, vel, stream) || !d_att_.upload(log, att, stream) ||
          !d_carrier_.upload(log, carrier, stream) || !d_u32_.upload(log, zeros, stream) ||
          !d_power_.upload(log, power, stream) || !d_nominal_.upload(log, nominal, stream) ||
          !d_zero_times_.upload(log, zero_times, stream) || !d_srp_.upload(log, srp, stream) ||
          !cuda_ok(log, "block upload", cudaStreamSynchronize(stream)))
        return false;
      using curf::Device;
      using curf::DType;
      curf::PulseBlock& p = pulse_;
      p = {};
      p.header.contract = curf::kPulseBlockId;
      p.header.run_id = 1;
      p.header.scenario_id = kScenario;
      p.header.receiver_id = 7;
      p.header.block_index = static_cast<std::uint64_t>(block_index);
      p.header.window_begin = rows.empty() ? 0 : rows.front().id;
      p.header.window_count = static_cast<std::int32_t>(t);
      p.header.tx_count = static_cast<std::int32_t>(t);
      p.header.epoch = {kBlockEpochNs};
      p.header.scene_version = kSceneVersion;
      p.header.presence = sar ? static_cast<std::uint32_t>(curf::kHasSarGroup) : 0u;
      p.tx.count = static_cast<std::int32_t>(t);
      p.tx.transmission_id = view(h_id_.data(), DType::i64, Device::host_pinned, {t});
      p.tx.transmitter_id = view(h_u32_.data(), DType::u32, Device::host_pinned, {t});
      p.tx.kind = view(h_kind_.data(), DType::u8, Device::host_pinned, {t});
      p.tx.TxTime = view(h_time_.data(), DType::f64, Device::host_pinned, {t});
      p.tx.TxPos = view(h_pos_.data(), DType::f64, Device::host_pinned, {t, 3});
      p.tx.TxVel = view(h_vel_.data(), DType::f64, Device::host_pinned, {t, 3});
      p.tx.TxAtt = view(h_att_.data(), DType::f64, Device::host_pinned, {t, 4});
      p.tx.tx_config_id = p.tx.waveform_id = p.tx.beam_cmd_id = p.tx.tx_pattern_id =
          p.tx.tx_phase_ref_id = view(h_u32_.data(), DType::u32, Device::host_pinned, {t});
      p.tx.carrier_hz = view(h_carrier_.data(), DType::f64, Device::host_pinned, {t});
      p.tx.peak_power_w = view(h_power_.data(), DType::f32, Device::host_pinned, {t});
      p.windows.NominalTx = view(h_id_.data(), DType::i64, Device::host_pinned, {t});
      p.windows.RcvTime = view(h_time_.data(), DType::f64, Device::host_pinned, {t});
      p.windows.RcvPos = view(h_pos_.data(), DType::f64, Device::host_pinned, {t, 3});
      p.windows.RcvVel = view(h_vel_.data(), DType::f64, Device::host_pinned, {t, 3});
      p.windows.RcvAtt = view(h_att_.data(), DType::f64, Device::host_pinned, {t, 4});
      p.windows.SC0 = view(h_sc0_.data(), DType::f64, Device::host_pinned, {t});
      p.windows.SCSS = view(h_scss_.data(), DType::f64, Device::host_pinned, {t});
      if (sar) p.sar.SRPPos = view(h_srp_.data(), DType::f64, Device::host_pinned, {t, 3});
      h_channel_.data()[0] = curf::ChannelInfo{{0, 0, 0}, 0, 0.0F, curf::c64(1.0F, 0.0F)};
      p.channels = view(h_channel_.data(), DType::u8, Device::host_pinned, {1});
      p.pol_channels = view(h_pol_.data(), DType::u8, Device::host_pinned, {1});
      curf::PulseBlockDevice& d = p.device;
      d.anchor = view(d_anchor_.data(), DType::f64, Device::cuda, {3});
      d.transmission_id = view(d_id_.data(), DType::i64, Device::cuda, {t});
      d.tx_time = view(d_time_.data(), DType::f64, Device::cuda, {t});
      d.tx_pos = view(d_pos_.data(), DType::f64, Device::cuda, {t, 3});
      d.tx_vel = view(d_vel_.data(), DType::f32, Device::cuda, {t, 3});
      d.tx_att = view(d_att_.data(), DType::f32, Device::cuda, {t, 4});
      d.carrier_hz = view(d_carrier_.data(), DType::f64, Device::cuda, {t});
      d.waveform_id = d.beam_cmd_id = d.tx_pattern_id = d.tx_phase_ref_id = d.rx_phase_ref_id =
          view(d_u32_.data(), DType::u32, Device::cuda, {t});
      d.peak_power_w = view(d_power_.data(), DType::f32, Device::cuda, {t});
      d.nominal_tx = view(d_nominal_.data(), DType::i32, Device::cuda, {t});
      d.rcv_time = view(d_time_.data(), DType::f64, Device::cuda, {t});
      d.rcv_pos = view(d_pos_.data(), DType::f64, Device::cuda, {t, 3});
      d.rcv_vel = view(d_vel_.data(), DType::f32, Device::cuda, {t, 3});
      d.rcv_att = view(d_att_.data(), DType::f32, Device::cuda, {t, 4});
      d.sc0 = d.scss = view(d_zero_times_.data(), DType::f64, Device::cuda, {t});
      if (sar) d.srp = view(d_srp_.data(), DType::f64, Device::cuda, {t, 3});
      rows_ = rows;
      return true;
    }
    // SC0 and SCSS of every window (the timeline's values).
    void set_sampling(double axis0, double step) {
      for (std::size_t i = 0; i < rows_.size(); ++i) {
        h_sc0_.data()[i] = axis0;
        h_scss_.data()[i] = step;
      }
    }
    const curf::PulseBlock& pulse() const { return pulse_; }
    const std::vector<Row>& rows() const { return rows_; }

   private:
    curf::PulseBlock pulse_{};
    std::vector<Row> rows_;
    PinnedBuffer<std::int64_t> h_id_;
    PinnedBuffer<double> h_time_, h_pos_, h_vel_, h_att_, h_carrier_, h_sc0_, h_scss_, h_srp_;
    PinnedBuffer<std::uint32_t> h_u32_;
    PinnedBuffer<std::uint8_t> h_kind_;
    PinnedBuffer<float> h_power_;
    PinnedBuffer<curf::ChannelInfo> h_channel_;
    PinnedBuffer<curf::PolChannelInfo> h_pol_;
    DeviceBuffer<double> d_anchor_, d_time_, d_pos_, d_carrier_, d_zero_times_, d_srp_;
    DeviceBuffer<std::int64_t> d_id_;
    DeviceBuffer<float> d_vel_, d_att_, d_power_;
    DeviceBuffer<std::uint32_t> d_u32_;
    DeviceBuffer<std::int32_t> d_nominal_;
  };

  // ---- Carriers of a run, keyed by label, per global row ----

  using Pair = std::array<std::complex<float>, 2>;  // [S_hh, S_vv]

  struct Carrier {
    Label label;
    std::vector<std::uint8_t> present;           // per row
    std::vector<Pair> amplitude;                 // per row; 0 where absent
    std::vector<std::array<double, 3>> raw;      // per row (keep_positions) or the first row
    std::vector<std::array<float, 3>> velocity;  // per row (keep_positions) or the first row
    Vec3 position;                               // absolute, from the first row seen

    double power(std::size_t row, int pol) const { return std::norm(amplitude[row][pol]); }
  };

  struct Series {
    bool keep_positions = false;
    std::size_t rows = 0;
    std::map<Key, std::size_t> index;
    std::vector<Carrier> carriers;
    std::vector<curf::CarrierBatchHeader> headers;  // every submitted header, in order
    std::vector<std::array<double, 3>> anchors;     // per submitted sub-batch
    std::int64_t duplicates = 0;                    // a label twice in one block
    std::int64_t nonfinite = 0;                     // NaN or Inf amplitude or position

    const Carrier* find(const Key& key) const {
      const auto it = index.find(key);
      return it == index.end() ? nullptr : &carriers[it->second];
    }
    void extend(std::size_t total_rows) {
      rows = total_rows;
      for (Carrier& c : carriers) {
        c.present.resize(rows, 0);
        c.amplitude.resize(rows, Pair{});
        if (keep_positions) {
          c.raw.resize(rows, {});
          c.velocity.resize(rows, {});
        }
      }
    }
    template <typename F>
    void each(int component, F&& f) const {
      for (const Carrier& c : carriers)
        if (c.label.component() == component) f(c);
    }
  };

  // Reads every submitted sub-batch of the block into `series` at rows [row0, row0 + T).
  inline bool download(CheckLog& log,
                       const TestSink& sink,
                       std::size_t row0,
                       std::int64_t rows,
                       cudaStream_t stream,
                       Series& series) {
    series.extend(std::max(series.rows, row0 + static_cast<std::size_t>(rows)));
    std::map<Key, int> seen;
    for (const curf::CarrierBatchHeader& h : sink.submitted) {
      const std::int32_t b = h.sub_batch;
      const std::size_t t = static_cast<std::size_t>(h.n_tx);
      const std::size_t c = static_cast<std::size_t>(h.n_carriers);
      std::vector<double> anchor(3), position(3 * t * c);
      std::vector<float> velocity(3 * t * c);
      std::vector<curf::c64> amplitude(2 * t * c);
      std::vector<std::int64_t> instance(c);
      std::vector<std::uint16_t> class_id(c);
      std::vector<std::uint8_t> bounce(c);
      if (!cuda_ok(log,
                   "download anchor",
                   cudaMemcpyAsync(anchor.data(),
                                   sink.anchor(b),
                                   3 * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream)) ||
          !cuda_ok(log,
                   "download positions",
                   cudaMemcpyAsync(position.data(),
                                   sink.position(b),
                                   position.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   stream)) ||
          !cuda_ok(log,
                   "download velocity",
                   cudaMemcpyAsync(velocity.data(),
                                   sink.velocity(b),
                                   velocity.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost,
                                   stream)) ||
          !cuda_ok(log,
                   "download amplitude",
                   cudaMemcpyAsync(amplitude.data(),
                                   sink.amplitude(b),
                                   amplitude.size() * sizeof(curf::c64),
                                   cudaMemcpyDeviceToHost,
                                   stream)) ||
          !cuda_ok(log,
                   "download labels",
                   cudaMemcpyAsync(instance.data(),
                                   sink.instance(b),
                                   c * sizeof(std::int64_t),
                                   cudaMemcpyDeviceToHost,
                                   stream)) ||
          !cuda_ok(log,
                   "download labels",
                   cudaMemcpyAsync(class_id.data(),
                                   sink.class_id(b),
                                   c * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToHost,
                                   stream)) ||
          !cuda_ok(
              log,
              "download labels",
              cudaMemcpyAsync(bounce.data(), sink.bounce(b), c, cudaMemcpyDeviceToHost, stream)) ||
          !cuda_ok(log, "synchronize the download", cudaStreamSynchronize(stream)))
        return false;
      series.headers.push_back(h);
      series.anchors.push_back({anchor[0], anchor[1], anchor[2]});
      for (std::size_t k = 0; k < c; ++k) {
        const Key key{class_id[k], instance[k]};
        if (instance[k] < 0) continue;  // padding
        if (seen[key]++ > 0) {
          ++series.duplicates;
          continue;
        }
        auto [it, inserted] = series.index.emplace(key, series.carriers.size());
        if (inserted) {
          Carrier carrier;
          carrier.label = {class_id[k], instance[k], bounce[k]};
          carrier.present.assign(series.rows, 0);
          carrier.amplitude.assign(series.rows, Pair{});
          if (series.keep_positions) {
            carrier.raw.assign(series.rows, {});
            carrier.velocity.assign(series.rows, {});
          }
          const double* p = &position[3 * k];
          carrier.position = {anchor[0] + p[0], anchor[1] + p[1], anchor[2] + p[2]};
          carrier.raw.push_back({p[0], p[1], p[2]});
          carrier.velocity.push_back({velocity[3 * k], velocity[3 * k + 1], velocity[3 * k + 2]});
          if (series.keep_positions) {
            carrier.raw.pop_back();
            carrier.velocity.pop_back();
          }
          series.carriers.push_back(std::move(carrier));
        }
        Carrier& carrier = series.carriers[it->second];
        for (std::size_t r = 0; r < t; ++r) {
          const std::size_t cell = r * c + k;
          Pair pair;
          std::memcpy(static_cast<void*>(pair.data()), &amplitude[2 * cell], sizeof(Pair));
          const double* p = &position[3 * cell];
          const bool finite = std::isfinite(pair[0].real()) && std::isfinite(pair[0].imag()) &&
                              std::isfinite(pair[1].real()) && std::isfinite(pair[1].imag()) &&
                              std::isfinite(p[0] + p[1] + p[2]);
          series.nonfinite += finite ? 0 : 1;
          carrier.present[row0 + r] = 1;
          carrier.amplitude[row0 + r] = pair;
          if (series.keep_positions) {
            carrier.raw[row0 + r] = {p[0], p[1], p[2]};
            carrier.velocity[row0 + r] = {velocity[3 * cell],
                                          velocity[3 * cell + 1],
                                          velocity[3 * cell + 2]};
          }
        }
      }
    }
    return true;
  }

  // ---- A prepared mechanism over one crafted scene, run block by block ----

  struct Setup {
    TimelineConfig timeline;
    double pulse_s = 1e-6;
    double bandwidth_hz = 500e6;
    std::optional<std::pair<Vec3, Vec3>> platform;  // start, velocity: bind the platform slot
    std::int64_t max_rows = 16;  // sink rows; max_block_rows unless the config sets it
    // Error paths: another model in the terrain slot, or a slot left unbound.
    curf::IModel* terrain_override = nullptr;
    bool bind_terrain = true;
    bool bind_timeline = true;
    bool bind_waveform = true;
  };

  class Run {
   public:
    // Write and import the scene, create, bind, size and prepare. On failure `stage` names the
    // step and `status` its result (error paths).
    bool start(CheckLog& log,
               Runtime& runtime,
               PluginModels& plugin,
               const std::filesystem::path& directory,
               const CraftedScene& scene,
               const MechanismConfig& config,
               const Setup& setup = {},
               bool quiet = false) {
      runtime_ = &runtime;
      timeline_ = std::make_unique<TestTimeline>(setup.timeline);
      waveform_ = std::make_unique<TestWaveform>(setup.pulse_s, setup.bandwidth_hz);
      if (setup.platform)
        platform_ = std::make_unique<TestPlatform>(setup.platform->first, setup.platform->second);
      if (!write_scene(log, directory, scene)) return false;
      CreateOutcome surface = plugin.create(kSurfaceName, surface_yaml(scene, directory), surface_);
      if (!surface.created()) return log.is_true("create the surface", false, surface.detail());
      if (!quiet_status_ok(
              log,
              "prepare the surface",
              surface_.handle.object->prepare(runtime.run_context(&scene_.snapshot))) ||
          !cuda_ok(log,
                   "synchronize after the surface prepare",
                   cudaStreamSynchronize(runtime.stream())))
        return false;
      MechanismConfig sized = config;
      if (!sized.max_block_rows) sized.max_block_rows = setup.max_rows;
      const CreateOutcome made = plugin.create(kClutterModelName, clutter_yaml(sized), mechanism_);
      if (!made.created()) {
        stage = "create";
        status = made.status;
        detail = made.detail();
        return quiet ? false
                     : log.is_true("create the mechanism",
                                   false,
                                   detail + "\n" + clutter_yaml(sized));
      }
      scatter_ = dynamic_cast<curf::IScatteringMechanism*>(mechanism_.handle.object);
      binder_ = dynamic_cast<curf::IModelBinder*>(mechanism_.handle.object);
      if (!log.is_true("the mechanism is an IScatteringMechanism and an IModelBinder",
                       scatter_ && binder_))
        return false;
      setup_ = setup;
      status =
          bind(setup.terrain_override != nullptr ? setup.terrain_override : surface_.handle.object);
      if (!curf::is_ok(status)) return fail(log, "bind", quiet);
      status = scatter_->capacity(capacity_);
      if (!curf::is_ok(status)) return fail(log, "capacity", quiet);
      const std::int64_t before = runtime.counter().bytes();
      status = scatter_->prepare(runtime.run_context(&scene_.snapshot));
      if (!curf::is_ok(status)) return fail(log, "prepare", quiet);
      if (!cuda_ok(log,
                   "synchronize after the mechanism prepare",
                   cudaStreamSynchronize(runtime.stream())))
        return false;
      prepare_bytes = runtime.counter().bytes() - before;
      return sink_.size(log,
                        setup.max_rows,
                        std::max<std::int64_t>(capacity_.carriers, 1),
                        std::max<std::int32_t>(capacity_.sub_batches, 1));
    }

    // Bind the slots (terrain, timeline, waveform, optional platform; objects empty).
    curf::Status bind(curf::IModel* terrain) {
      bindings_.clear();
      if (setup_.bind_terrain) bindings_.push_back({kTerrainSlot, terrain});
      if (setup_.bind_timeline) bindings_.push_back({kTimelineSlot, timeline_.get()});
      if (setup_.bind_waveform) bindings_.push_back({kWaveformSlot, waveform_.get()});
      if (platform_) bindings_.push_back({kPlatformSlot, platform_.get()});
      curf::ModelBindings bindings;
      bindings.data = bindings_.data();
      bindings.count = bindings_.size();
      return binder_->bind(bindings);
    }

    curf::Status evaluate(const Block& block) {
      const curf::CollectionLookahead lookahead{block.pulse().header.epoch,
                                                block.pulse().header.epoch,
                                                nullptr,
                                                kCollectionId};
      const curf::ExecCtx ctx = runtime_->context();
      curf::Status s = scatter_->prepare_collection(scene_.snapshot, lookahead, ctx);
      if (curf::is_ok(s)) s = scatter_->evaluate(block.pulse(), scene_.snapshot, sink_, ctx);
      return s;
    }

    // Evaluate one block of rows and append its carriers at row0.
    bool run(CheckLog& log,
             const std::vector<Row>& rows,
             std::int64_t block_index,
             std::size_t row0,
             Series& series) {
      Block block;
      if (!block.build(log, rows, block_index, runtime_->stream(), anchor)) return false;
      if (!sink_.poison(log)) return false;
      const curf::Status s = evaluate(block);
      if (!quiet_status_ok(log, "evaluate block " + std::to_string(block_index), s) ||
          !cuda_ok(log, "synchronize the block", cudaStreamSynchronize(runtime_->stream())))
        return false;
      return download(log,
                      sink_,
                      row0,
                      static_cast<std::int64_t>(rows.size()),
                      runtime_->stream(),
                      series);
    }

    // Evaluate `rows` in blocks of the given sizes (in order) into one series.
    bool run_split(CheckLog& log,
                   const std::vector<Row>& rows,
                   const std::vector<int>& sizes,
                   Series& series) {
      std::size_t row = 0;
      std::int64_t block = 0;
      for (const int size : sizes) {
        const std::vector<Row> part(rows.begin() + static_cast<std::ptrdiff_t>(row),
                                    rows.begin() + static_cast<std::ptrdiff_t>(row + size));
        if (!run(log, part, block++, row, series)) return false;
        row += static_cast<std::size_t>(size);
      }
      return log.is_true("the block sizes cover the rows", row == rows.size());
    }

    const curf::MechanismCapacity& capacity() const { return capacity_; }
    TestSink& sink() { return sink_; }
    curf::IScatteringMechanism& scatter() { return *scatter_; }
    curf::IModelBinder& binder() { return *binder_; }
    curf::IModel* surface() const { return surface_.handle.object; }
    curf::SceneSnapshot& scene() { return scene_.snapshot; }
    TestPlatform* platform() const { return platform_.get(); }

    Vec3 anchor{};  // the block anchor
    std::string stage;
    curf::Status status{curf::StatusCode::ok, "ok"};
    std::string detail;
    std::int64_t prepare_bytes = 0;

   private:
    bool fail(CheckLog& log, const char* step, bool quiet) {
      stage = step;
      detail = status.message != nullptr ? status.message : "";
      return quiet ? false : log.status_ok(std::string("mechanism ") + step, status);
    }

    Runtime* runtime_ = nullptr;
    Setup setup_;
    Scene scene_;
    std::unique_ptr<TestTimeline> timeline_;
    std::unique_ptr<TestWaveform> waveform_;
    std::unique_ptr<TestPlatform> platform_;
    CreatedModel surface_;  // declared before the mechanism: destroyed after it
    CreatedModel mechanism_;
    curf::IScatteringMechanism* scatter_ = nullptr;
    curf::IModelBinder* binder_ = nullptr;
    std::vector<curf::ModelBinding> bindings_;
    curf::MechanismCapacity capacity_{};
    TestSink sink_;
  };

  // ---- Small helpers ----

  inline double sq(double x) { return x * x; }
  inline double deg(double d) { return d * terrain_test::kPi / 180.0; }

  // Ground patch p of a region.
  struct PatchGrid {
    double x0 = 0.0, y0 = 0.0, spacing = 1.0;
    std::int64_t nx = 0, ny = 0;
    double cx(std::int64_t p) const { return x0 + (static_cast<double>(p % nx) + 0.5) * spacing; }
    double cy(std::int64_t p) const { return y0 + (static_cast<double>(p / nx) + 0.5) * spacing; }
    std::int64_t count() const { return nx * ny; }
  };

  inline PatchGrid patch_grid(const MechanismConfig& c, double spacing) {
    PatchGrid g;
    g.x0 = c.origin_m[0];
    g.y0 = c.origin_m[1];
    g.spacing = spacing;
    g.nx = std::llround(c.extent_m[0] / spacing);
    g.ny = std::llround(c.extent_m[1] / spacing);
    return g;
  }

  // The ratio of two powers of one carrier (shadow on / off): the transmissivity.
  inline double transmissivity(const Carrier& on,
                               const Carrier& off,
                               std::size_t row,
                               int pol = 0) {
    return on.power(row, pol) / off.power(row, pol);
  }

  inline double wrap_angle(double a) { return std::remainder(a, 2.0 * terrain_test::kPi); }

}  // namespace terrain_test::mechanism
