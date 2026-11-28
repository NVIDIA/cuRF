// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Test support for curf.land_clutter.clutter: fake timeline and waveform models, params
 * from YAML through the model's schema, and a launcher that reads every carrier back.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "stage/mechanism.hpp"

namespace land_clutter_test {
  using namespace curf;
  using curf::land_clutter::LandClutter;

  class FakeTimeline final : public ITimeline {
   public:
    TimelineDescription description{};
    FakeTimeline() {
      description.domain = Domain::fast_time;
      description.sample_count = 1000000;
      description.axis0 = 0;
      description.axis_step = 1e-6;  // a 1 s receive span: nothing is culled
      description.carrier_hz = 9.2e9;
      description.lookback_s = 0;
      description.collection_epoch = {0};
    }
    ModelInfo info() const noexcept override { return {"test.timeline", "ITimeline", 1, 0, 0}; }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status describe(TimelineDescription& out) const noexcept override {
      out = description;
      return success();
    }
    std::int64_t total_windows() const noexcept override { return 0; }
    Status transmit_history(std::int64_t,
                            std::int32_t,
                            Epoch,
                            TransmitSlice&) const noexcept override {
      return failure(StatusCode::not_supported, "fake");
    }
    Status units(std::int64_t, std::int32_t, TimelineUnit*, std::int32_t*) const noexcept override {
      return failure(StatusCode::not_supported, "fake");
    }
    Status windows(std::int64_t,
                   std::int32_t,
                   Epoch,
                   Windows&,
                   WindowSar&) const noexcept override {
      return failure(StatusCode::not_supported, "fake");
    }
    Status transmissions(Epoch, Epoch, Epoch, TransmitSlice&) const noexcept override {
      return failure(StatusCode::not_supported, "fake");
    }
  };

  class FakeWaveform final : public IWaveform {
   public:
    std::vector<WaveformForm> forms;
    FakeWaveform() { forms.push_back(rectangular(1e-6, 1e8)); }
    static WaveformForm rectangular(double duration_s, double bandwidth_hz) {
      WaveformForm form{};
      form.family = WaveformFamily::rectangular;
      form.sample_origin_s = 0;
      form.support_end_s = duration_s;
      form.energy_s = duration_s;
      form.bandwidth_hz = bandwidth_hz;
      form.rectangular.duration_s = duration_s;
      return form;
    }
    ModelInfo info() const noexcept override { return {"test.waveform", "IWaveform", 1, 0, 0}; }
    Status prepare(const RunContext&) noexcept override { return success(); }
    std::int32_t count() const noexcept override { return static_cast<std::int32_t>(forms.size()); }
    WaveformInfo describe(std::uint32_t) const noexcept override { return {}; }
    Status form(std::uint32_t id, WaveformForm& out) const noexcept override {
      if (id >= forms.size()) return failure(StatusCode::invalid_argument, "fake id");
      out = forms[id];
      return success();
    }
    Status samples(std::uint32_t, double, TensorView, const ExecCtx&) const noexcept override {
      return failure(StatusCode::not_supported, "fake");
    }
    Status spectrum(std::uint32_t,
                    const TensorView&,
                    TensorView,
                    const ExecCtx&) const noexcept override {
      return failure(StatusCode::not_supported, "fake");
    }
    Status phase(std::uint32_t,
                 const TensorView&,
                 TensorView,
                 const ExecCtx&) const noexcept override {
      return failure(StatusCode::not_supported, "fake");
    }
  };

  /** A valid empty scene snapshot with a chosen reference anchor. */
  struct Scene {
    SceneSnapshot snapshot{};
    explicit Scene(std::array<double, 3> anchor = {0, 0, 0}) {
      snapshot.contract = kSceneSnapshotId;
      snapshot.scenario_id = 11;
      snapshot.version = 3;
      for (int k = 0; k < 3; ++k) snapshot.frame.reference_anchor[k] = anchor[k];
      snapshot.instances.instance_id = {nullptr, DType::i64, Device::host, 1, 0, -1, {0}};
      snapshot.instances.class_id = {nullptr, DType::u16, Device::host, 1, 0, -1, {0}};
      snapshot.instances.kinematics_entity = {nullptr, DType::u64, Device::host, 1, 0, -1, {0}};
      snapshot.instances.pose = {nullptr, DType::f64, Device::host, 3, 0, -1, {0, 4, 4}};
      snapshot.clouds = {nullptr, DType::u8, Device::host, 2, 0, -1, {0, sizeof(ScattererCloud)}};
    }
  };

  /** Params parsed from YAML against the model's schema; owns the document. */
  struct ParsedParams {
    config::Document* document = nullptr;
    config::Error error{};
    Status status = success();
    explicit ParsedParams(const std::string& yaml) {
      status = config::parse_yaml(land_clutter::clutter_schema(),
                                  {yaml.data(), yaml.size()},
                                  document,
                                  error);
    }
    ~ParsedParams() {
      if (document) config::destroy_document(document);
    }
    const Params& params() const { return config::params(*document); }
  };

  inline void cuda_check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
      std::fprintf(stderr, "CUDA failure in %s: %s\n", what, cudaGetErrorString(error));
      std::exit(3);
    }
  }

  /** Frees test-owned device storage. */
  struct DeviceFree {
    void operator()(void* pointer) const noexcept { cudaFree(pointer); }
  };

  /**
   * One model with its fakes: create, bind and (optionally) prepare. There is no executor
   * here, so prepare() builds the field into test-owned storage (LandClutter::prepare_into);
   * the pipeline tests cover the executor-pool path of LandClutter::prepare.
   */
  struct Model {
    FakeTimeline timeline;
    FakeWaveform waveform;
    Scene scene;
    std::unique_ptr<void, DeviceFree> storage;  // declared before clutter: freed after it
    std::unique_ptr<LandClutter> clutter;
    Status status = success();
    std::string message;  // a copy of the failing status message

    Status fail(Status value) {
      status = value;
      message = value.message ? value.message : "";
      return value;
    }

    Status create(const std::string& yaml) {
      ParsedParams parsed(yaml);
      if (!is_ok(parsed.status)) {
        message = std::string(parsed.error.path) + ": " + parsed.error.message;
        status = parsed.status;
        return status;
      }
      IModel* raw = nullptr;
      const Status created = create_model<LandClutter>(raw, parsed.params());
      if (!is_ok(created)) return fail(created);
      clutter.reset(static_cast<LandClutter*>(raw));
      return success();
    }

    Status bind() {
      const ModelBinding bindings[] = {{land_clutter::kTimelineSlot, &timeline},
                                       {land_clutter::kWaveformSlot, &waveform}};
      const Status bound = clutter->bind({bindings, 2});
      if (!is_ok(bound)) return fail(bound);
      return success();
    }

    Status prepare() {
      RunContext run{};
      run.run_id = 1;
      run.device = 0;
      run.scene = &scene.snapshot;
      const std::size_t bytes = clutter->storage_bytes();
      void* pointer = nullptr;
      if (bytes > 0) cuda_check(cudaMalloc(&pointer, bytes), "field storage");
      storage.reset(pointer);
      const Status prepared = clutter->prepare_into(run, pointer, bytes, nullptr);
      if (!is_ok(prepared)) return fail(prepared);
      return success();
    }

    /** create + bind + prepare. */
    Status build(const std::string& yaml) {
      Status value = create(yaml);
      if (is_ok(value)) value = bind();
      if (is_ok(value)) value = prepare();
      return value;
    }
  };

  /** Source TX rows in the scene frame (FP64 positions, f32 velocities, times). */
  struct Rows {
    std::vector<std::array<double, 3>> position;
    std::vector<std::array<float, 3>> velocity;
    std::vector<double> time_s;
    std::vector<double> carrier_hz;  // per row; empty: the timeline's carrier
    double epoch_offset_s = 0;

    void add(std::array<double, 3> p, std::array<float, 3> v, double t) {
      position.push_back(p);
      velocity.push_back(v);
      time_s.push_back(t);
    }
    std::size_t size() const { return position.size(); }
    Rows subset(std::size_t first, std::size_t count) const {
      Rows out;
      out.epoch_offset_s = epoch_offset_s;
      for (std::size_t r = first; r < first + count; ++r) {
        out.add(position[r], velocity[r], time_s[r]);
        if (!carrier_hz.empty()) out.carrier_hz.push_back(carrier_hz[r]);
      }
      return out;
    }
  };

  /** Every carrier of one launch, read back to the host. */
  struct Carriers {
    std::size_t rows = 0, count = 0;
    std::vector<c64> amplitude;     // [T, C]
    std::vector<double> entry_pos;  // [T, C, 3]
    std::vector<float> velocity;    // [T, C, 3]
    std::vector<std::int64_t> instance_id;
    std::vector<std::uint16_t> class_id;
    std::vector<std::uint8_t> bounce_order;
    std::array<double, 3> anchor{};
    c64 at(std::size_t row, std::size_t carrier) const { return amplitude[row * count + carrier]; }
  };

  template <class T>
  T* device_copy(const std::vector<T>& host) {
    void* pointer = nullptr;
    cuda_check(cudaMalloc(&pointer, std::max<std::size_t>(1, host.size()) * sizeof(T)), "malloc");
    if (!host.empty()) {
      cuda_check(cudaMemcpy(pointer, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
                 "upload");
      // The launch reads the copy on a non-blocking stream, which the copy does not order.
      cuda_check(cudaDeviceSynchronize(), "upload synchronize");
    }
    return static_cast<T*>(pointer);
  }

  template <class T>
  T* device_alloc(std::size_t count) {
    void* pointer = nullptr;
    cuda_check(cudaMalloc(&pointer, std::max<std::size_t>(1, count) * sizeof(T)), "malloc");
    return static_cast<T*>(pointer);
  }

  template <class T>
  void download(std::vector<T>& host, const T* device, std::size_t count) {
    host.resize(count);
    if (count)
      cuda_check(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost),
                 "download");
  }

  /** Launch the model's kernel on rows and read every carrier back. */
  inline Carriers launch(const LandClutter& clutter,
                         const Rows& rows,
                         std::array<double, 3> anchor) {
    const std::size_t count = static_cast<std::size_t>(clutter.patch_total());
    const std::size_t t = rows.size();
    std::vector<double> anchor_values(3), position(3 * t), time(t), carrier(t);
    std::vector<float> velocity(3 * t);
    for (int k = 0; k < 3; ++k) anchor_values[k] = anchor[k];
    for (std::size_t r = 0; r < t; ++r) {
      for (int k = 0; k < 3; ++k) {
        position[3 * r + k] = rows.position[r][k] - anchor[k];
        velocity[3 * r + k] = rows.velocity[r][k];
      }
      time[r] = rows.time_s[r];
      carrier[r] = (rows.carrier_hz.empty() ? clutter.timing().carrier_hz : rows.carrier_hz[r]);
    }
    double* d_anchor = device_copy(anchor_values);
    double* d_position = device_copy(position);
    double* d_time = device_copy(time);
    float* d_velocity = device_copy(velocity);
    double* d_carrier = device_copy(carrier);
    land_clutter::CarrierOutputs out{device_alloc<double>(3 * t * count),
                                     device_alloc<float>(3 * t * count),
                                     device_alloc<c64>(t * count),
                                     device_alloc<std::int64_t>(count),
                                     device_alloc<std::uint16_t>(count),
                                     device_alloc<std::uint8_t>(count),
                                     device_alloc<double>(3)};
    const land_clutter::SourceRows source{d_anchor,
                                          d_position,
                                          d_time,
                                          d_velocity,
                                          d_carrier,
                                          static_cast<std::int32_t>(t),
                                          rows.epoch_offset_s,
                                          {anchor[0], anchor[1], anchor[2]}};
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const Status status = clutter.launch(source, out, stream);
    if (!is_ok(status)) {
      std::fprintf(stderr, "launch failed: %s\n", status.message);
      std::exit(3);
    }
    cuda_check(cudaStreamSynchronize(stream), "synchronize");
    cudaStreamDestroy(stream);
    Carriers carriers;
    carriers.rows = t;
    carriers.count = count;
    download(carriers.amplitude, out.amplitude, t * count);
    download(carriers.entry_pos, out.entry_pos, 3 * t * count);
    download(carriers.velocity, out.velocity, 3 * t * count);
    download(carriers.instance_id, out.instance_id, count);
    download(carriers.class_id, out.class_id, count);
    download(carriers.bounce_order, out.bounce_order, count);
    std::vector<double> anchor_out;
    download(anchor_out, out.anchor, 3);
    for (int k = 0; k < 3; ++k) carriers.anchor[k] = anchor_out[k];
    for (void* pointer : std::initializer_list<void*>{d_anchor,
                                                      d_position,
                                                      d_time,
                                                      d_velocity,
                                                      d_carrier,
                                                      out.entry_pos,
                                                      out.velocity,
                                                      out.amplitude,
                                                      out.instance_id,
                                                      out.class_id,
                                                      out.bounce_order,
                                                      out.anchor})
      cudaFree(pointer);
    return carriers;
  }

}  // namespace land_clutter_test
