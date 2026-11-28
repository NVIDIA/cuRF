// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Test harness for the receiver hardware effects: a registry with the effects and the
 * simulation's receiver models, models prepared by the runtime, complete pulse and signal
 * blocks, and one-call apply.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <curf/contracts/data.hpp>
#include <curf/contracts/validation.hpp>
#include <curf/core/allocator.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <curf/simulator/scene/models.hpp>
#include <memory>
#include <string>
#include <vector>

#include "../core/test_support.hpp"
#include "src/registration.hpp"

namespace receiver_hw_test {
  using namespace curf;
  using test::cuda_ok;
  using test::ok;

  inline void require(bool condition, const std::string& message) {
    test::require(condition, message.c_str());
  }

  inline bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
  }

  // Requires a refused Status whose message names `part`.
  inline void refused(Status status, const std::string& part, const std::string& what) {
    const std::string message = status.message ? status.message : "";
    require(!is_ok(status), what + " was accepted");
    require(contains(message, part), what + ": message '" + message + "' lacks '" + part + "'");
  }

  inline constexpr std::uint64_t kRunId = 7;

  // The run context the runtime prepares the models with.
  inline constexpr char kRunContext[] =
      R"({"curf_run_context": {"schema": 1}, "run_id": 7, "device": 0,
 "scenario_id": 1, "scene_version": 1,
 "frame": {"crs": "", "reference_anchor": [0, 0, 0], "recenter_origin": [0, 0, 0]},
 "clocks": [{"id": 1, "origin_gps_ns": 1300000000000000000}],
 "phases": [{"id": 1, "clock_id": 1, "origin_gps_ns": 1300000000000000000, "phase_cycles": 0}]})";

  // Registry with the receiver hardware effects and the simulation's models.
  // prepare() hands a model to a runtime pipeline that prepares it, as a
  // composed pipeline would; the model then stays live until the end.
  class Models {
   public:
    Models() {
      ok(receiver_hw::register_effects(registry_));
      ok(scene::register_types(registry_));
      config::Error error{};
      ok(RunContextOwner::from_yaml({kRunContext, sizeof(kRunContext) - 1}, context_, error));
    }
    ~Models() {
      // A destructor cannot report a failure.
      for (Prepared& prepared : prepared_) static_cast<void>(prepared.executor->drain());
      prepared_.clear();
      for (ModelObject& model : models_)
        if (model.object) destroy_model(model);
      for (config::Document* document : documents_) config::destroy_document(document);
      static_cast<void>(context_.drain());
    }
    Models(const Models&) = delete;
    Models& operator=(const Models&) = delete;

    // Normalize `yaml` against the type's schema and create the model. On
    // failure returns the status, with the schema or factory message.
    Status try_create(const std::string& type,
                      const std::string& yaml,
                      IReceiverEffect*& out,
                      std::string& message) {
      out = nullptr;
      RegisteredType registered{};
      ok(registry_.find(type.c_str(), registered));
      config::Document* tree = nullptr;
      config::Error error{};
      Status status = config::parse_yaml_tree({yaml.data(), yaml.size()}, tree, error);
      if (!is_ok(status)) {
        message = error.message;
        return status;
      }
      documents_.push_back(tree);
      config::Document* normalized = nullptr;
      status =
          config::normalize_params(*registered.schema, config::params(*tree), normalized, error);
      if (!is_ok(status)) {
        message = std::string(error.path) + ": " + error.message;
        return status;
      }
      documents_.push_back(normalized);
      ModelObject model{};
      status = registry_.create_model(type.c_str(), config::params(*normalized), model);
      if (!is_ok(status)) {
        message = status.message ? status.message : "";
        return status;
      }
      models_.push_back(model);
      out = dynamic_cast<IReceiverEffect*>(model.object);
      require(out != nullptr, type + " is not an IReceiverEffect");
      return status;
    }

    IReceiverEffect& create(const std::string& type, const std::string& yaml) {
      IReceiverEffect* effect = nullptr;
      std::string message;
      const Status status = try_create(type, yaml, effect, message);
      require(is_ok(status), "create " + type + " " + yaml + ": " + message);
      return *effect;
    }

    // Refused at normalization or construction, with `part` in the message.
    void refuse(const std::string& type, const std::string& yaml, const std::string& part) {
      IReceiverEffect* effect = nullptr;
      std::string message;
      const Status status = try_create(type, yaml, effect, message);
      require(!is_ok(status), type + " " + yaml + " was accepted");
      require(contains(message, part),
              type + " " + yaml + ": message '" + message + "' lacks '" + part + "'");
    }

    // Prepare a created model through a runtime pipeline that owns it from now on.
    void prepare(IReceiverEffect& effect) { ok(try_prepare(effect, std::size_t{256} << 20)); }

    Status try_prepare(IReceiverEffect& effect,
                       std::size_t device_budget,
                       PoolStats* rejected_stats = nullptr) {
      ModelObject* found = nullptr;
      for (ModelObject& model : models_)
        if (model.object == &effect) found = &model;
      require(found != nullptr, "prepare: the model was not created here");
      Prepared prepared;
      prepared.pipeline = std::make_unique<Pipeline>();
      prepared.executor = std::make_unique<OneSlotExecutor>();
      ok(prepared.pipeline->add_model(*found));
      ok(prepared.pipeline->seal());
      RunContext run{};
      ok(context_.context(run));
      ExecutorOptions options{};
      options.device_budget_bytes = device_budget;
      options.pinned_budget_bytes = std::size_t{16} << 20;
      options.host_budget_bytes = std::size_t{16} << 20;
      const Status status =
          prepared.executor->prepare(*prepared.pipeline, run, options, context_.owner());
      if (is_ok(status))
        prepared_.push_back(std::move(prepared));
      else if (rejected_stats)
        *rejected_stats = prepared.executor->device_stats();
      return status;
    }

    PoolStats device_stats() const noexcept { return prepared_.back().executor->device_stats(); }

   private:
    struct Prepared {
      std::unique_ptr<Pipeline> pipeline;
      std::unique_ptr<OneSlotExecutor> executor;
    };
    Registry registry_;
    RunContextOwner context_;
    std::vector<ModelObject> models_;
    std::vector<config::Document*> documents_;
    std::vector<Prepared> prepared_;
  };

  // Description of a noise-free c64 sqrt(W) stream.
  inline SignalDescription description(Domain domain,
                                       double sample_rate_hz,
                                       double noise_power = 0) {
    SignalDescription value{};
    value.domain = domain;
    value.sample_rate_hz = domain == Domain::fd_stepped ? 0 : sample_rate_hz;
    value.noise_power = noise_power;
    if (noise_power > 0) value.noise_bandwidth_hz = sample_rate_hz;
    return value;
  }

  inline SignalDescription described(const IReceiverEffect& effect, const SignalDescription& in) {
    SignalDescription out{};
    ok(effect.describe(in, out));
    return out;
  }

  using cfloat = std::complex<float>;

  // Pooled CUDA and pinned host tensors of one test.
  class Storage {
   public:
    Storage() {
      ok(MemoryPool::create({Device::cuda, 0, std::size_t{2} << 30}, cuda_));
      ok(MemoryPool::create({Device::host_pinned, -1, std::size_t{256} << 20}, pinned_));
      ok(Stream::create(0, stream_));
    }

    // A zeroed tensor of `dtype` and `shape` in CUDA or pinned host memory.
    TensorView tensor(Device device, DType dtype, std::initializer_list<std::int64_t> shape) {
      Tensor value;
      if (device == Device::cuda) {
        ok(Tensor::allocate(cuda_, dtype, {shape.begin(), shape.size()}, stream_, value));
        ok(stream_.synchronize());
      } else {
        ok(Tensor::allocate(pinned_, dtype, {shape.begin(), shape.size()}, value));
      }
      TensorView view{};
      AllocationLease lease;
      ok(value.dense_view(view, lease));
      const std::size_t bytes = value.layout().bytes;
      if (device == Device::cuda) {
        // The effects read the zeros on other nonblocking streams: finish the fill first.
        cuda_ok(cudaMemsetAsync(view.data, 0, bytes, stream_.handle()));
        ok(stream_.synchronize());
      } else {
        std::memset(view.data, 0, bytes);
      }
      tensors_.push_back(std::move(value));
      return view;
    }

   private:
    MemoryPool cuda_, pinned_;
    Stream stream_;
    std::vector<Tensor> tensors_;
  };

  inline void upload(const TensorView& view, const void* values, std::size_t bytes) {
    cuda_ok(cudaMemcpy(view.data, values, bytes, cudaMemcpyHostToDevice));
    // A pageable copy may still be in flight; the effects run on nonblocking streams.
    cuda_ok(cudaDeviceSynchronize());
  }

  // One block: [channels, windows, samples] c64 on the device and a complete,
  // valid pulse block. Window w's nominal transmission is ID 100 + w, sent
  // `since_tx_s[w]` before the window's reference time; an older transmission
  // (ID 99) precedes them in the slice.
  struct Block {
    int channels = 1, windows = 1, samples = 1;
    Domain domain = Domain::fast_time;
    double axis0 = 0, axis_step = 1e-8;
    std::int64_t block_index = 0;
    std::vector<double> since_tx_s;

    std::shared_ptr<Storage> storage;
    PulseBlock pulse{};
    SignalBlock signal{};
    TensorView input{}, output{};

    std::size_t count() const {
      return static_cast<std::size_t>(channels) * static_cast<std::size_t>(windows) *
             static_cast<std::size_t>(samples);
    }

    void build() {
      storage = std::make_shared<Storage>();
      Storage& s = *storage;
      if (since_tx_s.empty()) since_tx_s.assign(static_cast<std::size_t>(windows), 0.0);
      const std::int64_t w = windows, t = windows + 1, ch = channels;
      pulse = {};
      pulse.header.contract = kPulseBlockId;
      pulse.header.run_id = kRunId;
      pulse.header.receiver_id = 1;
      pulse.header.block_index = block_index;
      pulse.header.window_count = windows;
      pulse.header.tx_count = static_cast<std::int32_t>(t);

      TransmitSlice& tx = pulse.tx;
      tx.count = static_cast<std::int32_t>(t);
      tx.transmission_id = s.tensor(Device::host_pinned, DType::i64, {t});
      tx.transmitter_id = s.tensor(Device::host_pinned, DType::u32, {t});
      tx.kind = s.tensor(Device::host_pinned, DType::u8, {t});
      tx.TxTime = s.tensor(Device::host_pinned, DType::f64, {t});
      tx.TxPos = s.tensor(Device::host_pinned, DType::f64, {t, 3});
      tx.TxVel = s.tensor(Device::host_pinned, DType::f64, {t, 3});
      tx.TxAtt = s.tensor(Device::host_pinned, DType::f64, {t, 4});
      for (TensorView* view : {&tx.tx_config_id,
                               &tx.waveform_id,
                               &tx.beam_cmd_id,
                               &tx.tx_pattern_id,
                               &tx.tx_phase_ref_id})
        *view = s.tensor(Device::host_pinned, DType::u32, {t});
      tx.carrier_hz = s.tensor(Device::host_pinned, DType::f64, {t});
      tx.peak_power_w = s.tensor(Device::host_pinned, DType::f32, {t});

      Windows& win = pulse.windows;
      win.NominalTx = s.tensor(Device::host_pinned, DType::i64, {w});
      for (TensorView* view : {&win.RcvTime, &win.SC0, &win.SCSS})
        *view = s.tensor(Device::host_pinned, DType::f64, {w});
      win.RcvPos = s.tensor(Device::host_pinned, DType::f64, {w, 3});
      win.RcvVel = s.tensor(Device::host_pinned, DType::f64, {w, 3});
      win.RcvAtt = s.tensor(Device::host_pinned, DType::f64, {w, 4});
      win.RxBeamId = s.tensor(Device::host_pinned, DType::u32, {w});
      win.RxPhaseRefId = s.tensor(Device::host_pinned, DType::u32, {w});
      pulse.channels = s.tensor(Device::host_pinned,
                                DType::u8,
                                {ch, static_cast<std::int64_t>(sizeof(ChannelInfo))});
      pulse.pol_channels = s.tensor(Device::host_pinned,
                                    DType::u8,
                                    {1, static_cast<std::int64_t>(sizeof(PolChannelInfo))});

      PulseBlockDevice& dev = pulse.device;
      dev.anchor = s.tensor(Device::cuda, DType::f64, {3});
      dev.transmission_id = s.tensor(Device::cuda, DType::i64, {t});
      dev.tx_time = s.tensor(Device::cuda, DType::f64, {t});
      dev.carrier_hz = s.tensor(Device::cuda, DType::f64, {t});
      dev.tx_pos = s.tensor(Device::cuda, DType::f64, {t, 3});
      dev.tx_vel = s.tensor(Device::cuda, DType::f32, {t, 3});
      dev.tx_att = s.tensor(Device::cuda, DType::f32, {t, 4});
      for (TensorView* view :
           {&dev.waveform_id, &dev.beam_cmd_id, &dev.tx_pattern_id, &dev.tx_phase_ref_id})
        *view = s.tensor(Device::cuda, DType::u32, {t});
      dev.peak_power_w = s.tensor(Device::cuda, DType::f32, {t});
      dev.nominal_tx = s.tensor(Device::cuda, DType::i32, {w});
      for (TensorView* view : {&dev.rcv_time, &dev.sc0, &dev.scss})
        *view = s.tensor(Device::cuda, DType::f64, {w});
      dev.rcv_pos = s.tensor(Device::cuda, DType::f64, {w, 3});
      dev.rcv_vel = s.tensor(Device::cuda, DType::f32, {w, 3});
      dev.rcv_att = s.tensor(Device::cuda, DType::f32, {w, 4});
      dev.rx_phase_ref_id = s.tensor(Device::cuda, DType::u32, {w});
      if (channels > 1) dev.rx_phase_center = s.tensor(Device::cuda, DType::f32, {ch, w, 3});

      // Transmission and window times, host rows and device caches.
      auto* ids = static_cast<std::int64_t*>(tx.transmission_id.data);
      auto* tx_s = static_cast<double*>(tx.TxTime.data);
      auto* nominal = static_cast<std::int64_t*>(win.NominalTx.data);
      auto* receive_s = static_cast<double*>(win.RcvTime.data);
      ids[0] = 99 + 1000 * block_index;
      tx_s[0] = -1.0;
      for (int i = 0; i < windows; ++i) {
        const double receive = 0.001 * (static_cast<double>(block_index) * 1000 + i);
        ids[i + 1] = 100 + i + 1000 * block_index;
        tx_s[i + 1] = receive - since_tx_s[static_cast<std::size_t>(i)];
        nominal[i] = ids[i + 1];
        receive_s[i] = receive;
      }
      std::vector<double> tx_times(static_cast<std::size_t>(t)),
          receive_times(static_cast<std::size_t>(w));
      for (std::int64_t i = 0; i < t; ++i) tx_times[static_cast<std::size_t>(i)] = tx_s[i];
      for (std::int64_t i = 0; i < w; ++i)
        receive_times[static_cast<std::size_t>(i)] = receive_s[i];
      upload(dev.transmission_id, ids, static_cast<std::size_t>(t) * sizeof(std::int64_t));
      upload(dev.tx_time, tx_times.data(), tx_times.size() * sizeof(double));
      upload(dev.rcv_time, receive_times.data(), receive_times.size() * sizeof(double));
      rows.resize(static_cast<std::size_t>(w));
      for (int i = 0; i < windows; ++i) rows[static_cast<std::size_t>(i)] = i + 1;
      upload(dev.nominal_tx, rows.data(), rows.size() * sizeof(std::int32_t));

      input = s.tensor(Device::cuda, DType::c64, {ch, w, samples});
      output = s.tensor(Device::cuda, DType::c64, {ch, w, samples});
      signal = {};
      SignalBlockHeader& header = signal.header;
      header.contract = kSignalBlockId;
      header.block_index = static_cast<std::uint64_t>(block_index);
      header.receiver_id = 1;
      header.domain = domain;
      header.unit = SampleUnit::sqrt_w;
      header.dtype = DType::c64;
      header.window_order = WindowOrder::physical;
      if (domain == Domain::dechirped) {
        header.window_order = WindowOrder::fmcw_loop_major;
        header.chirps_per_loop = 1;
        header.loops = static_cast<std::uint32_t>(windows);
      }
      header.n_ch = channels;
      header.n_win = windows;
      header.n_samp = samples;
      header.axis0 = axis0;
      header.axis_step = axis_step;
      header.nesz_m2 = domain == Domain::fd_stepped ? 0.0 : std::nan("");
      header.cal_constant = 1;
      header.phase_sgn = -1;
      signal.data = input;
      ok(validate(pulse));
    }

    // Make window `w` receive-only (NominalTx -1): no transmission to pair with.
    void receive_only(int w) {
      static_cast<std::int64_t*>(pulse.windows.NominalTx.data)[w] = -1;
      rows[static_cast<std::size_t>(w)] = -1;
      upload(pulse.device.nominal_tx, rows.data(), rows.size() * sizeof(std::int32_t));
    }

    SignalBlock output_block() const {
      SignalBlock out{};
      out.data = output;
      return out;
    }

    void upload_input(const std::vector<cfloat>& values) {
      require(values.size() == count(), "upload size");
      upload(input, values.data(), values.size() * sizeof(cfloat));
    }

    std::vector<cfloat> download(const TensorView& view) const {
      std::vector<cfloat> values(count());
      cuda_ok(cudaMemcpy(values.data(),
                         view.data,
                         values.size() * sizeof(cfloat),
                         cudaMemcpyDeviceToHost));
      return values;
    }

    double sample_rate() const { return 1 / axis_step; }

   private:
    std::vector<std::int32_t> rows;  // nominal transmission row per window
  };

  inline ExecCtx context(cudaStream_t stream) {
    return {stream, 0, nullptr, TensorView{}, RngKey{0, 0}, nullptr};
  }

  inline Stream make_stream() {
    Stream stream;
    ok(Stream::create(0, stream));
    return stream;
  }

  // Apply a described, prepared effect to `values` (the block's [ch, win, sample] samples) into
  // the block's separate output (or in place), and return the output.
  inline std::vector<cfloat> apply(const IReceiverEffect& effect,
                                   Block& block,
                                   const std::vector<cfloat>& values,
                                   bool in_place = false) {
    const Stream stream = make_stream();
    block.upload_input(values);
    SignalBlock out = in_place ? block.signal : block.output_block();
    ok(effect.apply(block.pulse, block.signal, out, context(stream.handle())));
    ok(stream.synchronize());
    return block.download(in_place ? block.input : block.output);
  }
}  // namespace receiver_hw_test
