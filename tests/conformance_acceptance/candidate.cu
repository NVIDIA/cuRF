// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <mutex>
#include <new>

#include "public_fixture.hpp"

namespace acceptance {
  enum class Fault {
    none,
    allocation,
    capture,
    ownership,
    order,
    metadata,
    exact_type,
    arithmetic
  };
  struct Selection {
    const char* name;
    Fault fault;
  };
  constexpr Selection kSelections[]{{kStage, Fault::none},
                                    {"acceptance.allocate_during_execute", Fault::allocation},
                                    {"acceptance.refuse_capture", Fault::capture},
                                    {"acceptance.omit_ownership", Fault::ownership},
                                    {"acceptance.omit_ready", Fault::order},
                                    {"acceptance.wrong_metadata", Fault::metadata},
                                    {"acceptance.wrong_factory_type", Fault::exact_type},
                                    {"acceptance.wrong_arithmetic", Fault::arithmetic}};

  __global__ void affine(const c64* x, c64* y, std::int64_t n, float gain, float shift) {
    const auto i = static_cast<std::int64_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) y[i] = c64{gain * x[i].real() + shift, 0.0F};
  }
  __global__ void literal(c64* y, std::int64_t n) {
    const auto i = static_cast<std::int64_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) y[i] = c64{3.0F, 0.0F};
  }
  Status cuda_status(cudaError_t error) noexcept {
    return error == cudaSuccess ? success() : Status{StatusCode::cuda_error, "fixture CUDA error"};
  }

  struct SetupStreamOwner {
    std::mutex mutex;
    Stream stream;
    std::size_t stage_scopes = 0;
  };
  SetupStreamOwner* setup_stream_owner() noexcept {
    // One bounded control object and at most one owning CUDA Stream per pack.
    // Keep this owner through process exit unless the independent consumer can
    // prove that all src/simulator/runtime/counting-pool objects have already been destroyed.
    // An automatic DSO destructor would not provide that lifetime guarantee.
    static auto* owner = new (std::nothrow) SetupStreamOwner;
    return owner;
  }
  Status retire_setup_stream(void* state) noexcept {
    auto& owner = *static_cast<SetupStreamOwner*>(state);
    std::lock_guard lock(owner.mutex);
    if (owner.stage_scopes != 0)
      return {StatusCode::work_limit, "fixture stage setup scope remains live"};
    if (!owner.stream.valid()) return success();
    const auto completed = owner.stream.synchronize();
    if (!is_ok(completed)) return completed;  // Preserve the strong owner on failure.
    owner.stream.reset();
    return success();
  }
  Status retain_fixture(void*) noexcept { return success(); }
  void release_fixture(void*) noexcept {
    // The immutable registry control record has process lifetime. Registry and
    // subject release cannot prove retirement of a caller-owned allocator.
  }
  Status ready_fixture_output(void*, cudaStream_t) noexcept {
    // Harmless host callback for the deliberately incomplete output owner.
    return success();
  }

  class Gain final : public IWaveform {
   public:
    ModelInfo info() const noexcept override { return {kGain, kWaveformInterface, 1, 0, 0}; }
    Status prepare(const RunContext& run) noexcept override {
      if (prepared_ || run.device != 0)
        return {StatusCode::invalid_argument, "gain prepare count/device"};
      prepared_ = true;
      return success();
    }
    std::int32_t count() const noexcept override { return 3; }
    WaveformInfo describe(std::uint32_t) const noexcept override {
      return {WaveformKind::continuous, WaveformPhasePolicy::reset, 1, 0, 0};
    }
    Status form(std::uint32_t, WaveformForm&) const noexcept override {
      return {StatusCode::not_supported, "no form in arithmetic fixture"};
    }
    Status samples(std::uint32_t id,
                   double fs,
                   TensorView out,
                   const ExecCtx& exec) const noexcept override {
      if (!prepared_ || id != 0 || fs != 1 || out.dtype != DType::c64 || out.rank != 1 ||
          out.device != Device::cuda || exec.device != 0 || !exec.stream || !out.data)
        return {StatusCode::invalid_argument, "literal invocation contract"};
      literal<<<1, 32, 0, exec.stream>>>(static_cast<c64*>(out.data), out.shape[0]);
      return cuda_status(cudaGetLastError());
    }
    Status spectrum(std::uint32_t,
                    const TensorView&,
                    TensorView,
                    const ExecCtx&) const noexcept override {
      return {StatusCode::not_supported, "no spectrum in arithmetic fixture"};
    }
    Status phase(std::uint32_t,
                 const TensorView&,
                 TensorView,
                 const ExecCtx&) const noexcept override {
      return {StatusCode::not_supported, "no phase in arithmetic fixture"};
    }

   private:
    bool prepared_ = false;
  };

  class Stage final : public IStage {
   public:
    explicit Stage(const Selection& selection) noexcept : selection_(selection) {}
    ~Stage() override { cleanup(); }
    StageInfo info() const noexcept override {
      if (selection_.fault == Fault::exact_type)
        return stage_info("acceptance.unregistered_factory_type");
      auto value = stage_info(selection_.name);
      if (selection_.fault == Fault::metadata) value.model_count = 0;
      return value;
    }
    Status configure(const Params& params, const ModelBindings& bindings) noexcept override {
      if (configured_ || params.kind != ParamKind::object || bindings.count != 1)
        return {StatusCode::invalid_argument, "configure count/params/bindings"};
      gain_ = dynamic_cast<IWaveform*>(bindings.at(0));
      if (!gain_ || std::strcmp(gain_->info().type_name, kGain) != 0 || gain_->count() != 3)
        return {StatusCode::invalid_argument, "exact gain binding"};
      for (std::size_t i = 0; i < params.value.object.size; ++i) {
        const auto& entry = params.value.object.data[i];
        if (entry.name.size != 5 || std::memcmp(entry.name.data, "shift", 5) != 0 ||
            entry.value.kind != ParamKind::integer)
          return {StatusCode::invalid_argument, "normalized shift"};
        shift_ = static_cast<float>(entry.value.value.integer);
      }
      configured_ = true;
      return success();
    }
    Status prepare(const RunContext& run) noexcept override {
      if (!configured_ || prepared_ || run.device != 0 || !run.alloc)
        return {StatusCode::invalid_argument, "prepare count/device/allocator"};
      allocation_ = run.alloc;
      setup_owner_ = setup_stream_owner();
      if (!setup_owner_) return {StatusCode::out_of_memory, "fixture setup stream owner"};
      {
        std::lock_guard lock(setup_owner_->mutex);
        if (!setup_owner_->stream.valid()) {
          const auto status = Stream::create(run.device, setup_owner_->stream);
          if (!is_ok(status)) return status;
        }
        setup_stream_ = setup_owner_->stream;  // Strong local and process-owned references.
        ++setup_owner_->stage_scopes;
        setup_scope_ = true;
      }
      setup_ = allocation_->allocate(256, setup_stream_.handle());
      if (!setup_) return {StatusCode::out_of_memory, "one bounded setup allocation"};
      prepared_ = true;
      return success();
    }
    Status execute(BlockContext& block, const Inputs& inputs, Outputs& outputs) noexcept override {
      if (!prepared_ || !block.header || !block.exec.alloc || block.exec.device != 0 ||
          !block.stream() || !block.exec.limits || block.exec.workspace.shape[0] < 256)
        return {StatusCode::invalid_argument, "prepared execution context"};
      const auto context_status = validate(*block.header, kPulseBlockId);
      if (!is_ok(context_status)) return context_status;
      const auto* message = inputs.at(0);
      if (!message || message->bytes != sizeof(Record) || message->contract.id != kContract.id ||
          message->contract.major != kContract.major || message->contract.minor != kContract.minor)
        return {StatusCode::invalid_argument, "input record"};
      const auto& input = *static_cast<const Record*>(message->data);
      auto status = validate(input);
      if (!is_ok(status)) return status;
      const auto& x = input.data;
      if (x.dtype != DType::c64 || x.rank != 3 || x.shape[0] != 1 || x.shape[2] != 1 ||
          x.shape[1] != block.header->window_count || x.device != Device::cuda || !x.data ||
          input.header.block_index != static_cast<std::uint64_t>(block.header->block_index) ||
          input.header.receiver_id != block.header->receiver_id)
        return {StatusCode::invalid_argument, "input tensor"};
      const auto elements = x.shape[1];
      if (elements > block.exec.limits->max_paths ||
          static_cast<std::int64_t>(sizeof(c64)) * elements > block.exec.limits->max_bytes)
        return {StatusCode::work_limit, "bounded affine workload"};
      TensorView y{};
      status = block.output_tensor(0, 0, y);
      if (!is_ok(status)) return status;
      if (y.dtype != DType::c64 || y.rank != 3 || y.shape[0] != 1 || y.shape[1] != elements ||
          y.shape[2] != 1)
        return {StatusCode::invalid_argument, "output capacity"};
      cudaStreamCaptureStatus capture{};
      if (selection_.fault == Fault::capture) {
        status = cuda_status(cudaStreamIsCapturing(block.stream(), &capture));
        if (!is_ok(status)) return status;
        if (capture != cudaStreamCaptureStatusNone)
          return {StatusCode::not_supported, "intentional graph refusal"};
      }
      if (selection_.fault == Fault::allocation) {
        void* refused = block.exec.alloc->allocate(16, block.stream());
        if (refused) block.exec.alloc->deallocate(refused, 16, block.stream());
      }
      bool acquired = false;
      if (selection_.fault != Fault::ownership && message->owner.retain) {
        status = message->owner.retain(message->owner.state);
        if (!is_ok(status)) return status;
        acquired = true;
      }
      if (selection_.fault != Fault::ownership && selection_.fault != Fault::order &&
          message->owner.wait_ready) {
        status = message->owner.wait_ready(message->owner.state, block.stream());
        if (!is_ok(status)) {
          if (acquired && message->owner.release) message->owner.release(message->owner.state);
          return status;
        }
      }
      affine<<<1, 32, 0, block.stream()>>>(
          static_cast<const c64*>(x.data),
          static_cast<c64*>(y.data),
          elements,
          static_cast<float>(gain_->count()),
          shift_ + (selection_.fault == Fault::arithmetic ? 1.0F : 0.0F));
      status = cuda_status(cudaGetLastError());
      // The input fault only omits accounting. All GPU access is on the supplied stream;
      // kit-owned storage stays live. No freed pointer or invalid CUDA call is used.
      if (selection_.fault != Fault::ownership && message->owner.record_use) {
        const auto used = message->owner.record_use(message->owner.state, block.stream());
        if (is_ok(status)) status = used;
      }
      if (acquired && message->owner.release) message->owner.release(message->owner.state);
      if (!is_ok(status)) return status;
      output_ = signal_record(*block.header, y);
      status = validate(output_);
      if (!is_ok(status)) return status;
      if (selection_.fault == Fault::ownership) {
        // Preserve skipped input callbacks, then exercise invalid ownership
        // publication. The process-live control and prepared storage stay live.
        // The public publisher must grade this incomplete nonempty owner.
        const ContractOwner incomplete{setup_owner_,
                                       retain_fixture,
                                       release_fixture,
                                       ready_fixture_output,
                                       nullptr};
        return outputs.publish(0, kContract, &output_, sizeof(output_), incomplete);
      }
      return outputs.publish(0, kContract, &output_, sizeof(output_));
    }
    Status finish(const RunContext&) noexcept override {
      cleanup();
      prepared_ = false;
      return success();
    }

   private:
    void cleanup() noexcept {
      if (setup_ && allocation_) allocation_->deallocate(setup_, 256, setup_stream_.handle());
      setup_ = nullptr;
      if (setup_scope_) {
        static_cast<void>(setup_stream_.synchronize());  // Best-effort teardown wait.
        std::lock_guard lock(setup_owner_->mutex);
        --setup_owner_->stage_scopes;
        setup_scope_ = false;
      }
      setup_stream_.reset();  // setup_owner_ still owns the borrowed allocator stream.
    }
    Selection selection_;
    IWaveform* gain_ = nullptr;
    IAllocator* allocation_ = nullptr;
    void* setup_ = nullptr;
    SetupStreamOwner* setup_owner_ = nullptr;
    Stream setup_stream_;
    bool setup_scope_ = false;
    bool configured_ = false, prepared_ = false;
    float shift_ = 7;
    Record output_{};
  };
  __global__ void readiness_phase(const double* input, double* output, std::int64_t count) {
    const auto i = static_cast<std::int64_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) output[i] = 3.0 * input[i] + 7.0;
  }
  class ReadinessPhase final : public IWaveform {
   public:
    ModelInfo info() const noexcept override {
      return {kReadinessWaveform, kWaveformInterface, 1, 0, 0};
    }
    Status prepare(const RunContext& run) noexcept override {
      if (prepared_ || run.device != 0)
        return {StatusCode::invalid_argument, "phase prepare count/device"};
      prepared_ = true;
      return success();
    }
    std::int32_t count() const noexcept override { return 1; }
    WaveformInfo describe(std::uint32_t) const noexcept override {
      return {WaveformKind::continuous, WaveformPhasePolicy::continuous, 0, 0, 0};
    }
    Status form(std::uint32_t, WaveformForm&) const noexcept override {
      return {StatusCode::not_supported, "phase readiness fixture has no form"};
    }
    Status samples(std::uint32_t, double, TensorView, const ExecCtx&) const noexcept override {
      return {StatusCode::not_supported, "phase readiness fixture has no samples"};
    }
    Status spectrum(std::uint32_t,
                    const TensorView&,
                    TensorView,
                    const ExecCtx&) const noexcept override {
      return {StatusCode::not_supported, "phase readiness fixture has no spectrum"};
    }
    Status phase(std::uint32_t id,
                 const TensorView& times,
                 TensorView output,
                 const ExecCtx& exec) const noexcept override {
      if (!prepared_ || id != 0 || exec.device != 0 || !exec.stream || !exec.limits ||
          !times.data || !output.data || times.dtype != DType::f64 || output.dtype != DType::f64 ||
          times.device != Device::cuda || output.device != Device::cuda ||
          times.device_id != exec.device || output.device_id != exec.device || times.rank != 1 ||
          output.rank != 1 || (times.shape[0] != 2 && times.shape[0] != 4) ||
          output.shape[0] != times.shape[0])
        return {StatusCode::invalid_argument, "phase readiness invocation contract"};
      auto status = validate_dense_view(times);
      if (is_ok(status)) status = validate_dense_view(output);
      if (is_ok(status))
        status = check_work_limits(*exec.limits,
                                   0,
                                   0,
                                   times.shape[0] * static_cast<std::int64_t>(sizeof(double)));
      if (!is_ok(status)) return status;
      readiness_phase<<<1, 32, 0, exec.stream>>>(static_cast<const double*>(times.data),
                                                 static_cast<double*>(output.data),
                                                 times.shape[0]);
      return cuda_status(cudaGetLastError());
    }

   private:
    bool prepared_ = false;
  };
  Status create_gain(void*, const Params&, IModel*& out) noexcept {
    out = new (std::nothrow) Gain;
    return out ? success() : Status{StatusCode::out_of_memory, "gain factory"};
  }
  void destroy_gain(void*, IModel* model) noexcept { delete model; }
  Status create_stage(void* state, const Params&, IStage*& out) noexcept {
    out = new (std::nothrow) Stage(*static_cast<const Selection*>(state));
    return out ? success() : Status{StatusCode::out_of_memory, "stage factory"};
  }
  void destroy_stage(void*, IStage* stage) noexcept { delete stage; }
  Status create_readiness(void*, const Params&, IModel*& out) noexcept {
    out = new (std::nothrow) ReadinessPhase;
    return out ? success() : Status{StatusCode::out_of_memory, "phase readiness factory"};
  }
  void destroy_readiness(void*, IModel* model) noexcept { delete model; }
}  // namespace acceptance

extern "C" CURF_PLUGIN_ENTRY const struct curf_plugin_manifest* curf_plugin_manifest() {
  static const auto value = acceptance::manifest();
  return &value;
}
extern "C" CURF_PLUGIN_ENTRY int curf_plugin_register(curf_registry* registry,
                                                      const curf_host_info*) {
  using namespace acceptance;
  if (!registry) return 1;
  auto* setup_owner = setup_stream_owner();
  if (!setup_owner) return 1;
  static const FixtureRetirement retirement{setup_owner, retire_setup_stream};
  if (ACCEPTANCE_MODE == 0) {
    const ModelRegistration gain{{kGain, kWaveformInterface, 1, 0, 0},
                                 &kModelSchema,
                                 {nullptr, create_gain, destroy_gain},
                                 {}};
    if (!is_ok(registry->add_model(gain))) return 1;
  }
  if (ACCEPTANCE_MODE != 0) {
    const ModelRegistration readiness{{kReadinessWaveform, kWaveformInterface, 1, 0, 0},
                                      &kReadinessSchema,
                                      {nullptr, create_readiness, destroy_readiness},
                                      {}};
    if (!is_ok(registry->add_model(readiness))) return 1;
  }
  const std::size_t first = ACCEPTANCE_MODE == 0 ? 0 : 1;
  const std::size_t last = ACCEPTANCE_MODE == 0 ? 1 : sizeof(kSelections) / sizeof(kSelections[0]);
  for (std::size_t i = first; i < last; ++i) {
    if (ACCEPTANCE_MODE != 0 && kSelections[i].fault == Fault::order) continue;
    const StageRegistration registration{
        stage_info(kSelections[i].name),
        &kSchema,
        {const_cast<Selection*>(&kSelections[i]), create_stage, destroy_stage},
        {const_cast<FixtureRetirement*>(&retirement), retain_fixture, release_fixture}};
    if (!is_ok(registry->add_stage(registration))) return 1;
  }
  return 0;
}
