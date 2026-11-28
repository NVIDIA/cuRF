// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <new>
#include <thread>

#include "public_fixture.hpp"

namespace acceptance {
  namespace {
    using namespace std::chrono_literals;
    struct StreamGuard {
      cudaStream_t value = nullptr;
      ~StreamGuard() {
        if (value) {
          cudaStreamSynchronize(value);
          cudaStreamDestroy(value);
        }
      }
    };
    struct DrainGuard {
      cudaStream_t producer, execution;
      ~DrainGuard() {
        cudaStreamSynchronize(producer);
        cudaStreamSynchronize(execution);
      }
    };
    struct EventGuard {
      cudaEvent_t value = nullptr;
      ~EventGuard() {
        if (value) cudaEventDestroy(value);
      }
    };
    struct Delay {
      std::mutex mutex;
      std::condition_variable condition;
      bool opened = false;
      bool timed_out = false;
      std::chrono::steady_clock::time_point deadline;
      cudaStream_t producer = nullptr;
      ~Delay() {
        {
          std::lock_guard lock(mutex);
          opened = true;
        }
        condition.notify_all();
        if (producer) cudaStreamSynchronize(producer);
      }
    };
    void CUDART_CB delay_callback(void* pointer) {
      auto& state = *static_cast<Delay*>(pointer);
      std::unique_lock lock(state.mutex);
      if (!state.condition.wait_until(lock, state.deadline, [&state] { return state.opened; }))
        state.timed_out = true;
      // CUDA API calls are forbidden in this callback. It uses only host state.
    }
    struct InputOwner {
      std::int64_t references = 1, retains = 0, releases = 0, ready_calls = 0, use_calls = 0;
      cudaEvent_t ready = nullptr, used = nullptr;
      AllocationLease storage;
      bool capture_completed_input = false;
    };
    struct CaptureCompletedInputGuard {
      InputOwner& owner;
      explicit CaptureCompletedInputGuard(InputOwner& value) : owner(value) {
        owner.capture_completed_input = true;
      }
      ~CaptureCompletedInputGuard() { owner.capture_completed_input = false; }
    };
    Status owner_retain(void* pointer) noexcept {
      auto& owner = *static_cast<InputOwner*>(pointer);
      ++owner.references;
      ++owner.retains;
      return success();
    }
    void owner_release(void* pointer) noexcept {
      auto& owner = *static_cast<InputOwner*>(pointer);
      --owner.references;
      ++owner.releases;
      // The initial reference and AllocationLease remain live through final drain.
    }
    Status owner_ready(void* pointer, cudaStream_t stream) noexcept {
      auto& owner = *static_cast<InputOwner*>(pointer);
      ++owner.ready_calls;
      // Only the guarded capture route can use the proven-complete input.
      // Ordinary and delayed calls still wait on the actual producer event.
      if (owner.capture_completed_input) return success();
      return cudaStreamWaitEvent(stream, owner.ready, 0) == cudaSuccess
                 ? success()
                 : Status{StatusCode::cuda_error, "manual readiness"};
    }
    Status owner_use(void* pointer, cudaStream_t stream) noexcept {
      auto& owner = *static_cast<InputOwner*>(pointer);
      ++owner.use_calls;
      return cudaEventRecord(owner.used, stream) == cudaSuccess
                 ? success()
                 : Status{StatusCode::cuda_error, "manual use"};
    }
    struct OutputState {
      TensorView tensor{};
      Record published{};
      std::size_t calls = 0;
    };
    Status output_tensor(void* pointer,
                         std::size_t port,
                         std::size_t index,
                         TensorView& out) noexcept {
      if (port != 0 || index != 0) return {StatusCode::invalid_argument, "manual output index"};
      out = static_cast<OutputState*>(pointer)->tensor;
      return success();
    }
    Status publish(void* pointer,
                   std::size_t port,
                   ContractId contract,
                   const void* view,
                   std::size_t bytes,
                   const ContractOwner&) noexcept {
      if (port != 0 || contract.id != kContract.id || contract.major != 1 || !view ||
          bytes != sizeof(Record))
        return {StatusCode::invalid_argument, "manual publish metadata"};
      auto& state = *static_cast<OutputState*>(pointer);
      state.published = *static_cast<const Record*>(view);
      const auto valid = validate(state.published);
      if (!is_ok(valid)) return valid;
      ++state.calls;
      return success();
    }
    struct ModelGuard {
      ModelObject value{};
      ~ModelGuard() { destroy_model(value); }
    };
    struct StageGuard {
      StageObject value{};
      RunContext run{};
      bool needs_finish = false;
      ~StageGuard() {
        // A destructor cannot report a failure.
        if (needs_finish && value.object) static_cast<void>(value.object->finish(run));
        destroy_stage(value);
      }
    };
    struct FixtureRetirementGuard {
      const FixtureRetirement* control = nullptr;
      bool attempted = false;
      Status retire() noexcept {
        attempted = true;
        return control->after_runtime_retirement(control->state);
      }
      ~FixtureRetirementGuard() {
        // manual_runtime has unwound all src/simulator/runtime/pool objects; a destructor cannot
        // report.
        if (!attempted) static_cast<void>(retire());
      }
    };
    bool check(bool value, const char* message) {
      if (!value) std::fprintf(stderr, "FAIL: %s\n", message);
      return value;
    }
    bool exact_values(const c64* samples) {
      constexpr std::array<float, 4> expected{-2, 7, 13, 34};
      constexpr std::array<float, 4> zero{};
      std::array<float, 4> real{}, imaginary{};
      for (std::size_t i = 0; i < real.size(); ++i) {
        real[i] = samples[i].real();
        imaginary[i] = samples[i].imag();
      }
      return check(std::memcmp(real.data(), expected.data(), sizeof(expected)) == 0,
                   "manual independent literal output") &&
             check(std::memcmp(imaginary.data(), zero.data(), sizeof(zero)) == 0,
                   "manual exact positive-zero imaginary output");
    }
    bool exact_output(const OutputState& output) {
      std::array<c64, 4> actual{};
      return check(output.published.data.data == output.tensor.data,
                   "published exact prepared output tensor") &&
             check(cudaMemcpy(actual.data(),
                              output.tensor.data,
                              sizeof(actual),
                              cudaMemcpyDeviceToHost) == cudaSuccess,
                   "manual output copy") &&
             exact_values(actual.data());
    }
    class LiteralSource final : public IStage {
     public:
      StageInfo info() const noexcept override {
        return {"acceptance.manual_signal_source",
                nullptr,
                0,
                &kOutput,
                1,
                nullptr,
                0,
                0,
                {0, 0, 0, ScratchPolicy::per_slot}};
      }
      Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
      Status prepare(const RunContext&) noexcept override {
        auto status = MemoryPool::create({Device::host_pinned, -1, 4096}, pool_);
        if (!is_ok(status)) return status;
        constexpr std::array<std::int64_t, 3> shape{1, 4, 1};
        status = Tensor::allocate(pool_, DType::c64, shape, host_);
        if (!is_ok(status)) return status;
        constexpr std::array<float, 4> values{-3, 0, 2, 9};
        const std::array<c64, 4> encoded{c64{values[0], 0},
                                         c64{values[1], 0},
                                         c64{values[2], 0},
                                         c64{values[3], 0}};
        std::memcpy(host_.data(), encoded.data(), sizeof(encoded));
        return success();
      }
      Status execute(BlockContext& block, const Inputs&, Outputs& outputs) noexcept override {
        if (!block.header || block.header->window_count != 4)
          return {StatusCode::invalid_argument, "managed literal source header"};
        TensorView data{};
        auto status = block.output_tensor(0, 0, data);
        if (!is_ok(status)) return status;
        record_ = signal_record(*block.header, data);
        status = validate(record_);
        if (!is_ok(status)) return status;
        if (cudaMemcpyAsync(data.data,
                            host_.data(),
                            4 * sizeof(c64),
                            cudaMemcpyHostToDevice,
                            block.stream()) != cudaSuccess)
          return {StatusCode::cuda_error, "managed literal source upload"};
        status = host_.record_use(block.stream());
        if (!is_ok(status)) return status;
        return outputs.publish(0, kContract, &record_, sizeof(record_));
      }
      Status finish(const RunContext&) noexcept override {
        host_.reset();
        return pool_.drain();
      }

     private:
      MemoryPool pool_;
      Tensor host_;
      Record record_{};
    };
    Status create_literal_source(void*, const Params&, IStage*& out) noexcept {
      out = new (std::nothrow) LiteralSource;
      return out ? success() : Status{StatusCode::out_of_memory, "managed literal source factory"};
    }
    void destroy_literal_source(void*, IStage* stage) noexcept { delete stage; }
  }  // namespace

  bool manual_runtime(Registry& registry) {
    StreamGuard producer, execution;
    if (!check(
            cudaStreamCreateWithFlags(&producer.value, cudaStreamNonBlocking) == cudaSuccess &&
                cudaStreamCreateWithFlags(&execution.value, cudaStreamNonBlocking) == cudaSuccess,
            "manual streams"))
      return false;
    EventGuard ready, used;
    if (!check(cudaEventCreateWithFlags(&ready.value, cudaEventDisableTiming) == cudaSuccess &&
                   cudaEventCreateWithFlags(&used.value, cudaEventDisableTiming) == cudaSuccess,
               "manual owner events"))
      return false;
    MemoryPool device, pinned;
    Tensor input, output, host, workspace;
    AllocationLease input_view_lease, output_view_lease, workspace_view_lease;
    // Drain before tensor release. Keep raw streams alive until all pool and lease
    // destructors have completed their final stream-tail registration.
    DrainGuard drain{producer.value, execution.value};
    if (!check(is_ok(MemoryPool::create({Device::cuda, 0, 16384}, device)) &&
                   is_ok(MemoryPool::create({Device::host_pinned, -1, 4096}, pinned)),
               "manual tensor pools"))
      return false;
    constexpr std::array<std::int64_t, 3> shape{1, 4, 1};
    constexpr std::array<std::int64_t, 1> workspace_shape{512};
    Stream producer_stream, execution_stream;
    if (!check(is_ok(Stream::borrow(producer.value, 0, producer_stream)) &&
                   is_ok(Stream::borrow(execution.value, 0, execution_stream)),
               "manual borrowed public streams"))
      return false;
    if (!check(is_ok(Tensor::allocate(device, DType::c64, shape, producer_stream, input)) &&
                   is_ok(Tensor::allocate(device, DType::c64, shape, execution_stream, output)) &&
                   is_ok(Tensor::allocate(pinned, DType::c64, shape, host)) &&
                   is_ok(Tensor::allocate(device,
                                          DType::u8,
                                          workspace_shape,
                                          execution_stream,
                                          workspace)),
               "manual prepared tensors"))
      return false;
    Record record = signal_record(19, 0, 4);
    OutputState out{};
    TensorView workspace_view{};
    if (!check(is_ok(input.dense_view(record.data, input_view_lease)) &&
                   is_ok(output.dense_view(out.tensor, output_view_lease)) &&
                   is_ok(workspace.dense_view(workspace_view, workspace_view_lease)),
               "manual tensor views and leases"))
      return false;
    if (!check(is_ok(validate(record)), "manual actual input SignalBlock validation")) return false;
    constexpr std::array<float, 4> values{-3, 0, 2, 9};
    const std::array<c64, 4> encoded_values{c64{values[0], 0},
                                            c64{values[1], 0},
                                            c64{values[2], 0},
                                            c64{values[3], 0}};
    std::memcpy(host.data(), encoded_values.data(), sizeof(encoded_values));
    if (!check(cudaMemcpyAsync(input.data(),
                               host.data(),
                               sizeof(encoded_values),
                               cudaMemcpyHostToDevice,
                               producer.value) == cudaSuccess &&
                   cudaEventRecord(ready.value, producer.value) == cudaSuccess &&
                   cudaStreamSynchronize(producer.value) == cudaSuccess,
               "manual warm input"))
      return false;
    testing::CountingAllocator counter;
    if (!check(is_ok(counter.prepare(0, 1024)), "manual bounded allocator")) return false;
    RunContext run{17, 0, &counter, nullptr, nullptr};
    ModelGuard model;
    StageGuard stage;
    stage.run = run;
    if (!check(is_ok(registry.create_model(kGain, kEmpty, model.value)) &&
                   is_ok(registry.create_stage(kStage, kEmpty, stage.value)),
               "manual exact factory creation"))
      return false;
    const ModelBinding binding{0, model.value.object};
    const ModelBindings bindings{&binding, 1};
    if (!check(std::strcmp(stage.value.object->info().type_name, kStage) == 0 &&
                   (stage.value.object->info().capabilities & kGraphCapturable),
               "manual exact type/capture metadata") ||
        !check(is_ok(model.value.object->prepare(run)) &&
                   is_ok(stage.value.object->configure(kEmpty, bindings)),
               "manual model preparation and binding"))
      return false;
    stage.needs_finish = true;
    if (!check(is_ok(stage.value.object->prepare(run)), "manual stage preparation")) return false;
    counter.seal();
    InputOwner owner;
    owner.ready = ready.value;
    owner.used = used.value;
    owner.storage = input.lease();
    const MessageView message{kContract,
                              &record,
                              sizeof(record),
                              {&owner, owner_retain, owner_release, owner_ready, owner_use}};
    const Inputs inputs{&message, 1};
    Outputs outputs{&out, publish};
    BlockHeader header{};
    header.contract = kPulseBlockId;
    header.run_id = 17;
    header.scenario_id = 23;
    header.block_index = 19;
    header.window_begin = 71;
    header.window_count = header.tx_count = 4;
    const WorkLimits limits{64, 64, 4096};
    BlockContext block{&header,
                       {execution.value, 0, &counter, workspace_view, {17, 29}, &limits},
                       {},
                       &out,
                       output_tensor};
    if (!check(is_ok(stage.value.object->execute(block, inputs, outputs)), "manual warm execute") ||
        !check(cudaStreamSynchronize(execution.value) == cudaSuccess, "manual warm completion") ||
        !exact_output(out))
      return false;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    if (!check(cudaStreamSynchronize(producer.value) == cudaSuccess &&
                   cudaEventQuery(ready.value) == cudaSuccess,
               "manual completed capture input proof"))
      return false;
    Status captured = success();
    cudaError_t ended = cudaSuccess;
    {
      CaptureCompletedInputGuard completed_input(owner);
      if (!check(
              cudaStreamBeginCapture(execution.value, cudaStreamCaptureModeGlobal) == cudaSuccess,
              "manual capture start"))
        return false;
      captured = stage.value.object->execute(block, inputs, outputs);
      ended = cudaStreamEndCapture(execution.value, &graph);
    }
    if (!is_ok(captured) || ended != cudaSuccess || !graph)
      std::fprintf(stderr,
                   "manual capture diagnostics: execute_status=%s execute_reason=%s end_code=%d "
                   "end_name=%s graph_present=%d\n",
                   testing::status_name(captured.code),
                   captured.message ? captured.message : "",
                   static_cast<int>(ended),
                   cudaGetErrorName(ended),
                   graph != nullptr);
    bool captured_ok =
        check(is_ok(captured) && ended == cudaSuccess && graph, "manual direct capture");
    if (captured_ok)
      captured_ok = check(cudaGraphInstantiate(&executable, graph, 0) == cudaSuccess,
                          "manual graph instantiate");
    if (captured_ok) {
      captured_ok =
          check(cudaMemsetAsync(output.data(), 0xCD, sizeof(encoded_values), execution.value) ==
                        cudaSuccess &&
                    cudaGraphLaunch(executable, execution.value) == cudaSuccess &&
                    cudaStreamSynchronize(execution.value) == cudaSuccess,
                "manual reset output and graph replay") &&
          exact_output(out);
    }
    if (executable) cudaGraphExecDestroy(executable);
    if (graph) cudaGraphDestroy(graph);
    if (!captured_ok) return false;

    // Reset input, then hold a producer callback before the actual upload. The
    // callback has a deadline. All storage and callback state live through drain.
    if (!check(cudaMemsetAsync(input.data(), 0, sizeof(encoded_values), producer.value) ==
                       cudaSuccess &&
                   cudaStreamSynchronize(producer.value) == cudaSuccess,
               "manual input reset"))
      return false;
    Delay delay;
    delay.producer = producer.value;
    delay.deadline = std::chrono::steady_clock::now() + 500ms;
    if (!check(cudaLaunchHostFunc(producer.value, delay_callback, &delay) == cudaSuccess &&
                   cudaMemcpyAsync(input.data(),
                                   host.data(),
                                   sizeof(encoded_values),
                                   cudaMemcpyHostToDevice,
                                   producer.value) == cudaSuccess &&
                   cudaEventRecord(ready.value, producer.value) == cudaSuccess,
               "manual delayed producer")) {
      cudaStreamSynchronize(producer.value);
      return false;
    }
    std::thread release([&delay] {
      std::this_thread::sleep_for(20ms);
      {
        std::lock_guard lock(delay.mutex);
        delay.opened = true;
      }
      delay.condition.notify_all();
    });
    const auto delayed = stage.value.object->execute(block, inputs, outputs);
    const auto completed = cudaStreamSynchronize(execution.value);
    release.join();
    const auto producer_completed = cudaStreamSynchronize(producer.value);
    const bool delayed_ok = check(is_ok(delayed) && completed == cudaSuccess &&
                                      producer_completed == cudaSuccess && !delay.timed_out,
                                  "manual bounded delayed readiness") &&
                            exact_output(out);
    const auto counts = counter.counts();
    const bool counts_ok =
        check(owner.references == 1 && owner.retains == 3 && owner.releases == 3 &&
                  owner.ready_calls == 3 && owner.use_calls == 3,
              "manual raw owner callback counts") &&
        check(out.calls == 3, "manual published output counts") &&
        check(counts.setup_allocations == 1 && counts.execution_attempts == 0,
              "manual supplied IAllocator counts");
    const auto finished = stage.value.object->finish(run);
    stage.needs_finish = false;
    const bool drained =
        check(is_ok(finished) && is_ok(counter.drain()), "manual finish and allocator drain");
    // Owner.storage and all Tensor/AllocationLease handles still exist here. No
    // owner storage is released before either stream or the captured replay ends.
    return delayed_ok && counts_ok && drained;
  }

  bool managed_runtime(Registry& registry) {
    // The external consumer stream outlives the destination pool, the complete
    // executor state, and every final OutputLease/AllocationLease release.
    Stream consumer;
    if (!check(is_ok(Stream::create(0, consumer)), "managed consumer stream")) return false;
    MemoryPool pinned;
    Tensor copied;
    constexpr std::array<std::int64_t, 3> shape{1, 4, 1};
    if (!check(is_ok(MemoryPool::create({Device::host_pinned, -1, 4096}, pinned)) &&
                   is_ok(Tensor::allocate(pinned, DType::c64, shape, copied)),
               "managed prepared copy destination"))
      return false;
    testing::CountingAllocator counter;
    if (!check(is_ok(counter.prepare(0, 4096)), "managed counting allocator")) return false;
    RunContext run{17, 0, &counter, nullptr, nullptr};
    OutputLease retained;
    Delay delay;
    delay.producer = consumer.handle();
    {
      ModelGuard gain;
      StageGuard affine_stage, source;
      if (!check(is_ok(registry.create_model(kGain, kEmpty, gain.value)) &&
                     is_ok(registry.create_stage(kStage, kEmpty, affine_stage.value)) &&
                     is_ok(create_literal_source(nullptr, kEmpty, source.value.object)),
                 "managed exact factory objects"))
        return false;
      source.value.factory = {nullptr, create_literal_source, destroy_literal_source};
      constexpr TensorSpec spec{DType::c64, Device::cuda, 3, {1, 4, 1}};
      const OutputCapacity capacity{sizeof(Record), &spec, 1};
      Pipeline pipeline;
      std::size_t source_index = 0, affine_index = 0;
      const NodeDefinition source_node{&source.value, &kEmpty, nullptr, 0, 0, &capacity, 1};
      const ModelAttachment attachment{0, &gain.value};
      const NodeDefinition
          affine_node{&affine_stage.value, &kEmpty, &attachment, 1, 0, &capacity, 1};
      if (!check(is_ok(pipeline.add(source_node, source_index)) &&
                     is_ok(pipeline.add(affine_node, affine_index)) &&
                     is_ok(pipeline.connect(source_index, 0, affine_index, 0)) &&
                     is_ok(pipeline.seal()),
                 "managed literal pipeline"))
        return false;
      OneSlotExecutor executor;
      ExecutorOptions options{};
      options.device = 0;
      options.stream_capacity = 1;
      options.device_budget_bytes = 16384;
      options.pinned_budget_bytes = 4096;
      options.host_budget_bytes = 4096;
      options.external_streams = &consumer;
      options.external_stream_count = 1;
      options.limits = {64, 64, 4096};
      options.rng = {17, 29};
      if (!check(is_ok(executor.prepare(pipeline, run, options)), "managed executor prepare"))
        return false;
      counter.seal();
      BlockHeader header{};
      header.contract = kPulseBlockId;
      header.run_id = 17;
      header.scenario_id = 23;
      header.receiver_id = 5;
      header.block_index = 19;
      header.window_begin = 71;
      header.window_count = header.tx_count = 4;
      header.epoch = {1000000007};
      auto step = executor.step(header);
      const auto deadline = std::chrono::steady_clock::now() + 3000ms;
      while ((step.state == StepState::accepted || step.state == StepState::in_flight) &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
        step = executor.poll();
      }
      if (!check(step.state == StepState::completed && is_ok(step.status),
                 "managed block completion") ||
          !check(is_ok(executor.output(affine_index, 0, retained)), "managed output retention"))
        return false;
      const auto message = retained.view();
      if (!check(message.contract.id == kSignalBlockId.id && message.bytes == sizeof(Record) &&
                     message.data,
                 "managed retained SignalBlock message"))
        return false;
      const auto& signal = *static_cast<const Record*>(message.data);
      if (!check(is_ok(validate(signal)), "managed actual retained SignalBlock validation"))
        return false;
      auto next = header;
      ++next.block_index;
      const auto pressure = executor.step(next);
      if (!check(pressure.state == StepState::back_pressure &&
                     pressure.pressure == Pressure::retained_output,
                 "managed retained output pressure") ||
          !check(executor.drain().code == StatusCode::work_limit,
                 "managed drain with retained output"))
        return false;
      // Drain can wait for declared external work. Queue the blocked copy only
      // after these lexical objects end; the lease retains prepared storage.
    }
    const auto message = retained.view();
    if (!check(retained.valid() && message.data && message.bytes == sizeof(Record),
               "managed lease after executor destruction") ||
        !check(is_ok(validate(*static_cast<const Record*>(message.data))),
               "managed signal after executor destruction"))
      return false;
    const auto& signal = *static_cast<const Record*>(message.data);
    if (!check(is_ok(retained.wait_ready(consumer)) && is_ok(retained.record_use(consumer)),
               "managed consumer readiness and use"))
      return false;
    delay.deadline = std::chrono::steady_clock::now() + 500ms;
    if (!check(cudaLaunchHostFunc(consumer.handle(), delay_callback, &delay) == cudaSuccess &&
                   cudaMemcpyAsync(copied.data(),
                                   signal.data.data,
                                   4 * sizeof(c64),
                                   cudaMemcpyDeviceToHost,
                                   consumer.handle()) == cudaSuccess &&
                   is_ok(copied.record_use(consumer)),
               "managed bounded delayed copy") ||
        !check(cudaStreamQuery(consumer.handle()) == cudaErrorNotReady,
               "managed delayed copy remains pending"))
      return false;
    std::this_thread::sleep_for(20ms);
    {
      std::lock_guard lock(delay.mutex);
      delay.opened = true;
    }
    delay.condition.notify_all();
    if (!check(is_ok(consumer.synchronize()) && !delay.timed_out,
               "managed delayed copy completion") ||
        !exact_values(static_cast<const c64*>(copied.data())))
      return false;
    retained.reset();
    return check(is_ok(counter.drain()), "managed final counting-pool drain");
  }

  bool manual(const char* candidate) {
    Registry registry;
    PluginLoader loader(registry);
    PluginError error{};
    if (!check(is_ok(loader.load({candidate}, error)), "manual candidate load")) return false;
    RegisteredType entry{};
    if (!check(is_ok(registry.find(kStage, entry)) && entry.stage && entry.stage->owner.state,
               "manual fixture retirement control"))
      return false;
    const auto* control = static_cast<const FixtureRetirement*>(entry.stage->owner.state);
    if (!check(control->state && control->after_runtime_retirement,
               "manual fixture retirement callback"))
      return false;
    FixtureRetirementGuard retirement{control};
    // This complete scope owns the stage, CountingAllocator, tensors and pools.
    // It is destroyed before retirement on normal return, failure or exception.
    const bool passed = manual_runtime(registry);
    const bool managed = passed && managed_runtime(registry);
    const auto retired = retirement.retire();
    return check(is_ok(retired), "manual fixture setup stream retirement") && passed && managed;
  }
}  // namespace acceptance
