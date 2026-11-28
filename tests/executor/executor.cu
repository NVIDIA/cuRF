// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstring>
#include <future>
#include <string>

#include "support.hpp"

using namespace curf;
namespace {
  __global__ void fill(c64* output, int count, float value) {
    int i = static_cast<int>(threadIdx.x);
    if (i < count) output[i] = c64(value, -value);
  }
  __global__ void multiply(const c64* input, c64* output, int count, float factor) {
    int i = static_cast<int>(threadIdx.x);
    if (i < count) output[i] = input[i] * factor;
  }
  constexpr PortInfo kSignalPort{"signal", kSignalBlockId, false, {}};
  constexpr PortInfo kOptionalPort{"optional", kSignalBlockId, true, {}};
  constexpr TensorSpec kSignalSpec{DType::c64, Device::cuda, 3, {1, 1, 4}};
  constexpr OutputCapacity kSignalCapacity{sizeof(SignalBlock), &kSignalSpec, 1};
  constexpr Params kParams{ParamKind::null, {}};
  void warm_gpu_paths() {
    Stream stream;
    test::ok(Stream::create(0, stream));
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::cuda, 0, 512}, pool));
    Tensor input, output;
    test::ok(Tensor::allocate(pool, DType::c64, std::array<std::int64_t, 1>{4}, stream, input));
    test::ok(Tensor::allocate(pool, DType::c64, std::array<std::int64_t, 1>{4}, stream, output));
    // Load the exact kernels before a CUDA callback holds a stream. CUDA's
    // first-use module setup can wait and must not be inside the gate test.
    fill<<<1, 4, 0, stream.handle()>>>(static_cast<c64*>(input.data()), 4, 2);
    test::cuda_ok(cudaGetLastError());
    multiply<<<1, 4, 0, stream.handle()>>>(static_cast<const c64*>(input.data()),
                                           static_cast<c64*>(output.data()),
                                           4,
                                           3);
    test::cuda_ok(cudaGetLastError());
    test::ok(stream.synchronize());
    test::warm_callback(stream);
    test::warm_default_callback();
  }
  class Base : public IStage {
   public:
    int prepared = 0, finished = 0;
    Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
    Status prepare(const RunContext&) noexcept override {
      ++prepared;
      return success();
    }
    Status finish(const RunContext&) noexcept override {
      ++finished;
      return success();
    }
  };
  class Producer : public Base {
   public:
    test::Gate* gate = nullptr;
    test::Owner* owner = nullptr;
    bool fail_after_enqueue = false;
    bool retry_publication = false;
    // Leave the output unpublished on even block indices.
    bool odd_blocks_only = false;
    Status retry_status = success();
    int active_samples = 4;
    StageInfo info() const noexcept override {
      return {"test.producer", nullptr, 0, &kSignalPort, 1, nullptr, 0, 0, {}};
    }
    Status execute(BlockContext& context, const Inputs&, Outputs& outputs) noexcept override {
      if (odd_blocks_only && context.header->block_index % 2 == 0) return success();
      TensorView target{};
      auto status = context.output_tensor(0, 0, target);
      if (!is_ok(status)) return status;
      target.shape[2] = active_samples;
      if (gate) {
        status = gate->arm(context.stream());
        if (!is_ok(status)) return status;
      }
      if (active_samples) {
        fill<<<1, 4, 0, context.stream()>>>(static_cast<c64*>(target.data), active_samples, 2);
        status = cuda_status(cudaGetLastError());
        if (!is_ok(status)) return status;
      }
      if (fail_after_enqueue) return failure(StatusCode::io_error, "injected error after enqueue");
      auto block = test::signal(target, context.header->block_index);
      status = outputs.publish(0,
                               kSignalBlockId,
                               &block,
                               sizeof(block),
                               owner ? owner->handle() : ContractOwner{});
      if (!is_ok(status) && retry_publication)
        retry_status = outputs.publish(0,
                                       kSignalBlockId,
                                       &block,
                                       sizeof(block),
                                       owner ? owner->handle() : ContractOwner{});
      return status;
    }
  };
  class Consumer : public Base {
   public:
    bool optional = false;
    std::atomic<int> calls{0}, absent{0};
    StageInfo info() const noexcept override {
      return {"test.consumer",
              optional ? &kOptionalPort : &kSignalPort,
              1,
              &kSignalPort,
              1,
              nullptr,
              0,
              0,
              {}};
    }
    Status execute(BlockContext& context,
                   const Inputs& inputs,
                   Outputs& outputs) noexcept override {
      ++calls;
      if (!inputs.at(0)) {
        ++absent;
        return optional ? success() : failure(StatusCode::invalid_argument, "missing signal");
      }
      const auto& input = *static_cast<const SignalBlock*>(inputs.at(0)->data);
      TensorView target{};
      auto status = context.output_tensor(0, 0, target);
      if (!is_ok(status)) return status;
      target.shape[2] = input.header.n_samp;
      if (input.header.n_samp) {
        multiply<<<1, 4, 0, context.stream()>>>(static_cast<const c64*>(input.data.data),
                                                static_cast<c64*>(target.data),
                                                input.header.n_samp,
                                                3);
        status = cuda_status(cudaGetLastError());
        if (!is_ok(status)) return status;
      }
      auto block = test::signal(target, context.header->block_index);
      return outputs.publish(0, kSignalBlockId, &block, sizeof(block));
    }
  };
  class Empty : public Base {
   public:
    std::atomic<int> calls{0};
    StageInfo info() const noexcept override {
      return {"test.empty", nullptr, 0, nullptr, 0, nullptr, 0, 0, {}};
    }
    Status execute(BlockContext&, const Inputs& inputs, Outputs&) noexcept override {
      if (inputs.at(0)) return failure(StatusCode::internal, "empty stage received an input");
      ++calls;
      return success();
    }
  };
  class ModelFixture final : public IModel {
   public:
    std::uint16_t minor = 0;
    std::uint32_t capabilities = 2;
    ModelInfo info() const noexcept override {
      return {"test.model", "IModel", 1, minor, capabilities};
    }
    Status prepare(const RunContext&) noexcept override { return success(); }
  };
  class BoundStage final : public Empty {
   public:
    StageInfo info() const noexcept override {
      static constexpr ModelSlotInfo slot{"model", "IModel", 1, 1, 2};
      return {"test.bound", nullptr, 0, nullptr, 0, &slot, 1, 0, {}};
    }
  };
  void model_validation() {
    Pipeline pipeline;
    auto stage = test::stage(new BoundStage);
    auto* object = new ModelFixture;
    ModelObject model{object, {nullptr, nullptr, [](void*, IModel* p) noexcept { delete p; }}, {}};
    auto cleanup = test::on_exit([&] {
      destroy_stage(stage);
      destroy_model(model);
    });
    ModelAttachment binding{0, &model, nullptr};
    std::size_t index = 0;
    NodeDefinition def{&stage, &kParams, &binding, 1};
    test::require(!is_ok(pipeline.add(def, index)) && stage.object && model.object,
                  "model version mismatch changed transferred handles");
    object->minor = 1;
    object->capabilities = 0;
    test::require(!is_ok(pipeline.add(def, index)), "missing model capability was accepted");
    object->capabilities = 2;
    auto* shared = model.object;
    test::ok(pipeline.add(def, index));
    auto alias_stage = test::stage(new BoundStage);
    auto alias_cleanup = test::on_exit([&] { destroy_stage(alias_stage); });
    ModelAttachment alias{0, nullptr, shared};
    test::ok(pipeline.add({&alias_stage, &kParams, &alias, 1}, index));
    test::ok(pipeline.seal());
  }
  void same_node_model_alias() {
    struct Counts {
      int prepared = 0, destroyed = 0, configured = 0;
    } counts;
    class SharedModel final : public IModel {
     public:
      explicit SharedModel(Counts& c) : counts(c) {}
      ~SharedModel() override { ++counts.destroyed; }
      ModelInfo info() const noexcept override { return {"test.shared", "IModel", 1, 1, 2}; }
      Status prepare(const RunContext&) noexcept override {
        ++counts.prepared;
        return success();
      }
      Counts& counts;
    };
    class TwoSlots final : public Empty {
     public:
      explicit TwoSlots(Counts& c) : counts(c) {}
      StageInfo info() const noexcept override {
        static constexpr ModelSlotInfo slots[] = {{"a", "IModel", 1, 1, 2},
                                                  {"b", "IModel", 1, 1, 2}};
        return {"test.two_slots", nullptr, 0, nullptr, 0, slots, 2, kHostStage, {}};
      }
      Status configure(const Params&, const ModelBindings& models) noexcept override {
        if (models.count != 2 || !models.data || models.data[0].model != models.data[1].model)
          return failure(StatusCode::internal, "same-node alias identity changed");
        ++counts.configured;
        return success();
      }
      Counts& counts;
    };
    {
      Pipeline pipeline;
      auto stage = test::stage(new TwoSlots(counts));
      ModelObject model{new SharedModel(counts),
                        {nullptr, nullptr, [](void*, IModel* p) noexcept { delete p; }},
                        {}};
      auto cleanup = test::on_exit([&] {
        destroy_stage(stage);
        destroy_model(model);
      });
      auto* identity = model.object;
      ModelAttachment bindings[] = {{0, nullptr, identity}, {1, &model, nullptr}};
      std::size_t index = 999;
      test::require(!is_ok(pipeline.add({&stage, &kParams, bindings, 2}, index)) && stage.object &&
                        model.object == identity && index == 999,
                    "forward same-node alias accepted or failure transferred handles");
      bindings[0] = {0, &model, nullptr};
      bindings[1] = {1, &model, nullptr};
      test::require(!is_ok(pipeline.add({&stage, &kParams, bindings, 2}, index)) && model.object,
                    "duplicate same-node transfer accepted");
      bindings[1] = {1, nullptr, identity};
      HostCopySpec bad_copy{};
      test::require(
          !is_ok(
              pipeline.add({&stage, &kParams, bindings, 2, 0, nullptr, 0, &bad_copy, 1}, index)) &&
              stage.object && model.object == identity && index == 999,
          "later node validation failure transferred same-node model");
      test::ok(pipeline.add({&stage, &kParams, bindings, 2}, index));
      test::require(!stage.object && !model.object, "successful transfer kept caller handles");
      test::ok(pipeline.seal());
      OneSlotExecutor executor;
      test::ok(executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(1)));
      test::require(counts.prepared == 1 && counts.configured == 1,
                    "same-node alias prepared twice or configure failed");
      test::ok(executor.drain());
    }
    test::require(counts.destroyed == 1, "same-node alias destroyed model more than once");
  }
  // A stage sees every declared slot index; an unbound optional slot is null
  // and an unbound required slot is rejected before any handle transfers.
  void optional_model_slots() {
    struct Seen {
      int configured = 0;
      IModel* required = nullptr;
      IModel* optional = nullptr;
    };
    class OptionalSlot final : public Empty {
     public:
      explicit OptionalSlot(Seen& seen) : seen_(seen) {}
      StageInfo info() const noexcept override {
        static constexpr ModelSlotInfo slots[] = {{"required", "IModel", 1, 1, 2},
                                                  {"extra", "IModel", 1, 1, 2, true}};
        return {"test.optional_slot", nullptr, 0, nullptr, 0, slots, 2, kHostStage, {}};
      }
      Status configure(const Params&, const ModelBindings& models) noexcept override {
        ++seen_.configured;
        seen_.required = models.at(0);
        seen_.optional = models.at(1);
        return success();
      }

     private:
      Seen& seen_;
    };
    const auto model_object = [] {
      return ModelObject{new ModelFixture,
                         {nullptr, nullptr, [](void*, IModel* p) noexcept { delete p; }},
                         {}};
    };

    for (const bool bind_optional : {false, true}) {
      Seen seen;
      Pipeline pipeline;
      StageObject stage = test::stage(new OptionalSlot(seen));
      ModelObject model = model_object();
      auto cleanup = test::on_exit([&] {
        destroy_stage(stage);
        destroy_model(model);
      });
      static_cast<ModelFixture*>(model.object)->minor = 1;
      IModel* identity = model.object;
      const ModelAttachment bindings[] = {{0, &model, nullptr}, {1, nullptr, identity}};
      std::size_t index = 0;
      test::ok(pipeline.add({&stage, &kParams, bindings, bind_optional ? 2u : 1u}, index));
      test::ok(pipeline.seal());
      OneSlotExecutor executor;
      test::ok(executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(1)));
      test::require(seen.configured == 1 && seen.required == identity &&
                        seen.optional == (bind_optional ? identity : nullptr),
                    "optional model slot did not reach the stage at its declared index");
      test::ok(executor.drain());
    }

    Seen seen;
    Pipeline pipeline;
    StageObject stage = test::stage(new OptionalSlot(seen));
    ModelObject model = model_object();
    auto cleanup = test::on_exit([&] {
      destroy_stage(stage);
      destroy_model(model);
    });
    static_cast<ModelFixture*>(model.object)->minor = 1;
    const ModelAttachment optional_only{1, &model, nullptr};
    std::size_t index = 999;
    test::require(!is_ok(pipeline.add({&stage, &kParams, &optional_only, 1}, index)) &&
                      stage.object && model.object && index == 999,
                  "unbound required model slot was accepted or transferred handles");
  }

  std::size_t add(Pipeline& pipeline,
                  IStage* object,
                  std::size_t stream,
                  const OutputCapacity* capacities,
                  std::size_t count,
                  const HostCopySpec* copies = nullptr,
                  std::size_t copy_count = 0) {
    auto handle = test::stage(object);
    std::size_t index = 0;
    auto status =
        pipeline.add({&handle, &kParams, nullptr, 0, stream, capacities, count, copies, copy_count},
                     index);
    if (!is_ok(status)) destroy_stage(handle);
    test::ok(status);
    return index;
  }
  void graph_validation() {
    Pipeline pipeline;
    auto producer = add(pipeline, new Producer, 0, &kSignalCapacity, 1);
    auto consumer = add(pipeline, new Consumer, 1, &kSignalCapacity, 1);
    test::require(!is_ok(pipeline.seal()), "missing required input was accepted");
    test::require(!is_ok(pipeline.connect(producer, 2, consumer, 0)), "invalid port was accepted");
    test::ok(pipeline.connect(producer, 0, consumer, 0));
    test::require(!is_ok(pipeline.connect(producer, 0, consumer, 0)),
                  "duplicate input was accepted");
    test::ok(pipeline.seal());
    test::require(!is_ok(pipeline.connect(producer, 0, consumer, 0)),
                  "sealed pipeline was mutated");
    Pipeline cycle;
    auto a = add(cycle, new Consumer, 0, &kSignalCapacity, 1);
    auto b = add(cycle, new Consumer, 0, &kSignalCapacity, 1);
    test::ok(cycle.connect(a, 0, b, 0));
    test::ok(cycle.connect(b, 0, a, 0));
    test::require(!is_ok(cycle.seal()), "cycle was accepted");
    Pipeline optional;
    auto* stage = new Consumer;
    stage->optional = true;
    add(optional, stage, 0, &kSignalCapacity, 1);
    test::ok(optional.seal());
    ModelBindings malformed{nullptr, 1};
    Inputs broken{nullptr, 1};
    test::require(!malformed.at(0) && !broken.at(0),
                  "malformed pointer/count view was dereferenced");
  }
  void fanout_retention_and_subviews() {
    test::Gate producer_gate, consumer_gate;
    test::Owner owner;
    Stream external;
    test::ok(Stream::create(0, external));
    MemoryPool pinned;
    test::ok(MemoryPool::create({Device::host_pinned, -1, 256}, pinned));
    Tensor received;
    test::ok(
        Tensor::allocate(pinned, DType::c64, std::array<std::int64_t, 1>{4}, external, received));
    Pipeline pipeline;
    auto* source = new Producer;
    source->gate = &producer_gate;
    source->owner = &owner;
    auto p = add(pipeline, source, 0, &kSignalCapacity, 1);
    auto a = add(pipeline, new Consumer, 1, &kSignalCapacity, 1);
    auto b = add(pipeline, new Consumer, 2, &kSignalCapacity, 1);
    auto* empty = new Empty;
    add(pipeline, empty, 0, nullptr, 0);
    test::ok(pipeline.connect(p, 0, a, 0));
    test::ok(pipeline.connect(p, 0, b, 0));
    test::ok(pipeline.seal());
    OneSlotExecutor executor;
    auto unblock = test::on_exit([&] {
      producer_gate.open();
      consumer_gate.open();
    });
    test::ok(
        executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(3, &external)));
    const auto stats = executor.device_stats();
    test::require(executor.step(test::header(41)).state == StepState::accepted,
                  "block was not accepted");
    producer_gate.wait();
    OutputLease retained;
    test::ok(executor.output(a, 0, retained));
    test::require(static_cast<const SignalBlock*>(retained.view().data)->header.block_index == 41,
                  "real block identity was lost");
    test::require(executor.step(test::header(42)).state == StepState::back_pressure,
                  "retained slot was reused");
    test::ok(retained.wait_ready(external));
    test::ok(retained.record_use(external));
    test::ok(consumer_gate.arm(external.handle()));
    const auto block = *static_cast<const SignalBlock*>(retained.view().data);
    test::cuda_ok(cudaMemcpyAsync(received.data(),
                                  block.data.data,
                                  4 * sizeof(c64),
                                  cudaMemcpyDeviceToHost,
                                  external.handle()));
    retained.reset();
    producer_gate.open();
    consumer_gate.wait();
    test::require(executor.step(test::header(42)).state == StepState::back_pressure,
                  "pending external consumer was overwritten");
    consumer_gate.open();
    test::ok(external.synchronize());
    test::completed(executor);
    const auto* values = static_cast<const c64*>(received.data());
    for (int i = 0; i < 4; ++i)
      test::require(values[i] == c64(6, -6), "fan-out readiness or arithmetic failed");
    source->gate = nullptr;
    source->active_samples = 0;
    test::require(executor.step(test::header(99)).state == StepState::accepted,
                  "empty block was not accepted");
    test::completed(executor);
    OutputLease empty_output;
    test::ok(executor.output(b, 0, empty_output));
    test::require(static_cast<const SignalBlock*>(empty_output.view().data)->header.n_samp == 0,
                  "empty contract was lost");
    empty_output.reset();
    test::require(executor.device_stats().reserved_bytes == stats.reserved_bytes,
                  "steady-state device capacity grew");
    test::require(owner.refs == 2 && owner.waits >= 4 && owner.uses >= 6,
                  "owner did not cover both fan-out consumers");
    test::require(empty->calls == 2, "no-port stage failed");
    test::ok(executor.drain());
    test::require(owner.refs == 1, "final owner release failed");
  }
  // A producer publishes only on odd blocks. An optional consumer runs on
  // every block, sees the input absent on even ones and then publishes
  // nothing itself; published() follows, and output() on an unpublished port
  // is invalid_argument. A required consumer still fails the block.
  void absent_outputs() {
    {
      Pipeline pipeline;
      auto* source = new Producer;
      source->odd_blocks_only = true;
      auto* sink = new Consumer;
      sink->optional = true;
      const auto p = add(pipeline, source, 0, &kSignalCapacity, 1);
      const auto c = add(pipeline, sink, 1, &kSignalCapacity, 1);
      test::ok(pipeline.connect(p, 0, c, 0));
      test::ok(pipeline.seal());
      OneSlotExecutor executor;
      test::ok(executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(2)));
      test::require(!executor.published(p, 0), "an output was published before any block");
      for (std::int64_t index = 0; index < 4; ++index) {
        test::require(executor.step(test::header(index)).state == StepState::accepted,
                      "sparse block was not accepted");
        test::completed(executor);
        const bool odd = index % 2 != 0;
        test::require(executor.published(p, 0) == odd && executor.published(c, 0) == odd,
                      "published() differs from the producer's per-block publication");
        test::require(!executor.published(p, 1) && !executor.published(9, 0),
                      "an invalid node or port reported published");
        OutputLease lease;
        const Status status = executor.output(c, 0, lease);
        if (odd) {
          test::ok(status);
          test::require(static_cast<const SignalBlock*>(lease.view().data)->header.block_index ==
                            static_cast<std::uint64_t>(index),
                        "published output lost its block identity");
          lease.reset();
        } else {
          test::require(status.code == StatusCode::invalid_argument && !lease.valid() &&
                            std::strcmp(status.message, "output was not published") == 0,
                        "an unpublished output did not report invalid_argument");
        }
      }
      test::require(sink->calls == 4 && sink->absent == 2,
                    "the optional consumer did not run on every block");
      test::ok(executor.drain());
    }
    Pipeline pipeline;
    auto* source = new Producer;
    source->odd_blocks_only = true;
    auto* sink = new Consumer;
    const auto p = add(pipeline, source, 0, &kSignalCapacity, 1);
    const auto c = add(pipeline, sink, 1, &kSignalCapacity, 1);
    test::ok(pipeline.connect(p, 0, c, 0));
    test::ok(pipeline.seal());
    OneSlotExecutor executor;
    test::ok(executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(2)));
    // The Status carries the stage's message.
    StepResult result = executor.step(test::header(0));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (result.state != StepState::failed && result.state != StepState::completed &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
      result = executor.poll();
    }
    test::require(
        result.state == StepState::failed && result.status.code == StatusCode::invalid_argument &&
            sink->calls == 0 && result.status.message &&
            std::string(result.status.message).find("required producer output was not published") !=
                std::string::npos,
        "a required input left unpublished did not fail the block");
    (void)executor.drain();
  }
  class Writer : public Base {
   public:
    std::mutex mutex;
    std::condition_variable condition;
    bool entered = false, release = false;
    int observed = 0;
    StageInfo info() const noexcept override {
      return {"test.writer", &kSignalPort, 1, nullptr, 0, nullptr, 0, kHostStage, {}};
    }
    Status execute(BlockContext&, const Inputs& inputs, Outputs&) noexcept override {
      const auto& block = *static_cast<const SignalBlock*>(inputs.at(0)->data);
      if (block.data.device != Device::host_pinned || block.header.n_samp != 2)
        return failure(StatusCode::internal, "host staging shape failed");
      auto* data = static_cast<const c64*>(block.data.data);
      if (data[0] != c64(2, -2) || data[1] != c64(2, -2))
        return failure(StatusCode::internal, "host staging readiness failed");
      std::unique_lock lock(mutex);
      entered = true;
      condition.notify_all();
      condition.wait(lock, [&] { return release; });
      ++observed;
      return success();
    }
    void open() {
      std::lock_guard lock(mutex);
      release = true;
      condition.notify_all();
    }
  };
  void bounded_host_writer() {
    Pipeline pipeline;
    auto* source = new Producer;
    source->active_samples = 2;
    auto p = add(pipeline, source, 0, &kSignalCapacity, 1);
    auto* writer = new Writer;
    HostCopySpec copy{0,
                      offsetof(SignalBlock, data),
                      {DType::c64, Device::host_pinned, 3, {1, 1, 4}}};
    auto w = add(pipeline, writer, 1, nullptr, 0, &copy, 1);
    test::ok(pipeline.connect(p, 0, w, 0));
    test::ok(pipeline.seal());
    OneSlotExecutor executor;
    test::ok(executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(2)));
    auto unblock = test::on_exit([&] {
      if (writer) writer->open();
    });
    const auto bytes = executor.pinned_stats().reserved_bytes;
    test::require(executor.step(test::header(20)).state == StepState::accepted,
                  "host block was not accepted");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    bool entered = false;
    while (!entered && std::chrono::steady_clock::now() < deadline) {
      test::require(executor.poll().state != StepState::failed, "host worker failed");
      {
        std::lock_guard lock(writer->mutex);
        entered = writer->entered;
      }
      std::this_thread::yield();
    }
    if (!entered) writer->open();
    test::require(entered, "bounded writer did not start");
    auto blocked = executor.step(test::header(21));
    test::require(
        blocked.state == StepState::back_pressure && blocked.pressure == Pressure::host_worker,
        "writer did not apply bounded back-pressure");
    test::require(executor.pinned_stats().reserved_bytes == bytes,
                  "writer caused pinned allocation growth");
    writer->open();
    test::completed(executor);
    test::require(writer->observed == 1, "host output was lost");
    writer = nullptr;  // drain destroys the stage; the exit guard must not use it.
    test::ok(executor.drain());
  }
  void failure_after_enqueue_and_retain() {
    for (int mode = 0; mode < 3; ++mode) {
      test::Gate gate;
      test::Owner owner;
      owner.fail_retain = mode == 1;
      owner.fail_use = mode == 2;
      Pipeline pipeline;
      auto* producer = new Producer;
      producer->gate = &gate;
      producer->owner = mode ? &owner : nullptr;
      producer->fail_after_enqueue = mode == 0;
      producer->retry_publication = mode == 2;
      auto node = add(pipeline, producer, 0, &kSignalCapacity, 1);
      test::ok(pipeline.seal());
      OneSlotExecutor executor;
      auto unblock = test::on_exit([&] { gate.open(); });
      test::ok(executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(1)));
      test::require(executor.step(test::header(1)).state == StepState::failed,
                    "enqueued failure was hidden");
      gate.wait();
      if (mode == 2) {
        OutputLease absent;
        test::require(!is_ok(executor.output(node, 0, absent)) && !absent.valid(),
                      "failed publication became a visible output");
        test::require(
            owner.refs == 2 && owner.retains == 1 && owner.releases == 0 &&
                producer->retry_status.code == StatusCode::out_of_memory,
            "failed use lost its retained owner or repeated publication acquired it twice");
      }
      std::atomic<bool> started{false};
      auto drain = std::async(std::launch::async, [&] {
        started = true;
        return executor.drain();
      });
      while (!started) std::this_thread::yield();
      auto pending = drain.wait_for(std::chrono::milliseconds(30));
      const auto pending_refs = owner.refs.load();
      gate.open();
      auto status = drain.get();
      test::require(pending == std::future_status::timeout && !is_ok(status),
                    "failed enqueue storage was released early");
      test::require(owner.refs == 1, "failed retain acquired or lost a reference");
      if (mode == 1) test::require(owner.releases == 0, "failed retain called release");
      if (mode == 2)
        test::require(pending_refs == 2 && owner.retains == 1 && owner.releases == 1,
                      "failed source use released its owner before the node drain");
    }
    Pipeline pipeline;
    add(pipeline, new Producer, 0, &kSignalCapacity, 1);
    test::ok(pipeline.seal());
    OneSlotExecutor executor;
    auto low = test::options(1);
    low.device_budget_bytes = 0;
    test::require(executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, low).code ==
                      StatusCode::work_limit,
                  "setup budget failure was not reported");
  }
  class FailedPreparation : public Empty {
    Stream stream_;
    test::Gate* gate_;
    IAllocator* allocator_ = nullptr;
    void* buffer_ = nullptr;
    std::atomic<int>* destroyed_;

   public:
    FailedPreparation(Stream stream, test::Gate& gate, std::atomic<int>& destroyed)
        : stream_(std::move(stream)), gate_(&gate), destroyed_(&destroyed) {}
    ~FailedPreparation() override {
      if (buffer_) allocator_->deallocate(buffer_, 64, stream_.handle());
      ++*destroyed_;
    }
    Status prepare(const RunContext& run) noexcept override {
      allocator_ = run.alloc;
      buffer_ = allocator_->allocate(64, stream_.handle());
      if (!buffer_) return failure(StatusCode::out_of_memory, "setup allocation failed");
      auto status = gate_->arm(stream_.handle());
      if (!is_ok(status)) return status;
      status = cuda_status(cudaMemsetAsync(buffer_, 1, 64, stream_.handle()));
      return is_ok(status) ? failure(StatusCode::io_error, "partial setup failure") : status;
    }
    Status finish(const RunContext&) noexcept override { return stream_.synchronize(); }
  };
  void partial_preparation_cleanup() {
    test::Gate gate;
    Stream stream;
    test::ok(Stream::create(0, stream));
    std::atomic<int> destroyed{0};
    Pipeline pipeline;
    add(pipeline, new FailedPreparation(stream, gate, destroyed), 0, nullptr, 0);
    test::ok(pipeline.seal());
    OneSlotExecutor executor;
    auto unblock = test::on_exit([&] { gate.open(); });
    auto task = std::async(std::launch::async, [&] {
      return executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(1));
    });
    gate.wait();
    const auto pending = task.wait_for(std::chrono::milliseconds(30));
    const auto early_destruction = destroyed.load();
    gate.open();
    auto status = task.get();
    test::require(status.code == StatusCode::io_error && pending == std::future_status::timeout &&
                      early_destruction == 0 && destroyed == 1,
                  "partial preparation did not retain in-flight storage or destroy once");
  }
  void readiness_failure_after_enqueue() {
    test::Gate gate;
    test::Owner owner;
    auto diagnostic = std::make_unique<std::string>("owner callback diagnostic storage");
    const auto original = reinterpret_cast<std::uintptr_t>(diagnostic->c_str());
    owner.error_text = diagnostic->c_str();
    Stream consumer;
    test::ok(Stream::create(0, consumer));
    Pipeline pipeline;
    auto* producer = new Producer;
    producer->owner = &owner;
    auto node = add(pipeline, producer, 0, &kSignalCapacity, 1);
    test::ok(pipeline.seal());
    OneSlotExecutor executor;
    auto unblock = test::on_exit([&] { gate.open(); });
    test::ok(
        executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(1, &consumer)));
    test::require(executor.step(test::header(120)).state == StepState::accepted,
                  "readiness failure block was not accepted");
    OutputLease lease;
    test::ok(executor.output(node, 0, lease));
    owner.fail_wait = true;
    owner.wait_gate = &gate;
    owner.wait_payload = static_cast<const SignalBlock*>(lease.view().data)->data.data;
    owner.wait_bytes = 4 * sizeof(c64);
    const auto readiness_status = lease.wait_ready(consumer);
    test::require(readiness_status.code == StatusCode::io_error &&
                      reinterpret_cast<std::uintptr_t>(readiness_status.message) != original,
                  "readiness callback failure was hidden");
    gate.wait();
    test::require(executor.poll().state == StepState::failed,
                  "readiness callback failure did not fault the executor");
    lease.reset();
    auto task = std::async(std::launch::async, [&] { return executor.drain(); });
    const auto pending = task.wait_for(std::chrono::milliseconds(30));
    const auto refs = owner.refs.load();
    gate.open();
    auto status = task.get();
    diagnostic.reset();
    test::require(pending == std::future_status::timeout && refs == 2 &&
                      status.code == StatusCode::io_error && owner.refs == 1 &&
                      std::strlen(readiness_status.message) != 0,
                  "failed readiness released queued consumer storage");
  }
  void undeclared_consumer_failure() {
    for (bool close_first : {false, true}) {
      test::Gate first, second;
      test::Owner owner;
      Stream known, unknown1, unknown2;
      test::ok(Stream::create(0, known));
      test::ok(Stream::create(0, unknown1));
      test::ok(Stream::create(0, unknown2));
      Pipeline pipeline;
      auto* producer = new Producer;
      producer->owner = &owner;
      auto node = add(pipeline, producer, 0, &kSignalCapacity, 1);
      test::ok(pipeline.seal());
      OneSlotExecutor executor;
      auto unblock = test::on_exit([&] {
        first.open();
        second.open();
      });
      test::ok(
          executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(1, &known)));
      test::require(executor.step(test::header(121)).state == StepState::accepted,
                    "unknown consumer block was not accepted");
      OutputLease lease;
      test::ok(executor.output(node, 0, lease));
      test::ok(lease.wait_ready(known));
      test::ok(known.synchronize());
      if (close_first)
        test::require(executor.drain().code == StatusCode::work_limit,
                      "closure lost the retained output");
      auto* payload = static_cast<const SignalBlock*>(lease.view().data)->data.data;
      const auto bytes = executor.device_stats().reserved_bytes;
      test::ok(first.arm(unknown1.handle()));
      test::cuda_ok(cudaMemsetAsync(payload, 1, 4 * sizeof(c64), unknown1.handle()));
      test::require(lease.record_use(unknown1).code == StatusCode::invalid_argument,
                    "undeclared output consumer stream was accepted");
      test::ok(second.arm(unknown2.handle()));
      test::cuda_ok(cudaMemsetAsync(payload, 2, 4 * sizeof(c64), unknown2.handle()));
      test::require(lease.record_use(unknown2).code == StatusCode::invalid_argument,
                    "second undeclared output stream was accepted");
      first.wait();
      test::require(executor.poll().state == StepState::failed &&
                        executor.device_stats().reserved_bytes == bytes,
                    "unknown consumer failure allowed normal reuse or capacity growth");
      auto task = std::async(std::launch::async, [&] {
        lease.reset();
        return close_first ? success() : executor.drain();
      });
      const auto pending = task.wait_for(std::chrono::milliseconds(30));
      const auto first_refs = owner.refs.load();
      first.open();
      second.wait();
      const auto second_pending = task.wait_for(std::chrono::milliseconds(30));
      const auto second_refs = owner.refs.load();
      second.open();
      auto status = task.get();
      test::require(pending == std::future_status::timeout &&
                        second_pending == std::future_status::timeout && first_refs == 2 &&
                        second_refs == 2 && owner.refs == 1 &&
                        (close_first || status.code == StatusCode::invalid_argument),
                    "unknown consumer storage was released before a safe device drain");
    }
  }
  void default_consumer_failure() {
    for (bool close_first : {false, true}) {
      test::Gate gate;
      test::Owner owner;
      Stream known;
      test::ok(Stream::create(0, known));
      Pipeline pipeline;
      auto* producer = new Producer;
      producer->owner = &owner;
      auto node = add(pipeline, producer, 0, &kSignalCapacity, 1);
      test::ok(pipeline.seal());
      OneSlotExecutor executor;
      auto unblock = test::on_exit([&] { gate.open(); });
      test::ok(
          executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(1, &known)));
      test::require(executor.step(test::header(122)).state == StepState::accepted,
                    "default consumer block was not accepted");
      OutputLease lease;
      test::ok(executor.output(node, 0, lease));
      test::ok(lease.wait_ready(known));
      test::ok(known.synchronize());
      if (close_first)
        test::require(executor.drain().code == StatusCode::work_limit,
                      "closure lost the retained default-stream output");
      const auto bytes = executor.device_stats().reserved_bytes;
      auto* payload = static_cast<const SignalBlock*>(lease.view().data)->data.data;
      test::ok(gate.arm(nullptr));
      test::cuda_ok(cudaMemsetAsync(payload, 3, 4 * sizeof(c64), nullptr));
      test::require(lease.record_use(Stream{}).code == StatusCode::invalid_argument,
                    "empty output consumer stream was accepted");
      gate.wait();
      test::require(executor.poll().state == StepState::failed &&
                        executor.step(test::header(123)).state == StepState::failed &&
                        executor.device_stats().reserved_bytes == bytes,
                    "default consumer failure allowed normal reuse or capacity growth");
      auto task = std::async(std::launch::async, [&] {
        lease.reset();
        return close_first ? success() : executor.drain();
      });
      const auto pending = task.wait_for(std::chrono::milliseconds(30));
      const auto refs = owner.refs.load();
      gate.open();
      auto status = task.get();
      test::require(pending == std::future_status::timeout && refs == 2 && owner.refs == 1 &&
                        (close_first || status.code == StatusCode::invalid_argument),
                    "default consumer storage was released before a safe device drain");
    }
  }
  struct DiagnosticOwner {
    std::string text = "registry-owned diagnostic";
    int* destroyed;
    int refs = 1;
    RegistryOwner handle() noexcept {
      return {this,
              [](void* p) noexcept {
                ++static_cast<DiagnosticOwner*>(p)->refs;
                return success();
              },
              [](void* p) noexcept {
                auto* owner = static_cast<DiagnosticOwner*>(p);
                if (--owner->refs == 0) {
                  ++*owner->destroyed;
                  delete owner;
                }
              }};
    }
    Status error() const noexcept { return failure(StatusCode::io_error, text.c_str()); }
  };
  class DiagnosticStage : public Empty {
    DiagnosticOwner* owner_;
    int mode_;

   public:
    DiagnosticStage(DiagnosticOwner* owner, int mode) : owner_(owner), mode_(mode) {}
    Status configure(const Params&, const ModelBindings&) noexcept override {
      return mode_ == 0 ? owner_->error() : success();
    }
    Status prepare(const RunContext&) noexcept override {
      return mode_ == 1 ? owner_->error() : success();
    }
    Status execute(BlockContext&, const Inputs&, Outputs&) noexcept override {
      return mode_ == 2 ? owner_->error() : success();
    }
    Status finish(const RunContext&) noexcept override {
      return mode_ == 3 ? owner_->error() : success();
    }
  };
  class DiagnosticModel : public IModel {
    DiagnosticOwner* owner_;

   public:
    explicit DiagnosticModel(DiagnosticOwner* owner) : owner_(owner) {}
    ModelInfo info() const noexcept override { return {"test.model", "IModel", 1, 1, 2}; }
    Status prepare(const RunContext&) noexcept override { return owner_->error(); }
  };
  void owner_destroyed_diagnostics() {
    for (int mode = 0; mode < 5; ++mode) {
      int destroyed = 0;
      auto* owner = new DiagnosticOwner{"registry-owned diagnostic", &destroyed};
      const auto original = reinterpret_cast<std::uintptr_t>(owner->text.c_str());
      Pipeline pipeline;
      auto stage = test::stage(mode == 4 ? static_cast<IStage*>(new BoundStage)
                                         : static_cast<IStage*>(new DiagnosticStage(owner, mode)));
      ModelObject model{};
      ModelAttachment binding{0, &model};
      if (mode == 4)
        model = {new DiagnosticModel(owner),
                 {nullptr, nullptr, [](void*, IModel* p) noexcept { delete p; }},
                 owner->handle()};
      else
        stage.owner = owner->handle();
      std::size_t node = 0;
      test::ok(pipeline.add({&stage, &kParams, mode == 4 ? &binding : nullptr, mode == 4 ? 1u : 0u},
                            node));
      test::ok(pipeline.seal());
      OneSlotExecutor executor;
      auto status = executor.prepare(pipeline, {7, 0, nullptr, nullptr, nullptr}, test::options(1));
      if (mode == 2 || mode == 3) {
        test::ok(status);
        auto result = executor.step(test::header(130));
        if (mode == 2)
          test::require(result.state == StepState::failed &&
                            result.status.code == StatusCode::io_error &&
                            reinterpret_cast<std::uintptr_t>(result.status.message) != original,
                        "stored fault borrowed registry diagnostic text");
        else
          test::completed(executor);
        status = executor.drain();
      }
      test::require(destroyed == 1 && status.code == StatusCode::io_error && status.message &&
                        reinterpret_cast<std::uintptr_t>(status.message) != original &&
                        std::strlen(status.message) != 0,
                    "cleanup returned destroyed registry diagnostic text");
    }
  }
}  // namespace
int main() {
  return test::run([] {
    std::puts("warm_gpu_paths");
    std::fflush(stdout);
    warm_gpu_paths();
    std::puts("graph_validation");
    std::fflush(stdout);
    graph_validation();
    std::puts("model_validation");
    std::fflush(stdout);
    model_validation();
    std::puts("same_node_model_alias");
    std::fflush(stdout);
    same_node_model_alias();
    std::puts("optional_model_slots");
    std::fflush(stdout);
    optional_model_slots();
    std::puts("fanout_retention_and_subviews");
    std::fflush(stdout);
    fanout_retention_and_subviews();
    std::puts("absent_outputs");
    std::fflush(stdout);
    absent_outputs();
    std::puts("bounded_host_writer");
    std::fflush(stdout);
    bounded_host_writer();
    std::puts("failure_after_enqueue_and_retain");
    std::fflush(stdout);
    failure_after_enqueue_and_retain();
    std::puts("partial_preparation_cleanup");
    std::fflush(stdout);
    partial_preparation_cleanup();
    std::puts("readiness_failure_after_enqueue");
    std::fflush(stdout);
    readiness_failure_after_enqueue();
    std::puts("undeclared_consumer_failure");
    std::fflush(stdout);
    undeclared_consumer_failure();
    std::puts("default_consumer_failure");
    std::fflush(stdout);
    default_consumer_failure();
    std::puts("owner_destroyed_diagnostics");
    std::fflush(stdout);
    owner_destroyed_diagnostics();
  });
}
