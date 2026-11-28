// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <curf/simulator/runtime/registry.hpp>
#include <initializer_list>
#include <new>
#include <stdexcept>

namespace allocation_injection {
  int fail_after = -1;
}
void* operator new(std::size_t bytes) {
  if (allocation_injection::fail_after == 0) {
    allocation_injection::fail_after = -1;
    throw std::bad_alloc();
  }
  if (allocation_injection::fail_after > 0) --allocation_injection::fail_after;
  if (void* memory = std::malloc(bytes ? bytes : 1)) return memory;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void* memory, std::size_t) noexcept { std::free(memory); }

namespace {
  int failures = 0;
  void check(bool result, const char* text) {
    if (!result) {
      std::fprintf(stderr, "FAIL: %s\n", text);
      ++failures;
    }
  }
  struct OwnerState {
    int references = 1;
    int retains = 0;
    int releases = 0;
    int destroyed = 0;
    bool fail = false;
    bool wrong_identity = false;
    bool broken_factory = false;
    int metadata_fault = 0;
    curf::ReusePolicy reuse = curf::ReusePolicy::block_retired;
  };
  curf::Status retain(void* context) noexcept {
    auto& state = *static_cast<OwnerState*>(context);
    if (state.fail) return curf::failure(curf::StatusCode::work_limit, "owner refused retain");
    ++state.references;
    ++state.retains;
    return curf::success();
  }
  void release(void* context) noexcept {
    auto& state = *static_cast<OwnerState*>(context);
    --state.references;
    ++state.releases;
  }
  class Model final : public curf::IAntennaPattern {
   public:
    explicit Model(OwnerState* state) : state_(state) {}
    curf::ModelInfo info() const noexcept override {
      return {state_->wrong_identity ? "wrong.model" : "builtin.model",
              "IAntennaPattern",
              1,
              0,
              0,
              state_->reuse};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint32_t capabilities() const noexcept override { return 0; }
    curf::Status field(const curf::TensorView&,
                       const curf::TensorView&,
                       const curf::TensorView&,
                       curf::TensorView,
                       const curf::ExecCtx&) const noexcept override {
      return curf::success();
    }

   private:
    OwnerState* state_;
  };
  curf::Status create(void* context, const curf::Params&, curf::IModel*& out) noexcept {
    auto& state = *static_cast<OwnerState*>(context);
    auto* object = new (std::nothrow) Model(&state);
    if (!object) return curf::failure(curf::StatusCode::out_of_memory, "allocation failed");
    out = object;
    return state.broken_factory
               ? curf::failure(curf::StatusCode::internal, "intentional partial factory failure")
               : curf::success();
  }
  void destroy(void* context, curf::IModel* object) noexcept {
    auto& state = *static_cast<OwnerState*>(context);
    check(state.references >= 2, "owner is retained through object destruction");
    ++state.destroyed;
    delete object;
  }
  const curf::ParamSchema kSchema{.type = curf::ParamType::object};
  const curf::PortInfo kInputPorts[] = {{"in", {1, 1, 0}, false, {}}};
  const curf::PortInfo kOutputPorts[] = {{"out", {2, 1, 0}, false, {}}};
  const curf::ModelSlotInfo kSlots[] = {{"antenna", "IAntennaPattern", 1, 0, 0}};
  curf::StageInfo stage_info(bool wrong = false) {
    return {wrong ? "wrong.stage" : "builtin.stage",
            kInputPorts,
            1,
            kOutputPorts,
            1,
            kSlots,
            1,
            curf::kHostStage,
            {0, 0, 0, curf::ScratchPolicy::per_slot}};
  }
  class Stage final : public curf::IStage {
   public:
    explicit Stage(OwnerState* state)
        : info_(stage_info(state->wrong_identity)),
          input_(kInputPorts[0]),
          output_(kOutputPorts[0]),
          slot_(kSlots[0]) {
      info_.inputs = &input_;
      info_.outputs = &output_;
      info_.models = &slot_;
      info_.reuse = state->reuse;
      switch (state->metadata_fault) {
        case 1:
          input_.name = "different";
          break;
        case 2:
          input_.contract.id = 3;
          break;
        case 3:
          input_.contract.major = 2;
          break;
        case 4:
          input_.contract.minor = 1;
          break;
        case 5:
          input_.optional = true;
          break;
        case 6:
          info_.input_count = 0;
          break;
        case 7:
          output_.name = "different";
          break;
        case 8:
          output_.contract.id = 3;
          break;
        case 9:
          slot_.name = "different";
          break;
        case 10:
          slot_.interface_id = "IKinematics";
          break;
        case 11:
          slot_.interface_major = 2;
          break;
        case 12:
          slot_.interface_minor = 1;
          break;
        case 13:
          slot_.required_capabilities = 1;
          break;
        case 14:
          info_.capabilities = curf::kGraphCapturable;
          break;
        case 15:
          info_.workspace.minimum_bytes = 1;
          info_.workspace.preferred_bytes = 1;
          break;
        case 16:
          info_.workspace.preferred_bytes = 8;
          break;
        case 17:
          info_.workspace.persistent_bytes = 8;
          break;
        case 18:
          info_.workspace.policy = curf::ScratchPolicy::shared_serialized;
          break;
        case 19:
          info_.inputs = nullptr;
          break;
        case 20:
          info_.capabilities = 1u << 20;
          break;
        case 21:
          input_.reserved[0] = 1;
          break;
        case 22:
          info_.outputs = nullptr;
          break;
        case 23:
          info_.model_count = 0;
          break;
        case 24:
          output_.optional = true;
          break;
        case 25:
          info_.workspace.minimum_bytes = 2;
          info_.workspace.preferred_bytes = 1;
          break;
        default:
          break;
      }
    }
    curf::StageInfo info() const noexcept override { return info_; }
    curf::Status configure(const curf::Params&, const curf::ModelBindings&) noexcept override {
      return curf::success();
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    curf::Status execute(curf::BlockContext&,
                         const curf::Inputs&,
                         curf::Outputs&) noexcept override {
      return curf::success();
    }
    curf::Status finish(const curf::RunContext&) noexcept override { return curf::success(); }

   private:
    curf::StageInfo info_;
    curf::PortInfo input_, output_;
    curf::ModelSlotInfo slot_;
  };
  curf::Status stage_create(void* context, const curf::Params&, curf::IStage*& out) noexcept {
    auto& state = *static_cast<OwnerState*>(context);
    auto* object = new (std::nothrow) Stage(&state);
    if (!object) return curf::failure(curf::StatusCode::out_of_memory, "allocation failed");
    out = object;
    return curf::success();
  }
  void stage_destroy(void* context, curf::IStage* object) noexcept {
    auto& state = *static_cast<OwnerState*>(context);
    check(state.references >= 2, "stage owner remains retained through destruction");
    ++state.destroyed;
    delete object;
  }
  curf::StageRegistration stage_registration(OwnerState& state) {
    return {stage_info(),
            &kSchema,
            {&state, stage_create, stage_destroy},
            {&state, retain, release}};
  }
  curf::ModelRegistration registration(OwnerState& state) {
    return {{"builtin.model", "IAntennaPattern", 1, 0, 0},
            &kSchema,
            {&state, create, destroy},
            {&state, retain, release}};
  }
  curf::ModelRegistration selected{};
  int add(curf_registry* registry, const curf_host_info*) {
    return curf::is_ok(registry->add_model(selected)) ? 0 : 1;
  }
  // Each callback below fails its transaction on purpose, so the add results do not matter.
  int callback_failure(curf_registry* registry, const curf_host_info*) {
    static_cast<void>(registry->add_model(selected));
    return 1;
  }
  int ignored_failure(curf_registry* registry, const curf_host_info*) {
    static_cast<void>(registry->add_model(selected));
    static_cast<void>(registry->add_model(selected));  // The duplicate failure is ignored.
    return 0;
  }
  int throwing(curf_registry* registry, const curf_host_info*) {
    static_cast<void>(registry->add_model(selected));
    throw std::runtime_error("intentional setup failure");
  }
  int nested(curf_registry* registry, const curf_host_info* host) {
    static_cast<void>(registry->register_plugin(add, *host));  // The nested failure is ignored.
    return 0;
  }
  int fail_commit_allocation(curf_registry* registry, const curf_host_info*) {
    if (!curf::is_ok(registry->add_model(selected))) return 1;
    allocation_injection::fail_after = 0;
    return 0;
  }
}  // namespace
int main() {
  OwnerState state;
  curf::ModelObject object;
  curf::Params params{};
  params.kind = curf::ParamKind::object;
  const auto host = curf::plugin_host_info();
  {
    curf::Registry registry;
    selected = registration(state);
    check(curf::is_ok(registry.register_plugin(add, host)),
          "explicit built-in registration shares production registry transaction");
    check(registry.size() == 1 && state.references == 2, "registry retains one metadata reference");
    check(curf::is_ok(registry.create_model("builtin.model", params, object)),
          "registered factory creates model");
    check(state.references == 3 && dynamic_cast<curf::IAntennaPattern*>(object.object),
          "object retains owner and correct interface");
    auto sentinel = object;
    check(!curf::is_ok(registry.create_model("builtin.model", params, object)),
          "nonempty create output is rejected");
    check(object.object == sentinel.object && state.references == 3,
          "failed create preserves occupied output and references");
    state.fail = true;
    curf::ModelObject empty;
    empty.factory.state = &failures;
    check(!curf::is_ok(registry.create_model("builtin.model", params, empty)),
          "owner retain failure is returned");
    check(!empty.object && empty.factory.state == &failures && state.references == 3,
          "retain failure preserves output and acquires no reference");
    state.fail = false;
    state.wrong_identity = true;
    check(!curf::is_ok(registry.create_model("builtin.model", params, empty)),
          "wrong created model identity is rejected");
    check(!empty.object && state.references == 3 && state.destroyed == 1,
          "wrong model is destroyed before owner release");
    state.wrong_identity = false;
    state.broken_factory = true;
    check(registry.create_model("builtin.model", params, empty).code == curf::StatusCode::internal,
          "partial factory failure is detected");
    check(!empty.object && empty.factory.state == &failures && state.references == 3 &&
              state.destroyed == 2,
          "partial factory object is cleaned up without output mutation");
    state.broken_factory = false;
    check(!curf::is_ok(registry.register_plugin(add, host)),
          "duplicate requires explicit override");
    check(registry.size() == 1 && state.references == 3,
          "duplicate rejection retains prior registration");
    OwnerState replacement;
    selected = registration(replacement);
    for (const auto callback :
         {callback_failure, ignored_failure, throwing, fail_commit_allocation}) {
      check(!curf::is_ok(registry.register_plugin(callback, host, true)),
            "failed override transaction is rejected");
      curf::RegisteredType view{};
      check(curf::is_ok(registry.find("builtin.model", view)), "prior type is still found");
      check(view.model && view.model->factory.state == &state && state.references == 3 &&
                replacement.references == 1,
            "failed transaction preserves prior type and owner references");
    }
    check(!curf::is_ok(registry.register_plugin(nested, host, true)) && state.references == 3,
          "ignored nested transaction failure rolls back outer transaction");
    check(curf::is_ok(registry.register_plugin(add, host, true)), "authorized override commits");
    check(state.references == 2 && replacement.references == 2,
          "override releases old entry after commit and retains new metadata");
    selected = registration(state);
    check(curf::is_ok(registry.register_plugin(add, host, true)),
          "restore original explicit built-in registration");
    check(state.references == 3 && replacement.references == 1,
          "replaced metadata owner is released once");
  }
  check(state.references == 2 && object.object && curf::is_ok(object.object->prepare({})),
        "object outlives registry with valid owner");
  curf::destroy_model(object);
  curf::destroy_model(object);
  check(state.references == 1 && !object.object && state.destroyed == 3,
        "exactly one destroy releases the transferred reference");
  {
    curf::Registry registry({0, 127, 256, 256});
    auto item = registration(state);
    check(registry.add_model(item).code == curf::StatusCode::work_limit && registry.size() == 0 &&
              state.references == 1,
          "zero type limit fails before visible mutation and leaks no owner");
  }
  {
    curf::Registry registry({4096, 2, 256, 256});
    check(registry.add_model(registration(state)).code == curf::StatusCode::work_limit &&
              state.references == 1,
          "name byte limit is enforced without a retain");
  }
  {
    curf::Registry registry;
    auto item = registration(state);
    item.owner.release = nullptr;
    check(!curf::is_ok(registry.add_model(item)) && state.references == 1,
          "incomplete owner callback pair is rejected");
    item = registration(state);
    item.info.interface_major = 0;
    check(!curf::is_ok(registry.add_model(item)), "invalid interface identity is rejected");
    item = registration(state);
    item.schema = nullptr;
    check(!curf::is_ok(registry.add_model(item)), "missing schema is rejected");
    item = registration(state);
    item.factory.create = nullptr;
    check(!curf::is_ok(registry.add_model(item)), "missing factory is rejected");
    curf::RegisteredType sentinel{};
    sentinel.name = "sentinel";
    check(!curf::is_ok(registry.at(0, sentinel)) && !std::strcmp(sentinel.name, "sentinel"),
          "failed introspection leaves output unchanged");
  }
  check(state.references == 1 && state.retains == state.releases,
        "all acquired owner references are balanced");
  for (int step = 0; step < 3; ++step) {
    curf::Registry registry;
    allocation_injection::fail_after = step;
    const auto result = registry.add_model(registration(state));
    allocation_injection::fail_after = -1;
    check(result.code == curf::StatusCode::out_of_memory,
          "real registry allocation failure is returned as Status");
    check(registry.size() == 0 && state.references == 1,
          "allocation failure leaves no entry or owner reference");
  }
  {
    OwnerState stage_state;
    curf::StageObject stage_object;
    {
      curf::Registry registry;
      auto item = stage_registration(stage_state);
      check(curf::is_ok(registry.add_stage(item)), "built-in stage metadata is registered");
      check(curf::is_ok(registry.create_stage("builtin.stage", params, stage_object)),
            "built-in stage factory transfers an owner");
      check(stage_state.references == 3, "stage has registry and object references");
      curf::StageObject sentinel;
      sentinel.factory.state = &failures;
      stage_state.wrong_identity = true;
      check(!curf::is_ok(registry.create_stage("builtin.stage", params, sentinel)),
            "wrong stage identity is rejected");
      check(!sentinel.object && sentinel.factory.state == &failures &&
                stage_state.references == 3 && stage_state.destroyed == 1,
            "wrong stage is destroyed without changing output or owner balance");
      stage_state.wrong_identity = false;
      for (int fault = 1; fault <= 25; ++fault) {
        stage_state.metadata_fault = fault;
        check(registry.create_stage("builtin.stage", params, sentinel).code ==
                  curf::StatusCode::invalid_argument,
              "created stage port, slot, capability or workspace mismatch is rejected");
        check(!sentinel.object && sentinel.factory.state == &failures &&
                  stage_state.references == 3 && stage_state.destroyed == fault + 1,
              "mismatched stage is destroyed with unchanged output and balanced owner");
      }
      stage_state.metadata_fault = 0;
    }
    check(stage_state.references == 2 && stage_object.object->info().input_count == 1,
          "stage and metadata outlive registry");
    curf::destroy_stage(stage_object);
    check(stage_state.references == 1 && stage_state.destroyed == 27 &&
              stage_state.retains == stage_state.releases,
          "stage owner references are balanced");
    curf::Registry no_ports({4096, 127, 0, 256});
    check(no_ports.add_stage(stage_registration(stage_state)).code == curf::StatusCode::work_limit,
          "port count limit precedes retention");
    curf::Registry no_slots({4096, 127, 256, 0});
    check(no_slots.add_stage(stage_registration(stage_state)).code == curf::StatusCode::work_limit,
          "model slot limit precedes retention");
    curf::Registry registry;
    auto bad = stage_registration(stage_state);
    bad.info.input_count = -1;
    check(!curf::is_ok(registry.add_stage(bad)), "negative port count is rejected");
    bad = stage_registration(stage_state);
    bad.info.inputs = nullptr;
    check(!curf::is_ok(registry.add_stage(bad)), "nonzero port count requires metadata");
    curf::PortInfo reserved = kInputPorts[0];
    reserved.reserved[0] = 1;
    bad = stage_registration(stage_state);
    bad.info.inputs = &reserved;
    check(!curf::is_ok(registry.add_stage(bad)), "port reserved bytes must be zero");
    curf::PortInfo repeated[] = {kInputPorts[0], kInputPorts[0]};
    bad = stage_registration(stage_state);
    bad.info.inputs = repeated;
    bad.info.input_count = 2;
    check(!curf::is_ok(registry.add_stage(bad)), "repeated port names are rejected");
    curf::ModelSlotInfo invalid_slot = kSlots[0];
    invalid_slot.interface_major = 0;
    bad = stage_registration(stage_state);
    bad.info.models = &invalid_slot;
    check(!curf::is_ok(registry.add_stage(bad)), "model slots require valid interface identity");
    check(registry.size() == 0 && stage_state.references == 1,
          "invalid stage metadata creates no entries or references");
  }
  // Reuse is the only field whose returned value can refine its registration.
  // Check both valid refinements and invalid promotions with real factories,
  // unchanged failure outputs, and actual balanced owner destruction.
  using Policy = curf::ReusePolicy;
  const auto unknown = static_cast<Policy>(255);
  for (const auto advertised :
       {Policy::block_retired, Policy::gpu_complete, Policy::immutable_model}) {
    for (const auto actual :
         {Policy::block_retired, Policy::gpu_complete, Policy::immutable_model, unknown}) {
      OwnerState policy_state;
      policy_state.reuse = actual;
      {
        curf::Registry registry;
        auto item = registration(policy_state);
        item.info.reuse = advertised;
        check(curf::is_ok(registry.add_model(item)), "valid model reuse upper bound registers");
        curf::ModelObject candidate;
        candidate.factory.state = &failures;
        const auto status = registry.create_model("builtin.model", params, candidate);
        const bool allowed = actual <= Policy::immutable_model && actual <= advertised;
        check(allowed ? curf::is_ok(status) : status.code == curf::StatusCode::invalid_argument,
              "model instance obeys reuse upper bound");
        if (candidate.object)
          curf::destroy_model(candidate);
        else
          check(candidate.factory.state == &failures, "reuse rejection preserves model output");
        check(policy_state.references == 2 && policy_state.destroyed == 1,
              "model reuse case releases its actual factory reference");
      }
      check(policy_state.references == 1 && policy_state.retains == policy_state.releases,
            "model reuse case has balanced owners");
    }
  }
  for (const auto advertised : {Policy::block_retired, Policy::gpu_complete}) {
    for (const auto actual :
         {Policy::block_retired, Policy::gpu_complete, Policy::immutable_model, unknown}) {
      OwnerState policy_state;
      policy_state.reuse = actual;
      {
        curf::Registry registry;
        auto item = stage_registration(policy_state);
        item.info.reuse = advertised;
        check(curf::is_ok(registry.add_stage(item)), "valid stage reuse upper bound registers");
        curf::StageObject candidate;
        candidate.factory.state = &failures;
        const auto status = registry.create_stage("builtin.stage", params, candidate);
        const bool allowed = actual <= Policy::gpu_complete && actual <= advertised;
        check(allowed ? curf::is_ok(status) : status.code == curf::StatusCode::invalid_argument,
              "stage instance obeys reuse upper bound");
        if (candidate.object)
          curf::destroy_stage(candidate);
        else
          check(candidate.factory.state == &failures, "reuse rejection preserves stage output");
        check(policy_state.references == 2 && policy_state.destroyed == 1,
              "stage reuse case releases its actual factory reference");
      }
      check(policy_state.references == 1 && policy_state.retains == policy_state.releases,
            "stage reuse case has balanced owners");
    }
  }
  {
    OwnerState policy_state;
    curf::Registry registry;
    auto model = registration(policy_state);
    model.info.reuse = unknown;
    check(registry.add_model(model).code == curf::StatusCode::invalid_argument,
          "unknown model reuse fails registration");
    for (const auto invalid : {Policy::immutable_model, unknown}) {
      auto stage = stage_registration(policy_state);
      stage.info.reuse = invalid;
      check(registry.add_stage(stage).code == curf::StatusCode::invalid_argument,
            "unsupported stage reuse fails registration");
    }
    check(registry.size() == 0 && policy_state.references == 1 && !policy_state.retains,
          "invalid reuse metadata acquires no owner");
  }
  std::printf("registry ownership checks: %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
