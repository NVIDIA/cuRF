// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A stage registration declares whether the stage derives its own capacities
// (StageRegistration::derives_capacity). The composer refuses a stage whose
// declaration disagrees with whether its instance implements IStageCapacity,
// naming the stage type, and accepts one whose declaration agrees. Host only:
// nothing is prepared.
#include <cstdio>
#include <cstring>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/composer.hpp>
#include <new>
#include <stdexcept>
#include <string>

namespace {
  using namespace curf;

  void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
  }

  // A port-less stage: the declaration check alone decides the composition.
  class Plain : public IStage {
   public:
    explicit Plain(const char* name) : name_(name) {}
    StageInfo info() const noexcept override {
      return {name_, nullptr, 0, nullptr, 0, nullptr, 0, 0, {}, ReusePolicy::gpu_complete};
    }
    Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status execute(BlockContext&, const Inputs&, Outputs&) noexcept override { return success(); }
    Status finish(const RunContext&) noexcept override { return success(); }

   private:
    const char* name_;
  };

  class Deriving final : public Plain, public IStageCapacity {
   public:
    using Plain::Plain;
    Status output_capacities(const CapacityQuery&, PortCapacity*, std::size_t) noexcept override {
      return success();
    }
  };

  // Type name, whether the instance implements IStageCapacity, and the
  // registration's declaration.
  struct Case {
    const char* name;
    bool implements;
    bool declares;
  };
  constexpr Case kCases[] = {{"declaration.derives", true, true},
                             {"declaration.authors", false, false},
                             {"declaration.undeclared", true, false},
                             {"declaration.unimplemented", false, true}};

  int builtins(curf_registry* registry, const curf_host_info*) {
    static constexpr char description[] = "Capacity declaration test stage.";
    static const ParamSchema schema{.type = ParamType::object,
                                    .description = {description, sizeof(description) - 1}};
    for (const Case& entry : kCases) {
      const StageFactory factory{
          const_cast<Case*>(&entry),
          [](void* state, const Params&, IStage*& out) noexcept {
            const Case& value = *static_cast<const Case*>(state);
            out = value.implements ? static_cast<IStage*>(new (std::nothrow) Deriving(value.name))
                                   : new (std::nothrow) Plain(value.name);
            return out ? success() : failure(StatusCode::out_of_memory, "test factory allocation");
          },
          [](void*, IStage* stage) noexcept { delete stage; }};
      const StageInfo
          info{entry.name, nullptr, 0, nullptr, 0, nullptr, 0, 0, {}, ReusePolicy::gpu_complete};
      if (!is_ok(registry->add_stage({info, &schema, factory, {}, entry.declares}))) return 1;
    }
    return 0;
  }

  // Configures a one-stage pipeline of `type`; returns the error message, or
  // an empty string on success.
  std::string compose(const char* type) {
    ComposerOptions options;
    options.builtins = builtins;
    Composition composition(options);
    require(composition.failure_origin() == CompositionFailureOrigin::none,
            "composition construction failed");
    const std::string yaml = std::string("curf: {schema: 1}\nstages:\n  node: {type: ") + type +
                             "}\nexecution:\n  run_id: 1\n  device_budget_bytes: 1048576\n"
                             "  pinned_budget_bytes: 1048576\n  host_budget_bytes: 1048576\n"
                             "  blocks:\n    - {block_index: 0, window_begin: 0, window_count: 1, "
                             "epoch_gps_ns: 1}\n";
    config::Error error{};
    const Status status = composition.configure_yaml(param_string(yaml), nullptr, 0, error);
    if (is_ok(status)) return {};
    return std::string(error.path) + ": " + error.message;
  }
}  // namespace

int main() {
  try {
    for (const Case& entry : kCases) {
      const std::string message = compose(entry.name);
      if (entry.implements == entry.declares) {
        require(message.empty(), std::string(entry.name) + " was refused: " + message);
        continue;
      }
      const std::string expected =
          std::string("$.stages.node.type: stage type ") + entry.name +
          (entry.implements ? " implements IStageCapacity but its registration does not declare "
                              "derives_capacity"
                            : " declares derives_capacity but does not implement IStageCapacity");
      require(message == expected,
              std::string(entry.name) + ": expected '" + expected + "', got '" + message + "'");
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "composer.capacity_declaration: %s\n", error.what());
    return 1;
  }
  std::puts("composer.capacity_declaration passed");
  return 0;
}
