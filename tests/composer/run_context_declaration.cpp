// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// A stage registration declares whether its prepare needs a run context's
// scene and phases (StageRegistration::needs_run_context).
// Composition::check_without_run_context and Session::check_without_run_context
// refuse a configured pipeline with such a stage at the first one, naming each
// of them, accept one without, and change nothing: check() still runs after
// them. Host only: nothing is prepared.
#include <cstdio>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/composer.hpp>
#include <curf/simulator/runtime/session.hpp>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
  using namespace curf;

  void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
  }

  class Plain final : public IStage {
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

  struct Type {
    const char* name;
    bool needs;
  };
  constexpr Type kTypes[] = {{"context.needs", true}, {"context.free", false}};

  int builtins(curf_registry* registry, const curf_host_info*) {
    static constexpr char description[] = "Run-context declaration test stage.";
    static const ParamSchema schema{.type = ParamType::object,
                                    .description = {description, sizeof(description) - 1}};
    for (const Type& entry : kTypes) {
      const StageFactory factory{
          const_cast<Type*>(&entry),
          [](void* state, const Params&, IStage*& out) noexcept {
            out = new (std::nothrow) Plain(static_cast<const Type*>(state)->name);
            return out ? success() : failure(StatusCode::out_of_memory, "test factory allocation");
          },
          [](void*, IStage* stage) noexcept { delete stage; }};
      const StageInfo
          info{entry.name, nullptr, 0, nullptr, 0, nullptr, 0, 0, {}, ReusePolicy::gpu_complete};
      if (!is_ok(registry->add_stage({info, &schema, factory, {}, false, entry.needs}))) return 1;
    }
    return 0;
  }

  // A pipeline of the named stages, each "name: type". A Session needs a host
  // memory budget.
  std::string pipeline(const std::vector<std::pair<std::string, std::string>>& stages,
                       bool session) {
    std::string yaml = "curf: {schema: 1}\nstages:\n";
    for (const auto& [name, type] : stages) yaml += "  " + name + ": {type: " + type + "}\n";
    return yaml + "execution:\n  run_id: 1\n  device_budget_bytes: 1048576\n" +
           (session ? "  host_memory_budget: 268435456\n" : "") +
           "  pinned_budget_bytes: 1048576\n  host_budget_bytes: 1048576\n"
           "  blocks:\n    - {block_index: 0, window_begin: 0, window_count: 1, "
           "epoch_gps_ns: 1}\n";
  }

  // Configures `yaml` with Facade, runs check_without_run_context and then
  // check; returns "path: message" of the first, or empty on success.
  template <class Facade>
  std::string checked(const std::string& yaml) {
    ComposerOptions options;
    options.builtins = builtins;
    Facade facade(options);
    require(facade.failure_origin() == CompositionFailureOrigin::none, "construction failed");
    config::Error error{};
    Status status = facade.configure_yaml(param_string(yaml), nullptr, 0, error);
    require(is_ok(status), std::string("configure: ") + error.path + ": " + error.message);
    status = facade.check_without_run_context(error);
    std::string result;
    if (!is_ok(status)) {
      require(status.code == StatusCode::invalid_argument, "refusal is not invalid_argument");
      result = std::string(error.path) + ": " + error.message;
    }
    // The check leaves the facade configured.
    config::Error check_error{};
    require(is_ok(facade.check(check_error)),
            std::string("check after it: ") + check_error.path + ": " + check_error.message);
    return result;
  }

  template <class Facade>
  void cases(const char* facade) {
    constexpr bool session = std::is_same_v<Facade, Session>;
    const auto pipeline = [](const std::vector<std::pair<std::string, std::string>>& stages) {
      return ::pipeline(stages, session);
    };
    const auto expect = [&](const std::string& yaml, const std::string& expected) {
      const std::string message = checked<Facade>(yaml);
      require(message == expected,
              std::string(facade) + ": expected '" + expected + "', got '" + message + "'");
    };
    expect(pipeline({{"a", "context.free"}, {"b", "context.free"}}), "");
    expect(pipeline({{"a", "context.free"}, {"b", "context.needs"}}),
           "$.stages.b: stage b prepares against a run context's scene and phases");
    expect(pipeline({{"a", "context.needs"}, {"b", "context.free"}, {"c", "context.needs"}}),
           "$.stages.a: stages a and c prepare against a run context's scene and phases");
    expect(pipeline({{"a", "context.needs"}, {"b", "context.needs"}, {"c", "context.needs"}}),
           "$.stages.a: stages a, b and c prepare against a run context's scene and phases");

    // An unconfigured facade is refused.
    ComposerOptions options;
    options.builtins = builtins;
    const Facade unconfigured(options);
    config::Error error{};
    require(unconfigured.check_without_run_context(error).code == StatusCode::invalid_argument,
            std::string(facade) + ": an unconfigured facade was not refused");
  }
}  // namespace

int main() {
  try {
    cases<Composition>("Composition");
    cases<Session>("Session");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "composer.run_context_declaration: %s\n", error.what());
    return 1;
  }
  std::puts("composer.run_context_declaration passed");
  return 0;
}
