// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief A model that implements IStagePlanning: its private allocations are
 *        charged at the selected shape, a budget that cannot hold them is
 *        refused at planning, select_shape receives the shape, and stage-only
 *        declarations are refused. A latency bound limits a stage that cannot
 *        be repartitioned like an authored maximum_windows, and a bound no
 *        block size can meet names that stage.
 */
#include <array>
#include <cstdio>
#include <string>
#include <utility>

#include "support.hpp"

using namespace curf;
namespace {
  constexpr Params kParams{ParamKind::null, {}};
  constexpr std::int32_t kWindows = 4;
  constexpr std::size_t kFixedBytes = 3000, kPerWindowBytes = 1000;

  // A model with its own device memory: one row of kFixedBytes plus
  // kPerWindowBytes per receive window. `illegal` adds one stage-only field.
  enum class Illegal { none, axes, partitions, model_contexts, discovery_models, ceiling };

  // What the model saw; it outlives the pipeline that owns the model.
  struct Probe {
    std::size_t fixed_bytes = kFixedBytes;
    Illegal illegal = Illegal::none;
    int discovered = 0, prepared = 0;
    PlanShape selected{};
  };

  class PlanningModel final : public IModel, public IStagePlanning {
   public:
    explicit PlanningModel(Probe& probe) : probe_(probe) {}
    mutable std::array<AllocationScale, 1> rows{};  // the borrowed declaration
    std::array<AxisScale, 1> axis{};
    std::uint32_t discovery_slot = 0;

    ModelInfo info() const noexcept override { return {"test.planning_model", "IModel", 1, 1, 2}; }
    Status prepare(const RunContext&) noexcept override {
      ++probe_.prepared;
      return probe_.selected.windows
                 ? success()
                 : failure(StatusCode::internal, "prepared before select_shape");
    }
    // The allocation grows at discovery, as an OptiX size query would.
    Status discover(const RunContext&) noexcept override {
      ++probe_.discovered;
      return success();
    }
    Status planning_info(PlanningStageInfo& out) const noexcept override {
      rows[0] = {Device::cuda, probe_.discovered ? probe_.fixed_bytes : 0, kPerWindowBytes, 0};
      PlanningStageInfo value{};
      value.private_allocations = rows.data();
      value.private_count = rows.size();
      value.maximum_windows = 8;
      switch (probe_.illegal) {
        case Illegal::axes:
          value.axes = axis.data();
          value.axis_count = 1;
          break;
        case Illegal::partitions:
          value.partitions = true;
          break;
        case Illegal::model_contexts:
          value.model_contexts = true;
          break;
        case Illegal::discovery_models:
          value.discovery_models = &discovery_slot;
          value.discovery_model_count = 1;
          break;
        case Illegal::ceiling:
          value.device_ceiling = 1;
          break;
        case Illegal::none:
          break;
      }
      out = value;
      return success();
    }
    Status select_shape(PlanShape shape) noexcept override {
      probe_.selected = shape;
      return success();
    }

   private:
    Probe& probe_;
  };

  // A stage that binds the model and declares nothing of its own.
  class BindingStage final : public IStage, public IStagePlanning {
   public:
    StageInfo info() const noexcept override {
      static constexpr ModelSlotInfo slot{"model", "IModel", 1, 1, 2};
      return {"test.binding", nullptr, 0, nullptr, 0, &slot, 1, 0, {}};
    }
    Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status execute(BlockContext&, const Inputs&, Outputs&) noexcept override { return success(); }
    Status finish(const RunContext&) noexcept override { return success(); }
    Status discover(const RunContext&) noexcept override { return success(); }
    Status planning_info(PlanningStageInfo& out) const noexcept override {
      out = PlanningStageInfo{};
      out.maximum_windows = 8;
      out.partitions = true;
      return success();
    }
    Status select_shape(PlanShape) noexcept override { return success(); }
  };

  // A stage that cannot be repartitioned: every block holds the plan's maximum.
  class WholeStage final : public IStage, public IStagePlanning {
   public:
    PlanShape selected{};
    StageInfo info() const noexcept override {
      return {"test.whole", nullptr, 0, nullptr, 0, nullptr, 0, 0, {}};
    }
    Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status execute(BlockContext&, const Inputs&, Outputs&) noexcept override { return success(); }
    Status finish(const RunContext&) noexcept override { return success(); }
    Status discover(const RunContext&) noexcept override { return success(); }
    Status planning_info(PlanningStageInfo& out) const noexcept override {
      out = PlanningStageInfo{};
      return success();
    }
    Status select_shape(PlanShape shape) noexcept override {
      selected = shape;
      return success();
    }
  };

  std::size_t rounded(std::size_t bytes) { return (bytes + 255) & ~std::size_t{255}; }

  struct Outcome {
    Status status;
    PlanReport report{};
    PlanContribution model_row{};
  };

  // Plan and prepare one pipeline holding a planning model with `budget`
  // device bytes; the model reports through `probe`.
  Outcome plan(Probe& probe, std::size_t budget) {
    Pipeline pipeline;
    auto stage = test::stage(new BindingStage);
    ModelObject handle{new PlanningModel(probe),
                       {nullptr, nullptr, [](void*, IModel* p) noexcept { delete p; }},
                       {}};
    auto cleanup = test::on_exit([&] {
      destroy_stage(stage);
      destroy_model(handle);
    });
    ModelAttachment binding{0, &handle, nullptr};
    std::size_t index = 0;
    test::ok(pipeline.add({&stage, &kParams, &binding, 1}, index));
    test::ok(pipeline.seal());

    ExecutorOptions options;
    options.stream_capacity = 1;
    options.device_budget_bytes = std::size_t{64} << 20;
    options.pinned_budget_bytes = std::size_t{1} << 20;
    options.host_budget_bytes = std::size_t{16} << 20;
    PlanningOptions planning;
    planning.pulses_per_block = kWindows;
    planning.natural_unit_windows = 1;
    planning.window_count = 2 * kWindows;
    planning.memory_budget_bytes = budget;
    OneSlotExecutor executor;
    Outcome outcome;
    outcome.status = executor.prepare(pipeline,
                                      {7, 0, nullptr, nullptr, nullptr},
                                      options,
                                      {},
                                      GraphOptions{},
                                      planning,
                                      &outcome.report);
    if (is_ok(outcome.status)) {
      test::ok(executor.plan_report(outcome.report));
      test::require(executor.plan_contribution_count() == 2, "one stage and one model row");
      test::ok(executor.plan_contribution(1, outcome.model_row));
      test::ok(executor.drain());
    }
    return outcome;
  }

  // Discovery happens before planning, the post-discovery row is charged once
  // at the selected shape, and select_shape precedes prepare.
  void charged_at_selected_shape() {
    Probe probe;
    const Outcome outcome = plan(probe, std::size_t{32} << 20);
    if (!is_ok(outcome.status))
      std::fprintf(stderr,
                   "plan failed: resource %d device %zu/%zu pinned %zu/%zu host %zu/%zu\n",
                   static_cast<int>(outcome.report.failure_resource),
                   outcome.report.device_required,
                   outcome.report.device_budget,
                   outcome.report.pinned_required,
                   outcome.report.pinned_budget,
                   outcome.report.total_host_required,
                   outcome.report.total_host_budget);
    test::ok(outcome.status);
    test::require(probe.discovered == 1 && probe.prepared == 1,
                  "model discovered or prepared not once");
    test::require(probe.selected.windows == kWindows,
                  "select_shape did not receive the block size");
    test::require(outcome.model_row.selected_private_device ==
                      rounded(kFixedBytes + kWindows * kPerWindowBytes),
                  "model private allocation was not charged at the selected shape");
  }

  // A budget below the model's declared need fails before allocation. On an
  // integrated GPU the same explicit allowance also caps shared DRAM; host
  // overhead then makes the shared-memory shortfall the larger one.
  void budget_refusal() {
    Probe probe;
    probe.fixed_bytes = std::size_t{48} << 20;
    const Outcome outcome = plan(probe, std::size_t{32} << 20);
    test::require(!is_ok(outcome.status), "a budget below the model's allocation was accepted");
    const PlanResource expected =
        outcome.report.integrated_memory ? PlanResource::shared_memory : PlanResource::device;
    test::require(outcome.report.failure_resource == expected,
                  "the refusal does not name the limiting memory budget");
    test::require(outcome.report.device_required > outcome.report.device_budget,
                  "the model did not exceed its device allowance");
    const std::size_t required = outcome.report.integrated_memory
                                     ? outcome.report.shared_memory_required
                                     : outcome.report.device_required;
    test::require(outcome.report.shortfall == required - outcome.report.device_budget,
                  "the reported budget shortfall differs from the required bytes");
  }

  // Stage-only planning fields are refused for a model.
  void stage_fields_refused() {
    for (const Illegal illegal : {Illegal::axes,
                                  Illegal::partitions,
                                  Illegal::model_contexts,
                                  Illegal::discovery_models,
                                  Illegal::ceiling}) {
      Probe probe;
      probe.illegal = illegal;
      const Outcome outcome = plan(probe, std::size_t{32} << 20);
      test::require(outcome.status.code == StatusCode::invalid_argument && probe.discovered == 0 &&
                        probe.prepared == 0,
                    "a model's stage-only planning field was accepted");
    }
  }

  // Plan one WholeStage over a 32-window collection of one 32-window unit with
  // a latency bound of `latency_windows` windows (0 for none) and an authored
  // maximum_windows. Returns whether planning succeeded; `message` receives
  // the logged diagnostics (the returned status carries only the code).
  bool plan_whole(std::int64_t latency_windows,
                  std::int32_t maximum_windows,
                  PlanReport& report,
                  PlanShape& selected,
                  std::string& message) {
    Pipeline pipeline;
    auto* whole = new WholeStage;
    auto stage = test::stage(whole);
    auto cleanup = test::on_exit([&] { destroy_stage(stage); });
    std::size_t index = 0;
    test::ok(pipeline.add({&stage, &kParams, nullptr, 0}, index));
    test::ok(pipeline.seal());

    ExecutorOptions options;
    options.stream_capacity = 1;
    options.device_budget_bytes = std::size_t{64} << 20;
    options.pinned_budget_bytes = std::size_t{1} << 20;
    options.host_budget_bytes = std::size_t{16} << 20;
    PlanningOptions planning;
    planning.natural_unit_windows = 32;
    planning.window_count = 32;
    planning.maximum_windows = maximum_windows;
    constexpr std::int64_t kIntervalNs = 50000;
    planning.maximum_window_interval_ns = kIntervalNs;
    planning.latency_budget_ns = latency_windows * kIntervalNs;
    OneSlotExecutor executor;
    Status status;
    status = executor.prepare(pipeline,
                              {7, 0, nullptr, nullptr, nullptr},
                              options,
                              {},
                              GraphOptions{},
                              planning,
                              &report);
    message = status.message ? status.message : "";
    selected = whole->selected;
    if (is_ok(status)) {
      test::ok(executor.plan_report(report));
      test::ok(executor.drain());
    }
    return is_ok(status);
  }

  // A latency bound of 16 windows selects 16-window blocks, as maximum_windows 16 does.
  void latency_bound_limits_whole_stage() {
    for (const auto& [latency, maximum] : {std::pair<std::int64_t, std::int32_t>{16, 512},
                                           std::pair<std::int64_t, std::int32_t>{0, 16}}) {
      PlanReport report{};
      PlanShape selected{};
      std::string message;
      const bool planned = plan_whole(latency, maximum, report, selected, message);
      if (!planned) std::fprintf(stderr, "plan failed: %s\n", message.c_str());
      test::require(planned, "a 16-window bound was refused");
      if (report.shape.windows != 16 || selected.windows != 16)
        std::fprintf(stderr,
                     "selected %d windows, stage saw %d\n",
                     report.shape.windows,
                     selected.windows);
      test::require(report.shape.windows == 16 && selected.windows == 16,
                    "a 16-window bound did not select 16-window blocks");
    }
  }

  // A 12-window bound, from latency or maximum_windows, cannot be met on a
  // 32-window unit by a stage that cannot be repartitioned; the refusal says
  // so and names the stage instead of reporting a budget.
  void unmet_bound_names_whole_stage() {
    for (const auto& [latency, maximum] : {std::pair<std::int64_t, std::int32_t>{12, 512},
                                           std::pair<std::int64_t, std::int32_t>{0, 12}}) {
      PlanReport report{};
      PlanShape selected{};
      std::string message;
      const bool planned = plan_whole(latency, maximum, report, selected, message);
      if (planned ||
          message.find("no block size satisfies the 12-window bound") == std::string::npos ||
          message.find("stage 0 (test.whole) cannot be repartitioned") == std::string::npos)
        std::fprintf(stderr, "unexpected outcome: %s\n", message.c_str());
      test::require(!planned, "a 12-window bound on a whole stage was accepted");
      test::require(
          message.find("no block size satisfies the 12-window bound") != std::string::npos &&
              message.find("stage 0 (test.whole) cannot be repartitioned") != std::string::npos,
          "the refusal does not name the bound and the stage");
      test::require(selected.windows == 0, "a refused plan selected a shape");
    }
  }
}  // namespace

int main() {
  return test::run([] {
    charged_at_selected_shape();
    budget_refusal();
    stage_fields_refused();
    latency_bound_limits_whole_stage();
    unmet_bound_names_whole_stage();
  });
}
