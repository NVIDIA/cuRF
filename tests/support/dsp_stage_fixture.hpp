// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/run_context.hpp>
#include <stdexcept>
#include <thread>

namespace dsp_stage_test {
  using namespace curf;

  inline void expect(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
  }

  inline void check(Status status) {
    if (!is_ok(status)) throw std::runtime_error(status.message ? status.message : "Stage failed");
  }

  template <typename Record, typename Fill>
  class Source final : public IStage {
   public:
    Source(ContractId contract, Fill fill) : output_{"value", contract, false, {}}, fill_(fill) {}
    StageInfo info() const noexcept override {
      return {"test.dsp_source", nullptr, 0, &output_, 1, nullptr, 0, 0, {}};
    }
    Status configure(const Params&, const ModelBindings&) noexcept override { return success(); }
    Status prepare(const RunContext&) noexcept override { return success(); }
    Status finish(const RunContext&) noexcept override { return success(); }

    Status execute(BlockContext& context, const Inputs&, Outputs& output) noexcept override {
      Record value{};
      value.header = *context.header;
      value.header.contract = output_.contract;
      const Status status = fill_(context, value);
      return is_ok(status) ? output.publish(0, output_.contract, &value, sizeof(value)) : status;
    }

   private:
    PortInfo output_;
    Fill fill_;
  };

  template <typename Record, typename Fill>
  StageObject source(ContractId contract, Fill fill) {
    return {new Source<Record, Fill>(contract, fill),
            {nullptr, nullptr, [](void*, IStage* p) noexcept { delete p; }},
            {}};
  }

  struct Run {
    RunContextOwner context;
    Pipeline pipeline;
    OneSlotExecutor executor;

    ~Run() {
      // The context records borrowed stream handles, which the executor owns.
      (void)context.drain();
      (void)executor.drain();
    }

    void prepare(const Stream* consumer = nullptr) {
      static constexpr auto yaml = param_string(
          "curf_run_context: {schema: 1}\nrun_id: 7\ndevice: 0\nscenario_id: 1\n"
          "scene_version: 1\nframe: {crs: '', reference_anchor: [0, 0, 0], "
          "recenter_origin: [0, 0, 0]}\nclocks: [{id: 1, origin_gps_ns: 0}]\n"
          "phases: [{id: 1, clock_id: 1, origin_gps_ns: 0, phase_cycles: 0}]\n");
      config::Error error{};
      check(RunContextOwner::from_yaml(yaml, context, error));
      RunContext run{};
      check(context.context(run));
      ExecutorOptions options;
      options.device_budget_bytes = std::size_t{32} << 20;
      options.pinned_budget_bytes = std::size_t{8} << 20;
      options.host_budget_bytes = std::size_t{8} << 20;
      if (consumer) {
        options.external_streams = consumer;
        options.external_stream_count = 1;
      }
      check(pipeline.seal());
      check(executor.prepare(pipeline, run, options, context.owner()));
    }

    BlockHeader header(std::int64_t block, std::int64_t first, std::int32_t windows) {
      BlockHeader value{};
      value.contract = kPulseBlockId;
      value.run_id = 7;
      value.scenario_id = value.scene_version = 1;
      value.block_index = block;
      value.window_begin = first;
      value.window_count = value.tx_count = windows;
      value.provenance_hash = 93;
      return value;
    }

    Status execute(const BlockHeader& header) {
      auto result = executor.step(header);
      expect(result.state != StepState::back_pressure, "Single-slot fixture back pressure");
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
      while (result.state != StepState::completed && result.state != StepState::failed) {
        expect(std::chrono::steady_clock::now() < deadline, "Stage execution timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        result = executor.poll();
      }
      return result.status;
    }
  };

  template <typename Record>
  Record read(const OutputLease& lease) {
    const auto view = lease.view();
    expect(view.bytes == sizeof(Record), "Published contract size differs");
    Record output;
    std::memcpy(&output, view.data, sizeof(output));
    return output;
  }

  inline void connect(Run& run,
                      StageObject& source,
                      const OutputCapacity& source_output,
                      StageObject& stage,
                      const Params& params,
                      const OutputCapacity& output) {
    static constexpr Params empty{ParamKind::object, {}};
    std::size_t producer = 0, consumer = 0;
    check(run.pipeline.add({&source, &empty, nullptr, 0, 0, &source_output, 1}, producer));
    check(run.pipeline.add({&stage, &params, nullptr, 0, 0, &output, 1}, consumer));
    check(run.pipeline.connect(producer, 0, consumer, 0));
  }
}  // namespace dsp_stage_test
