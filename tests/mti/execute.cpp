// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <complex>
#include <cstdio>
#include <curf/contracts/validation.hpp>
#include <type_traits>
#include <vector>

#include "mti_stage.hpp"
#include "support/dsp_stage_fixture.hpp"

namespace {
  using namespace dsp_stage_test;

  template <typename T>
  void exercise(DType type, std::int32_t pulses, int blocks) {
    constexpr std::int64_t ranges = 3;
    constexpr std::int64_t channels = 2;
    const auto value = [](int r, int i) {
      if constexpr (std::is_floating_point_v<T>)
        return static_cast<T>(r);
      else
        return T{static_cast<typename T::value_type>(r), static_cast<typename T::value_type>(i)};
    };
    const std::vector<T> dc(channels * pulses * ranges, value(7, -2));
    std::vector<T> impulses(channels * pulses * ranges);
    for (std::int64_t channel = 0; channel < channels; ++channel) {
      const auto base = channel * pulses * ranges;
      impulses[base] = value(2 + channel, 1);
      impulses[base + (pulses / 2) * ranges + 1] = value(3 + channel, -1);
      impulses[base + (pulses - 1) * ranges + 2] = value(5 + channel, -2);
    }
    Registry registry;
    check(dsp::register_types(registry));
    constexpr Params params{ParamKind::object, {}};
    StageObject stage{};
    check(registry.create_stage("curf.dsp_mti.mti", params, stage));
    const TensorSpec tensor{type, Device::cuda, 3, {channels, pulses, ranges}};
    const FieldCapacity field{offsetof(PulseArrayBlock, data), tensor};
    const PortCapacity input{true, &field, 1, nullptr, nullptr};
    const CapacityQuery query{&params, {}, pulses, &input, 1};
    PortCapacity capacity{};
    auto* deriving = dynamic_cast<IStageCapacity*>(stage.object);
    expect(deriving != nullptr, "MTI needs capacity discovery");
    const Status sized = deriving->output_capacities(query, &capacity, 1);
    if (pulses == 1) {
      destroy_stage(stage);
      expect(sized.code == StatusCode::invalid_argument, "MTI admitted one pulse");
      return;
    }
    check(sized);

    const TaperRecord taper{TaperFamily::rectangular, {}, 0, 0., 0., 1., 1.};
    auto producer = source<PulseArrayBlock>(
        kPulseArrayBlockId,
        [&](BlockContext& context, PulseArrayBlock& record) {
          record.range_taper = taper;
          const Status status = context.output_tensor(0, 0, record.data);
          if (!is_ok(status)) return status;
          const auto& values = context.header->block_index == 0 ? impulses : dc;
          return cuda_status(cudaMemcpyAsync(record.data.data,
                                             values.data(),
                                             values.size() * sizeof(T),
                                             cudaMemcpyHostToDevice,
                                             context.stream()));
        });
    const OutputCapacity outputs{sizeof(PulseArrayBlock), &tensor, 1};
    Stream consumer;
    check(Stream::create(0, consumer));
    Run run;
    connect(run, producer, outputs, stage, params, outputs);
    run.prepare(&consumer);
    for (int block = 0; block < blocks; ++block) {
      const auto header = run.header(block, block * pulses, pulses);
      check(run.execute(header));
      OutputLease lease;
      check(run.executor.output(1, 0, lease));
      const auto output = read<PulseArrayBlock>(lease);
      expect(same_acquisition(header, output.header) &&
                 std::memcmp(&output.range_taper, &taper, sizeof(taper)) == 0,
             "MTI did not preserve block identity or range taper");
      std::vector<T> actual(channels * pulses * ranges);
      check(lease.wait_ready(consumer));
      check(lease.record_use(consumer));
      check(cuda_status(cudaMemcpyAsync(actual.data(),
                                        output.data.data,
                                        actual.size() * sizeof(T),
                                        cudaMemcpyDeviceToHost,
                                        consumer.handle())));
      check(consumer.synchronize());
      const auto& values = block == 0 ? impulses : dc;
      for (std::int64_t channel = 0; channel < channels; ++channel)
        for (std::int64_t range = 0; range < ranges; ++range)
          for (int pulse = 0; pulse < pulses; ++pulse) {
            const auto sample = [&](int p) {
              return values[(channel * pulses + p) * ranges + range];
            };
            const auto expected = pulse == 0            ? sample(1) - sample(0)
                                  : pulse == pulses - 1 ? sample(pulse) - sample(pulse - 1)
                                                        : sample(pulse - 1) - T{2} * sample(pulse) +
                                                              sample(pulse + 1);
            expect(actual[(channel * pulses + pulse) * ranges + range] == expected,
                   "MTI pulse difference differs");
          }
    }
  }

  template <typename T>
  void dtype(DType type) {
    exercise<T>(type, 1, 0);
    exercise<T>(type, 4, 2);
    exercise<T>(type, 2, 2);
  }
}  // namespace

int main() {
  try {
    dtype<float>(curf::DType::f32);
    dtype<double>(curf::DType::f64);
    dtype<std::complex<float>>(curf::DType::c64);
    dtype<std::complex<double>>(curf::DType::c128);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
