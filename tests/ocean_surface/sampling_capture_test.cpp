// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Graph capture and determinism of device-only sampling.
 *
 * - capture: sampling under graph capture with no host work.
 * - determinism: bitwise repeatability of the sampled fields.
 */

#include "sampling_checks.hpp"

namespace sampling_checks {

  // ======================================================================================
  // capture: after reserve_samples, sample() is captured in global mode with no host work and
  // replays bitwise like a direct call, on new device data too; nothing is allocated
  // ======================================================================================

  int capture() {
    CheckLog log("ocean_surface.sampling.capture");
    const os::SeaInputs inputs = two_tile_inputs(1.0, true);
    ModelSetup setup;
    support::CreatedModel model;
    constexpr std::int64_t kPoints = 1000;
    if (!start(log, setup) || !create_prepared(log,
                                               setup,
                                               support::sea_yaml(inputs),
                                               model,
                                               {kPoints, 4, support::kSeaModelFields})) {
      return log.finish();
    }
    const curf::IEnvironmentModel& sea = *model.environment();
    const cudaStream_t stream = setup.runtime.stream();
    const std::uint32_t mask = support::kSeaModelFields;
    const int columns = support::env_columns(mask);
    const curf::Epoch epoch{kModelEpoch_ns};

    support::PointQuery query = period_points(static_cast<int>(kPoints), 77);
    alternate_times(query, kFirstTime_s, kSecondTime_s);
    support::DeviceQuery device;
    support::DeviceArray<float> direct;
    support::DeviceArray<float> replayed;
    const std::size_t values = static_cast<std::size_t>(kPoints) * columns;
    if (!device.upload_query(log, query, stream) || !direct.allocate(log, values) ||
        !replayed.allocate(log, values)) {
      return log.finish();
    }
    sampling::CountingAllocator counter(setup.runtime.context().alloc);
    curf::ExecCtx context = setup.runtime.context();
    context.alloc = &counter;
    const auto call = [&](support::DeviceArray<float>& output) {
      return sea.sample(mask,
                        epoch,
                        device.points_view(),
                        device.anchor_view(),
                        device.times_view(),
                        device.index_view(),
                        curf::EnvSampleOptions{},
                        output_view(output, kPoints, columns),
                        context);
    };

    std::vector<float> direct_first;
    if (!log.status_ok("direct sample", call(direct)) ||
        !download_all(log, direct, stream, direct_first)) {
      return log.finish();
    }

    // Capture in global mode: a synchronization, a synchronous copy or cudaMalloc anywhere in
    // the process invalidates it.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    if (!support::cuda_ok(log,
                          "begin capture (global mode)",
                          cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal))) {
      return log.finish();
    }
    const curf::Status captured = call(replayed);
    const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
    log.status_ok("sample under global stream capture", captured);
    log.is_true("end capture", ended == cudaSuccess, cudaGetErrorString(ended));
    if (ended != cudaSuccess || !curf::is_ok(captured) || graph == nullptr) {
      cudaGetLastError();
      if (graph != nullptr) {
        cudaGraphDestroy(graph);
      }
      return log.finish();
    }
    sampling::GraphCensus census;
    sampling::take_census(graph, census);
    log.is_true("every graph node inspected", census.inspected);
    log.at_least("kernel nodes", static_cast<double>(census.kernels), 1.0);
    log.equal("host function nodes", census.host_nodes, 0);
    log.equal("memory allocation or free nodes", census.allocation_nodes, 0);
    log.equal("copies to or from host memory", census.host_copies, 0);
    log.equal("copies with unresolved endpoints", census.unknown_copies, 0);
    log.note("graph: " + std::to_string(census.nodes) + " nodes, " +
             std::to_string(census.kernels) + " kernels");

    std::vector<float> graph_first;
    if (support::cuda_ok(log, "instantiate", cudaGraphInstantiate(&executable, graph, 0)) &&
        support::cuda_ok(log,
                         "clear the replay output",
                         cudaMemsetAsync(replayed.data(), 0xA5, values * sizeof(float), stream)) &&
        support::cuda_ok(log, "launch", cudaGraphLaunch(executable, stream)) &&
        download_all(log, replayed, stream, graph_first)) {
      support::same_floats(log, "graph replay vs the direct call", graph_first, direct_first);
    }

    // New points and times written into the same device buffers: the replay reads them on the
    // device (nothing was baked in on the host) and equals a direct call on them.
    support::PointQuery moved = period_points(static_cast<int>(kPoints), 78);
    moved.anchor = query.anchor;
    alternate_times(moved, kFirstTime_s + 250.125, kSecondTime_s + 3.5);
    const support::TimeTable moved_table = support::time_table(moved.times_s);
    std::vector<float> flat;
    for (const std::array<float, 3>& point : moved.points) {
      flat.insert(flat.end(), point.begin(), point.end());
    }
    std::vector<float> graph_moved;
    std::vector<float> direct_moved;
    if (executable != nullptr &&
        log.equal("same time count",
                  static_cast<std::int64_t>(moved_table.times_s.size()),
                  device.time_count) &&
        support::cuda_ok(log,
                         "write the new points",
                         cudaMemcpyAsync(device.points.data(),
                                         flat.data(),
                                         flat.size() * sizeof(float),
                                         cudaMemcpyHostToDevice,
                                         stream)) &&
        support::cuda_ok(log,
                         "write the new times",
                         cudaMemcpyAsync(device.times_s.data(),
                                         moved_table.times_s.data(),
                                         moved_table.times_s.size() * sizeof(double),
                                         cudaMemcpyHostToDevice,
                                         stream)) &&
        support::cuda_ok(log, "launch again", cudaGraphLaunch(executable, stream)) &&
        download_all(log, replayed, stream, graph_moved) &&
        log.status_ok("direct sample of the new data", call(direct)) &&
        download_all(log, direct, stream, direct_moved)) {
      support::same_floats(log,
                           "graph replay on new device data vs a direct call",
                           graph_moved,
                           direct_moved);
      log.at_least("fraction of values that the new data changes",
                   static_cast<double>(count_differing(graph_moved, graph_first)) /
                       static_cast<double>(graph_first.size()),
                   kDifferingFraction);
    }
    log.equal("allocator calls during sample (direct and captured)", counter.allocations(), 0);
    log.equal("deallocator calls during sample", counter.deallocations(), 0);
    if (executable != nullptr) {
      cudaGraphExecDestroy(executable);
    }
    cudaGraphDestroy(graph);
    return log.finish();
  }

  // ======================================================================================
  // determinism: point order, time order, splits, repeats and a second model, bitwise
  // ======================================================================================

  int determinism() {
    CheckLog log("ocean_surface.sampling.determinism");
    const os::SeaInputs inputs = two_tile_inputs(1.0, true);
    ModelSetup setup;
    support::CreatedModel model;
    support::CreatedModel second;
    if (!start(log, setup) ||
        !create_prepared(log,
                         setup,
                         support::sea_yaml(inputs),
                         model,
                         support::default_capacity()) ||
        !create_prepared(log,
                         setup,
                         support::sea_yaml(inputs),
                         second,
                         support::default_capacity())) {
      return log.finish();
    }
    const curf::IEnvironmentModel& sea = *model.environment();
    const std::uint32_t mask = support::kSeaModelFields;
    const int columns = support::env_columns(mask);
    const curf::Epoch epoch{kModelEpoch_ns};
    curf::EnvSampleOptions cut{};
    cut.k_max_rad_m = 2.0;  // inside the fine tile: the masked path too

    support::PointQuery base = period_points(1000, 99);
    const std::array<double, 3> times_s{kFirstTime_s, kSecondTime_s, kFirstTime_s + 0x1p-20};
    for (std::size_t point = 0; point < base.points.size(); ++point) {
      base.times_s.push_back(times_s[(point * 7 + point / 5) % times_s.size()]);
    }
    for (const curf::EnvSampleOptions& options : {curf::EnvSampleOptions{}, cut}) {
      const std::string label = std::isinf(options.k_max_rad_m) ? "unlimited: " : "k_max 2 rad/m: ";
      std::vector<float> reference;
      if (!support::model_sample_mask(log,
                                      sea,
                                      setup.runtime,
                                      mask,
                                      base,
                                      epoch,
                                      options,
                                      reference)) {
        return log.finish();
      }
      const auto rows_of = [&](const std::vector<float>& values,
                               const std::vector<std::size_t>& order) {
        std::vector<float> rows;
        for (const std::size_t point : order) {
          rows.insert(rows.end(),
                      values.begin() + static_cast<std::ptrdiff_t>(point * columns),
                      values.begin() + static_cast<std::ptrdiff_t>((point + 1) * columns));
        }
        return rows;
      };

      std::vector<float> repeated;
      if (support::model_sample_mask(log,
                                     sea,
                                     setup.runtime,
                                     mask,
                                     base,
                                     epoch,
                                     options,
                                     repeated)) {
        support::same_floats(log, label + "repeat", repeated, reference);
      }
      std::vector<float> other_model;
      if (support::model_sample_mask(log,
                                     *second.environment(),
                                     setup.runtime,
                                     mask,
                                     base,
                                     epoch,
                                     options,
                                     other_model)) {
        support::same_floats(log,
                             label + "a second model from the same parameters",
                             other_model,
                             reference);
      }

      // Points reversed.
      std::vector<std::size_t> reversed(base.points.size());
      std::iota(reversed.rbegin(), reversed.rend(), std::size_t{0});
      support::PointQuery reversed_query;
      reversed_query.anchor = base.anchor;
      for (const std::size_t point : reversed) {
        reversed_query.points.push_back(base.points[point]);
        reversed_query.times_s.push_back(base.times_s[point]);
      }
      std::vector<float> reversed_values;
      if (support::model_sample_mask(log,
                                     sea,
                                     setup.runtime,
                                     mask,
                                     reversed_query,
                                     epoch,
                                     options,
                                     reversed_values)) {
        support::same_floats(log,
                             label + "points in reverse order",
                             reversed_values,
                             rows_of(reference, reversed));
      }

      // The time table in another order, with an unused time added (M = 4).
      {
        const support::TimeTable natural = support::time_table(base.times_s);
        support::TimeTable shuffled;
        shuffled.times_s = {9999.5};
        for (auto time = natural.times_s.rbegin(); time != natural.times_s.rend(); ++time) {
          shuffled.times_s.push_back(*time);
        }
        const std::uint32_t last = static_cast<std::uint32_t>(natural.times_s.size());
        for (const std::uint32_t slot : natural.index) {
          shuffled.index.push_back(last - slot);
        }
        support::DeviceQuery device;
        support::DeviceArray<float> output;
        std::vector<float> values;
        if (device.upload_table(log, base, shuffled, setup.runtime.stream()) &&
            output.allocate(log, base.points.size() * static_cast<std::size_t>(columns)) &&
            log.status_ok(label + "sample with a reordered time table",
                          sea.sample(mask,
                                     epoch,
                                     device.points_view(),
                                     device.anchor_view(),
                                     device.times_view(),
                                     device.index_view(),
                                     options,
                                     output_view(output, device.point_count, columns),
                                     setup.runtime.context())) &&
            download_all(log, output, setup.runtime.stream(), values)) {
          support::same_floats(log,
                               label + "time table reversed, an unused time first",
                               values,
                               reference);
        }
      }

      // Split 1 + 299 + 700, and five single-point calls.
      std::vector<float> joined;
      bool split_ok = true;
      std::size_t begin = 0;
      for (const std::size_t size : {std::size_t{1}, std::size_t{299}, std::size_t{700}}) {
        support::PointQuery part;
        part.anchor = base.anchor;
        part.points.assign(base.points.begin() + static_cast<std::ptrdiff_t>(begin),
                           base.points.begin() + static_cast<std::ptrdiff_t>(begin + size));
        part.times_s.assign(base.times_s.begin() + static_cast<std::ptrdiff_t>(begin),
                            base.times_s.begin() + static_cast<std::ptrdiff_t>(begin + size));
        std::vector<float> values;
        split_ok =
            split_ok &&
            support::model_sample_mask(log, sea, setup.runtime, mask, part, epoch, options, values);
        joined.insert(joined.end(), values.begin(), values.end());
        begin += size;
      }
      if (split_ok) {
        support::same_floats(log, label + "calls of 1 + 299 + 700 points", joined, reference);
      }
      for (const std::size_t point : {std::size_t{0},
                                      std::size_t{17},
                                      std::size_t{500},
                                      std::size_t{998},
                                      std::size_t{999}}) {
        support::PointQuery single;
        single.anchor = base.anchor;
        single.points = {base.points[point]};
        single.times_s = {base.times_s[point]};
        std::vector<float> values;
        if (support::model_sample_mask(log,
                                       sea,
                                       setup.runtime,
                                       mask,
                                       single,
                                       epoch,
                                       options,
                                       values)) {
          support::same_floats(log,
                               label + "point " + std::to_string(point) + " alone",
                               values,
                               rows_of(reference, {point}));
        }
      }
    }
    return log.finish();
  }

}  // namespace sampling_checks
