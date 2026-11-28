// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string_view>
#include <utility>

#include "curf/signal/accumulator.hpp"
#include "tests/processing/sar_test_support.hpp"
#include "tests/processing/stream_gate.hpp"

namespace {
  using namespace curf_test;  // NOLINT(build/namespaces)
  using Backend = curf::signal::BackprojectionBackend;

  static_assert(requires(curf::signal::BackprojectionAccumulator<float>& owner,
                         const curf::TensorInput& input) {
    owner.add_pulses(input, input, input, 1.0, -1.0, 1e6, nullptr);
    owner.subtract_pulses(input, input, input, 1.0, -1.0, 1e6, 0);
    owner.add_pulses(input, input, input, input, 1.0, -1.0, 1e6, nullptr);
    owner.subtract_pulses(input, input, input, input, 1.0, -1.0, 1e6, 0);
  });

  /// @brief Compare native continuation with finite formation and an independent zero-delay target.
  template <typename T, typename G>
  void formation(Backend backend) {
    constexpr std::int64_t pulses = 7, bins = 65, rows = 3, columns = 4;
    Buffer<std::complex<T>> profiles(pulses * bins), finite(rows * columns),
        snapshot(rows * columns);
    Buffer<G> positions(pulses * 3), references(pulses * 3);
    Buffer<T> weights(pulses);
    for (int p = 0; p < pulses; ++p) {
      positions[p * 3] = static_cast<G>(-3 + p);
      positions[p * 3 + 1] = 100;
      positions[p * 3 + 2] = 50;
      weights[p] = static_cast<T>(.5 + .125 * p);
      for (int k = 0; k < bins; ++k)
        profiles[p * bins + k] = {static_cast<T>(1 + .125 * p), static_cast<T>(.25)};
    }
    const curf::coordinates::CoordinateFrame frame(
        curf::coordinates::CoordinateFrameType::scene_local,
        curf::coordinates::Ellipsoid::wgs84);
    const curf::coordinates::ImageGrid grid(frame,
                                            {0, 0, 0},
                                            {.125, 0, 0},
                                            {0, .125, 0},
                                            rows,
                                            columns);
    auto input = matrix(profiles, pulses, bins, bins, 1);
    auto antenna = matrix(positions, pulses, 3, 3, 1);
    auto reference = matrix(references, pulses, 3, 3, 1);
    auto taper = vector_view(weights, pulses);
    auto output = matrix(finite, rows, columns, columns, 1);
    auto observed = matrix(snapshot, rows, columns, columns, 1);
    Stream first, second;
    curf::signal::backproject<T, G>(input.dl_tensor(),
                                    antenna.dl_tensor(),
                                    reference.dl_tensor(),
                                    taper.dl_tensor(),
                                    grid,
                                    output.dl_tensor(),
                                    1,
                                    -32,
                                    1e6,
                                    backend,
                                    first.value);
    curf::signal::BackprojectionAccumulator<T, G> owner(grid, backend, second.value);
    auto left = matrix(profiles, 3, bins, bins, 1);
    auto left_pos = matrix(positions, 3, 3, 3, 1);
    auto left_ref = matrix(references, 3, 3, 3, 1);
    auto left_w = curf::make_tensor_descriptor(weights.data,
                                               std::array<std::int64_t, 1>{3},
                                               DLDevice{kDLCUDAManaged, 0});
    auto right = matrix(profiles, 4, bins, bins, 1, 3 * bins);
    auto right_pos = matrix(positions, 4, 3, 3, 1, 9);
    auto right_ref = matrix(references, 4, 3, 3, 1, 9);
    auto right_w = curf::make_tensor_descriptor(weights.data,
                                                std::array<std::int64_t, 1>{4},
                                                DLDevice{kDLCUDAManaged, 0},
                                                3 * sizeof(T));
    owner.add_pulses(left.dl_tensor(),
                     left_pos.dl_tensor(),
                     left_ref.dl_tensor(),
                     1,
                     -32,
                     1e6,
                     left_w.dl_tensor(),
                     first.value);
    owner.copy_image(observed.dl_tensor(), second.value);
    check(cudaStreamSynchronize(second.value));
    long double initial_real = 0;
    for (int p = 0; p < 3; ++p) initial_real += (1 + .125L * p) * (.5L + .125L * p);
    require(std::abs(wide(snapshot[0]) - Z(initial_real, .25L * (.5L + .625L + .75L))) < 1e-5L,
            "First snapshot differs from independent zero-delay target");
    owner.add_pulses(right.dl_tensor(),
                     right_pos.dl_tensor(),
                     right_ref.dl_tensor(),
                     1,
                     -32,
                     1e6,
                     right_w.dl_tensor(),
                     first.value);
    owner.copy_image(observed.dl_tensor(), second.value);
    check(cudaStreamSynchronize(second.value));
    check(cudaStreamSynchronize(first.value));
    for (int i = 0; i < rows * columns; ++i)
      require(std::abs(wide(snapshot[i]) - wide(finite[i])) < 2e-5L,
              "Chunked native continuation differs from finite formation");
    // Invalid role metadata must not change the image or consume a pulse batch.
    auto invalid = right_pos.dl_tensor();
    invalid.dtype.bits = 16;
    require(curf_backprojection_accumulator_add(owner.native_handle(),
                                                &right.dl_tensor(),
                                                &invalid,
                                                nullptr,
                                                &right_ref.dl_tensor(),
                                                nullptr,
                                                1,
                                                -32,
                                                1e6,
                                                first.value,
                                                nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Mismatched precision was admitted");
    owner.subtract_pulses(input.dl_tensor(),
                          antenna.dl_tensor(),
                          reference.dl_tensor(),
                          1,
                          -32,
                          1e6,
                          taper.dl_tensor(),
                          first.value);
    owner.copy_image(observed.dl_tensor(), second.value);
    check(cudaStreamSynchronize(second.value));
    for (int i = 0; i < rows * columns; ++i)
      require(std::abs(wide(snapshot[i])) < 2e-5L,
              "Original weighted removal residual is too large");
    owner.reset(first.value);
    owner.copy_image(observed.dl_tensor(), second.value);
    check(cudaStreamSynchronize(second.value));
    for (int i = 0; i < rows * columns; ++i)
      require(snapshot[i] == std::complex<T>{}, "Reset did not clear retained values");
    const auto requirements = owner.image_requirements();
    require(requirements.storage_bytes == rows * columns * sizeof(std::complex<T>),
            "Owner sizing query differs from caller storage");
    // Explicit geometry can be strided and is copied by an owner, not borrowed indefinitely.
    Buffer<G> points(3 * (rows * columns + 1));
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < columns; ++c) {
        const auto xyz = grid.position(r, c);
        for (int axis = 0; axis < 3; ++axis)
          points[r + c * rows + axis * (rows * columns + 1)] = static_cast<G>(xyz[axis]);
      }
    }
    auto lattice =
        curf::make_tensor_descriptor(points.data,
                                     std::array<std::int64_t, 3>{rows, columns, 3},
                                     std::array<std::int64_t, 3>{1, rows, rows * columns + 1},
                                     DLDevice{kDLCUDAManaged, 0});
    {
      curf::signal::BackprojectionAccumulator<T, G> explicit_owner(lattice.dl_tensor(),
                                                                   frame,
                                                                   backend,
                                                                   second.value);
      explicit_owner.add_pulses(input.dl_tensor(),
                                antenna.dl_tensor(),
                                reference.dl_tensor(),
                                1,
                                -32,
                                1e6,
                                taper.dl_tensor(),
                                first.value);
      explicit_owner.copy_image(observed.dl_tensor(), second.value);
      explicit_owner.close();
      for (int i = 0; i < rows * columns; ++i)
        require(snapshot[i] == finite[i],
                "Explicit constructor formation differs from finite image");
    }
    curf::signal::backproject<T, G>(input.dl_tensor(),
                                    antenna.dl_tensor(),
                                    reference.dl_tensor(),
                                    taper.dl_tensor(),
                                    lattice.dl_tensor(),
                                    frame,
                                    observed.dl_tensor(),
                                    1,
                                    -32,
                                    1e6,
                                    backend,
                                    first.value);
    check(cudaStreamSynchronize(first.value));
    for (int i = 0; i < rows * columns; ++i)
      require(snapshot[i] == finite[i], "Explicit and regular lattice formation differ");
    auto alias = observed.dl_tensor();
    alias.data = points.data;
    require(curf_backproject_points(&input.dl_tensor(),
                                    &antenna.dl_tensor(),
                                    &reference.dl_tensor(),
                                    nullptr,
                                    &lattice.dl_tensor(),
                                    &frame.c_record(),
                                    &alias,
                                    1,
                                    -32,
                                    1e6,
                                    static_cast<curf_backprojection_backend>(backend),
                                    first.value,
                                    nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Formation admitted output/sample-point aliasing");
    // Invalid geometry transitions must leave both image and geometry unchanged.
    auto invalid_grid = grid.c_record();
    invalid_grid.rows = 0;
    require(curf_backprojection_accumulator_replace_grid(owner.native_handle(),
                                                         &invalid_grid,
                                                         second.value,
                                                         nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Invalid replacement grid was admitted");
    auto invalid_points = lattice.dl_tensor();
    invalid_points.dtype.bits = 16;
    require(curf_backprojection_accumulator_replace_points(owner.native_handle(),
                                                           &invalid_points,
                                                           &frame.c_record(),
                                                           second.value,
                                                           nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Invalid replacement points were admitted");
    owner.copy_image(observed.dl_tensor(), second.value);
    check(cudaStreamSynchronize(second.value));
    for (int i = 0; i < rows * columns; ++i)
      require(snapshot[i] == std::complex<T>{}, "Failed replacement changed the reset image");
    require(owner.grid().rows() == rows, "Failed replacement changed the grid");
    owner.replace_grid(lattice.dl_tensor(), frame, second.value);
    check(cudaStreamSynchronize(second.value));
    points[0] = 1000;  // Retained coordinates must remain independent of their source.
    owner.add_pulses(input.dl_tensor(),
                     antenna.dl_tensor(),
                     reference.dl_tensor(),
                     1,
                     -32,
                     1e6,
                     taper.dl_tensor(),
                     first.value);
    owner.copy_image(observed.dl_tensor(), second.value);
    check(cudaStreamSynchronize(second.value));
    for (int i = 0; i < rows * columns; ++i)
      require(snapshot[i] == finite[i], "Retained points changed after source mutation");
    require(!(owner.info().flags & CURF_ACCUMULATOR_REGULAR_GRID),
            "Explicit geometry advertises a regular grid");
    curf_image_grid absent{};
    require(curf_backprojection_accumulator_get_grid(owner.native_handle(), &absent, nullptr) ==
                CURF_ERROR_NOT_SUPPORTED,
            "Explicit geometry invented a regular grid");
    require(curf_backprojection_accumulator_scroll_rows(owner.native_handle(),
                                                        1,
                                                        first.value,
                                                        nullptr) == CURF_ERROR_NOT_SUPPORTED,
            "Explicit geometry was allowed to scroll");
    require(owner.image_requirements().shape[0] == rows, "Explicit image sizing failed");
    owner.replace_grid(grid, first.value);
    owner.add_pulses(input.dl_tensor(),
                     antenna.dl_tensor(),
                     reference.dl_tensor(),
                     1,
                     -32,
                     1e6,
                     taper.dl_tensor(),
                     second.value);
    owner.copy_image(observed.dl_tensor(), first.value);
    owner.scroll_rows(1, second.value);
    check(cudaStreamSynchronize(first.value));
    for (int i = 0; i < rows * columns; ++i)
      require(snapshot[i] == finite[i], "Queued snapshot changed during a later scroll");
    owner.copy_image(observed.dl_tensor(), first.value);
    check(cudaStreamSynchronize(first.value));
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < columns; ++c) {
        const auto expected = r + 1 < rows ? finite[(r + 1) * columns + c] : std::complex<T>{};
        require(snapshot[r * columns + c] == expected,
                "Scroll lost overlap or failed to zero rows");
      }
    }
    require(owner.grid().origin_m()[0] == .125, "Scroll did not advance physical grid origin");
    require(curf_backprojection_accumulator_subtract(owner.native_handle(),
                                                     &input.dl_tensor(),
                                                     &antenna.dl_tensor(),
                                                     nullptr,
                                                     &reference.dl_tensor(),
                                                     nullptr,
                                                     1,
                                                     -32,
                                                     1e6,
                                                     first.value,
                                                     nullptr) == CURF_ERROR_NOT_SUPPORTED,
            "Original-data removal was admitted after scroll");
    owner.scroll_rows(0, second.value);
    require(!(owner.info().flags & CURF_ACCUMULATOR_SUBTRACTION_ALLOWED),
            "No-op scroll cleared the removal restriction");
    owner.reset(first.value);
    require(owner.info().flags & CURF_ACCUMULATOR_SUBTRACTION_ALLOWED,
            "Reset failed to restore original-data removal");
    owner.replace_grid(grid, first.value);
    auto moved = std::move(owner);
    bool refused = false;
    try {
      owner.reset(first.value);
    } catch (const curf::Error&) {
      refused = true;
    }
    require(refused, "Moved owner remained callable");
    moved.add_pulses(input.dl_tensor(),
                     antenna.dl_tensor(),
                     reference.dl_tensor(),
                     1,
                     -32,
                     1e6,
                     first.value);
    moved.copy_image(observed.dl_tensor(), second.value);
    check(cudaStreamSynchronize(second.value));
    // Exercise the unit-weight subtraction overload separately from weighted removal.
    moved.subtract_pulses(input.dl_tensor(),
                          antenna.dl_tensor(),
                          reference.dl_tensor(),
                          1,
                          -32,
                          1e6,
                          first.value);
    Buffer<std::complex<T>> removed(rows * columns * 2 + 1);
    const auto removed_view = matrix(removed, rows, columns, columns * 2, 2, 1);
    moved.copy_image(removed_view.dl_tensor(), second.value);
    check(cudaStreamSynchronize(second.value));
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < columns; ++c)
        require(std::abs(wide(removed[1 + 2 * (r * columns + c)])) < 2e-5L,
                "Unit-weight removal or strided snapshot failed");
    curf::signal::BackprojectionAccumulator<T, G> destination(grid, backend, second.value);
    destination =
        std::move(moved);  // Retire an existing live owner before adopting the reset image.
    destination.close();   // Completion covers outstanding work, even on another stream.
    require(std::abs(wide(snapshot[0]) - Z(9.625L, 1.75L)) < 1e-5L,
            "Unit-weight reuse or completed close failed");
    moved.close();
  }

  /// @brief MatX adds each pulse batch to the existing image in image storage precision.
  void retained_precision() {
    Stream stream;
    Buffer<std::complex<double>> samples(5), image(1);
    Buffer<double> positions(3), references(3);
    positions[0] = 100;
    const auto input = matrix(samples, 1, 5, 5, 1);
    const auto antenna = matrix(positions, 1, 3, 3, 1);
    const auto reference = matrix(references, 1, 3, 3, 1);
    const auto output = matrix(image, 1, 1, 1, 1);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 1, 1);
    for (const auto backend :
         {Backend::direct_fp64, Backend::direct_mixed, Backend::block_taylor_fast}) {
      curf::signal::BackprojectionAccumulator<double> owner(grid, backend, stream.value);
      for (int k = 0; k < 5; ++k) samples[k] = {1, 0};
      owner.add_pulses(input.dl_tensor(),
                       antenna.dl_tensor(),
                       reference.dl_tensor(),
                       1,
                       -2,
                       1e6,
                       stream.value);
      check(cudaStreamSynchronize(stream.value));
      for (int k = 0; k < 5; ++k) samples[k] = {1e-9, 0};
      for (int pulse = 0; pulse < 100; ++pulse)
        owner.add_pulses(input.dl_tensor(),
                         antenna.dl_tensor(),
                         reference.dl_tensor(),
                         1,
                         -2,
                         1e6,
                         stream.value);
      owner.copy_image(output.dl_tensor(), stream.value);
      check(cudaStreamSynchronize(stream.value));
      constexpr double expected = 1 + 1e-7;
      require(std::abs(image[0].real() - expected) < 1e-13 && image[0].imag() == 0,
              "Retained image lost a contribution representable in its storage precision");
    }
  }

  void retained_height_controls() {
    Stream stream;
    Buffer<double> points(6);
    points[2] = points[5] = 12;
    std::int64_t shape[]{1, 2, 3};
    const DLTensor
        lattice{points.data, {kDLCUDAManaged, 0}, 3, {kDLFloat, 64, 1}, shape, nullptr, 0};
    const curf::signal::MidpointOptions options{CURF_MIDPOINT_TAYLOR_FAST,
                                                CURF_MIDPOINT_PHASE_LUT,
                                                CURF_MIDPOINT_TAYLOR_THIRD_ORDER,
                                                CURF_MIDPOINT_HEIGHT_FIXED};
    curf::signal::BackprojectionAccumulator<float> owner(lattice, frame(), options, stream.value);
    check(cudaStreamSynchronize(stream.value));
    const auto selected = owner.midpoint_options();
    require(owner.info().model == CURF_BACKPROJECTION_EFFECTIVE_CENTER &&
                owner.info().backend == 0 && owner.info().minimum_leg_range_m == 0 &&
                selected.compute_mode == options.compute_mode &&
                selected.features == options.features &&
                selected.taylor_order == options.taylor_order &&
                selected.height_mode == options.height_mode,
            "Retained midpoint options did not round-trip");
    points[5] = 13;
    const auto frame_record = frame().c_record();
    require(curf_backprojection_accumulator_replace_points(owner.native_handle(),
                                                           &lattice,
                                                           &frame_record,
                                                           stream.value,
                                                           nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Replacing points must revalidate fixed height");
    require(owner.info().columns == 2, "Rejected points changed retained geometry");
  }

  /// @brief Hold the producer so a snapshot can complete only if the owner inserts its dependency.
  void cross_stream_gate() {
    Stream producer, consumer;
    Buffer<std::complex<float>> image(1);
    const auto output = matrix(image, 1, 1, 1, 1);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 1, 1);
    curf::signal::BackprojectionAccumulator<float> owner(grid,
                                                         Backend::direct_fp64,
                                                         producer.value);
    owner.copy_image(output.dl_tensor(), consumer.value);
    check(cudaStreamSynchronize(consumer.value));
    check(cudaStreamSynchronize(producer.value));
    cudaEvent_t observed{};
    check(cudaEventCreateWithFlags(&observed, cudaEventDisableTiming));

    GpuStreamGate gate(producer.value);
    owner.reset(producer.value);
    owner.copy_image(output.dl_tensor(), consumer.value);
    check(cudaEventRecord(observed, consumer.value));
    const auto pending = cudaEventQuery(observed);
    gate.release();
    check(cudaEventSynchronize(observed));
    check(cudaEventDestroy(observed));
    require(pending == cudaErrorNotReady, "Snapshot bypassed the blocked producer stream");
    require(image[0] == std::complex<float>{}, "Ordered snapshot did not observe reset");
  }

  /// @brief Reject foreign-context execution and captured transitions; close/query stay
  /// context-safe.
  void context_and_capture() {
    const curf::coordinates::CoordinateFrame frame(
        curf::coordinates::CoordinateFrameType::scene_local,
        curf::coordinates::Ellipsoid::wgs84);
    const curf::coordinates::ImageGrid grid(frame, {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 3, 4);
    Stream stream;
    curf::signal::BackprojectionAccumulator<float> owner(grid, Backend::direct_fp64, stream.value);
    check(cudaStreamSynchronize(stream.value));
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    require(curf_backprojection_accumulator_scroll_rows(owner.native_handle(),
                                                        0,
                                                        stream.value,
                                                        nullptr) == CURF_ERROR_NOT_SUPPORTED,
            "Unqualified scroll capture was admitted");
    curf_backprojection_accumulator* unpublished = nullptr;
    require(curf_backprojection_accumulator_create(&grid.c_record(),
                                                   &unpublished,
                                                   32,
                                                   64,
                                                   CURF_BACKPROJECTION_DIRECT_FP64,
                                                   stream.value,
                                                   nullptr) == CURF_ERROR_NOT_SUPPORTED &&
                !unpublished,
            "Capture published an unqualified owner");
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphDestroy(graph));
    const auto preset = owner.info();
    require(preset.model == CURF_BACKPROJECTION_EFFECTIVE_CENTER &&
                preset.backend == CURF_BACKPROJECTION_DIRECT_FP64 &&
                preset.minimum_leg_range_m == 0,
            "Midpoint preset metadata does not describe its propagation");
    using curf::signal::BackprojectionModel;
    curf::signal::BackprojectionAccumulator<float> tx_rx(
        grid,
        {BackprojectionModel::explicit_tx_rx, Backend::direct_fp64},
        stream.value);
    Buffer<std::complex<float>> samples(3);
    Buffer<double> positions(3);
    const auto profiles = matrix(samples, 1, 3, 3, 1);
    const auto leg = matrix(positions, 1, 3, 3, 1);
    CUcontext previous = nullptr, other = nullptr;
    CUdevice device = 0;
    require(cuCtxGetCurrent(&previous) == CUDA_SUCCESS && cuCtxGetDevice(&device) == CUDA_SUCCESS &&
                cuCtxCreate(&other, nullptr, 0, device) == CUDA_SUCCESS,
            "Cannot create independent context");
    {
      Stream alternate;
      require(
          curf_backprojection_accumulator_reset(owner.native_handle(), alternate.value, nullptr) ==
              CURF_ERROR_INVALID_ARGUMENT,
          "Foreign-context execution was admitted");
      require(owner.info().rows == 3, "Host metadata query depends on the current CUDA context");
      bool rejected = false;
      try {
        // Invalid sampling would mask the owner error if preflight ran in the wrong order.
        tx_rx.add_pulses(profiles.dl_tensor(),
                         leg.dl_tensor(),
                         leg.dl_tensor(),
                         leg.dl_tensor(),
                         0,
                         -1,
                         1e6,
                         alternate.value);
      } catch (const curf::Error& error) {
        rejected = error.status() == CURF_ERROR_INVALID_ARGUMENT &&
                   std::string_view(error.diagnostic().message).find("another CUDA context") !=
                       std::string_view::npos;
      }
      require(rejected, "Tx/Rx did not give priority to the foreign-context error");
      tx_rx.close();
      owner.close();
      CUcontext current = nullptr;
      require(cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == other,
              "Close failed to restore the caller CUDA context");
    }
    require(cuCtxSetCurrent(previous) == CUDA_SUCCESS && cuCtxDestroy(other) == CUDA_SUCCESS,
            "Cannot restore/destroy the independent context");
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    const bool ordering_only = argc > 1 && std::string_view(argv[1]) == "--ordering-only";
    const bool skip_ordering = argc > 1 && std::string_view(argv[1]) == "--skip-ordering";
    if (ordering_only) {
      cross_stream_gate();
      return 0;
    }
    // Isolate the ordering proof from unrelated deferred frees and warm its kernels first.
    if (!skip_ordering) cross_stream_gate();
    for (const Backend backend : {Backend::direct_fp64,
                                  Backend::direct_mixed,
                                  Backend::direct_fp64_phase_lut,
                                  Backend::direct_mixed_phase_lut,
                                  Backend::direct_fp32,
                                  Backend::direct_fp32_phase_lut,
                                  Backend::direct_compensated_phase_lut,
                                  Backend::block_taylor_fast}) {
      formation<float, float>(backend);
      formation<float, double>(backend);
      formation<double, double>(backend);
    }
    retained_precision();
    retained_height_controls();
    context_and_capture();
    std::puts("24 retained-image/geometry backend pairs, context and capture checks passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
