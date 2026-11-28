// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <matx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cuda/std/array>
#include <cuda/std/complex>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

#include "common/processing/matx_memory.hpp"
#include "common/processing/precision.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "curf/signal/accumulator.h"
#include "signal/sar/backprojection/accumulator.hpp"
#include "signal/sar/backprojection/request.hpp"

namespace {
  using curf::detail::Allocation;
  using curf::detail::Completion;
  using curf::detail::cuda_check;
  using curf::detail::driver_check;
  namespace driver = curf::detail::driver;

  /// @brief Borrow a checked two-dimensional image as a private strided MatX view.
  template <typename T>
  auto image_view(const curf::detail::TensorView& view) {
    return matx::detail::tensor_impl_t<cuda::std::complex<T>, 2>(
        static_cast<cuda::std::complex<T>*>(view.data),
        cuda::std::array<matx::index_t, 2>{view.n0, view.n1},
        cuda::std::array<matx::index_t, 2>{view.s0, view.s1});
  }
}  // namespace

/// @brief Own image capacity and the dependency protecting updates, snapshots and retirement.
struct curf_backprojection_accumulator {
  curf_image_grid grid{};
  curf_coordinate_frame frame;
  curf::detail::PointView lattice{};
  bool regular = true;
  std::array<std::int64_t, 2> shape, strides;
  curf_precision sample, geometry;
  curf_backprojection_backend backend;
  curf_midpoint_options options;
  curf_backprojection_model model;
  double minimum_leg_range;
  CUcontext context = nullptr;
  int device = 0;
  Completion done;
  curf::detail::CaptureReference capture;
  curf::detail::DeferredRetirement retirement{nullptr, this, retire};
  std::unique_ptr<Allocation> image, negative_weights, points, scroll_scratch;
  bool subtraction_allowed = true;

  curf_backprojection_accumulator(
      const curf_image_grid* source,
      const curf_coordinate_frame& coordinates,
      std::int64_t rows,
      std::int64_t columns,
      curf_precision t,
      curf_precision g,
      curf_backprojection_backend choice,
      const curf_midpoint_options& controls,
      curf_backprojection_model propagation = CURF_BACKPROJECTION_EFFECTIVE_CENTER,
      double leg_range = 0)
      : frame(coordinates),
        regular(source != nullptr),
        shape{rows, columns},
        strides{columns, 1},
        sample(t),
        geometry(g),
        backend(choice),
        options(controls),
        model(propagation),
        minimum_leg_range(leg_range) {
    if (source) grid = *source;
    driver_check(driver::context_current(&context));
    cuda_check(cudaGetDevice(&device));
    const auto bytes = curf::detail::compact_storage_bytes(shape, sample / 4);
    image = std::make_unique<Allocation>(bytes, matx::MATX_DEVICE_MEMORY);
    curf::detail::prepare_deferred_retirement();
  }

  /// @brief Drain and free under the creation context, on an ordinary cleanup thread.
  static void retire(void* value) noexcept {
    auto* owner = static_cast<curf_backprojection_accumulator*>(value);
    try {
      curf::detail::ContextScope scope(owner->context);
      // This thread touches only completed, graph-retired storage. Relaxed mode permits
      // its cleanup while another thread records an unrelated global-mode capture.
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      cuda_check(cudaThreadExchangeStreamCaptureMode(&mode));
      owner->drain();
      delete owner;
    } catch (...) {
      // Without proven completion/context validity, retaining storage is safer than freeing it.
      // Callers requiring observable cleanup errors must use explicit close before relinquishing.
    }
  }

  ~curf_backprojection_accumulator() {
    done.drain();
    if (capture.live() || !done.ready_nothrow()) {
      // Failed construction must not free storage while submission completion is uncertain.
      static_cast<void>(image.release());
      static_cast<void>(negative_weights.release());
      static_cast<void>(points.release());
      static_cast<void>(scroll_scratch.release());
    }
  }

  /// @brief Describe retained compact storage; stack descriptor metadata is consumed immediately.
  DLTensor tensor() {
    DLTensor value{};
    value.data = image->data;
    value.device = {kDLCUDA, device};
    value.ndim = 2;
    value.dtype = {kDLComplex, static_cast<std::uint8_t>(sample * 2), 1};
    value.shape = shape.data();
    value.strides = strides.data();
    return value;
  }

  void check_context(cudaStream_t stream) const {
    CUcontext current = nullptr;
    driver_check(driver::context_current(&current));
    // An unset current context is initialized by the existing stream admission helper.
    if (!current) {
      curf::detail::check_stream_context(stream);
      driver_check(driver::context_current(&current));
    }
    if (current != context)
      throw std::invalid_argument("Accumulator belongs to another CUDA context");
    curf::detail::check_stream_context(stream);
  }

  /// @brief Check graph admission and order eager use before operation-specific preflight.
  curf::detail::CaptureInfo begin(cudaStream_t stream, bool allow_capture = true) {
    check_context(stream);
    const auto recording = curf::detail::capture_info(stream);
    if (recording.active()) {
      if (!allow_capture)
        curf::detail::unsupported(
            "This accumulator operation is unavailable during CUDA graph capture");
      if (!done.ordered_on(stream))
        curf::detail::unsupported(
            "Warm/complete owner work on the recording stream before capture");
      if (capture.live() && !capture.belongs_to(recording))
        curf::detail::unsupported("A different live capture owns this resource generation");
    } else {
      if (capture.live())
        curf::detail::unsupported("Retire captured owner graphs before eager use or transition");
      done.recover_on(stream);
      done.wait(stream);
    }
    return recording;
  }

  /// @brief Record eager completion only; graph lifetimes protect captured uses through retirement.
  template <typename Function>
  void submit(cudaStream_t stream, Function&& function) {
    submit(stream, begin(stream), function);
  }

  template <typename Function>
  void submit(cudaStream_t stream,
              const curf::detail::CaptureInfo& recording,
              Function&& function) {
    if (recording.active()) capture.retain(recording);
    try {
      curf::detail::invoke_matx(function);
      cuda_check(cudaGetLastError());
      if (!recording.active()) done.record(stream);
    } catch (...) {
      if (!recording.active()) {
        done.record_nothrow(stream);
        if (done.poisoned && cudaStreamSynchronize(stream) == cudaSuccess) {
          done.poisoned = false;
          done.recorded = false;
        }
      }
      throw;
    }
  }

  /// @brief Wait before replacing allocations or closing; uncertain completion retains ownership.
  void drain() {
    if (capture.live())
      curf::detail::unsupported("Graph references remain; retire graphs and wait for pin release");
    if (done.poisoned) cuda_check(cudaErrorUnknown);
    if (done.recorded) cuda_check(cudaEventSynchronize(done.event));
  }

  /// @brief Keep fixed creation precision while sharing finite formation validation/dispatch.
  template <typename T, typename G>
  void update(const DLTensor* profiles,
              const DLTensor* positions,
              const DLTensor* references,
              const DLTensor* weights,
              double spacing,
              double origin,
              double frequency,
              bool subtract,
              cudaStream_t stream) {
    const auto recording = begin(stream);
    auto target = tensor();
    auto request = curf::detail::backprojection_request<T, G>(profiles,
                                                              positions,
                                                              references,
                                                              weights,
                                                              regular ? &grid : nullptr,
                                                              &target,
                                                              spacing,
                                                              origin,
                                                              frequency,
                                                              stream,
                                                              true,
                                                              regular ? nullptr : &lattice);
    request.height_verified = !regular;
    if (subtract && !subtraction_allowed)
      curf::detail::unsupported("Subtraction is unavailable after scrolling until reset");
    const auto prepared =
        curf::detail::prepare_backprojection_profile<T, G>(options,
                                                           request,
                                                           stream,
                                                           subtract || weights != nullptr);
    const auto count = request.profiles.n0;
    if (subtract && count) {
      const auto bytes = curf::detail::checked_span_multiply(count, sizeof(T));
      if (!negative_weights || negative_weights->capacity < bytes) {
        if (recording.active())
          curf::detail::unsupported("Warm removal-weight capacity eagerly before capture");
        drain();
        curf::detail::reserve(negative_weights, bytes, matx::MATX_DEVICE_MEMORY);
      }
    }
    submit(stream, recording, [&] {
      if (subtract && count) {
        auto negative =
            matx::detail::tensor_impl_t<T, 1>(static_cast<T*>(negative_weights->data),
                                              cuda::std::array<matx::index_t, 1>{count});
        if (weights) {
          auto original = matx::detail::tensor_impl_t<T, 1>(
              static_cast<T*>(request.weights.data),
              cuda::std::array<matx::index_t, 1>{count},
              cuda::std::array<matx::index_t, 1>{request.weights.s0});
          (negative = -original).run(stream);
        } else {
          (negative = T{-1}).run(stream);
        }
        request.weights = {negative_weights->data, count, 1, 1, 0, {0, 0, true}};
      }
      curf::detail::launch_backprojection_profile<T, G>(options, request, prepared, stream);
    });
  }

  template <typename T>
  void update_two_leg(const DLTensor* profiles,
                      const DLTensor* tx,
                      const DLTensor* rx,
                      const DLTensor* references,
                      const DLTensor* weights,
                      double spacing,
                      double origin,
                      double frequency,
                      bool subtract,
                      cudaStream_t stream) {
    using namespace curf::detail;
    const auto recording = begin(stream);
    if (subtract && !subtraction_allowed)
      unsupported("Subtraction is unavailable after scrolling until reset");
    const auto target = tensor();
    const auto request = backprojection_request<T, double>(profiles,
                                                           tx,
                                                           references,
                                                           weights,
                                                           regular ? &grid : nullptr,
                                                           &target,
                                                           spacing,
                                                           origin,
                                                           frequency,
                                                           stream,
                                                           true,
                                                           regular ? nullptr : &lattice);
    const auto receiver = receiver_view(rx, request);
    const curf_backprojection_config config{model, backend, minimum_leg_range};
    validate_two_leg_request(config, request);
    submit(stream, recording, [&] {
      launch_two_leg_backprojection<T>(config,
                                       request,
                                       receiver,
                                       stream,
                                       subtract ? TwoLegOutput::Subtract : TwoLegOutput::Add);
    });
  }

  /// @brief Materialize retained point ownership using MatX's strided tensor copy.
  template <typename G>
  void copy_points(const curf::detail::PointView& source, cudaStream_t stream) {
    const std::array<std::int64_t, 3> extents{source.rows, source.columns, 3};
    const auto bytes = curf::detail::compact_storage_bytes(extents, sizeof(G));
    points = std::make_unique<Allocation>(bytes, matx::MATX_DEVICE_MEMORY);
    auto destination = matx::detail::tensor_impl_t<G, 3>(
        static_cast<G*>(points->data),
        cuda::std::array<matx::index_t, 3>{source.rows, source.columns, 3});
    auto input = matx::detail::tensor_impl_t<G, 3>(
        const_cast<G*>(static_cast<const G*>(source.data)),
        cuda::std::array<matx::index_t, 3>{source.rows, source.columns, 3},
        cuda::std::array<matx::index_t, 3>{source.row_stride,
                                           source.column_stride,
                                           source.axis_stride});
    matx::copy(destination, input, matx::cudaExecutor{stream});
    lattice = {points->data,
               source.rows,
               source.columns,
               source.columns * 3,
               3,
               1,
               source.bits,
               {0, 0, true}};
  }

  /// @brief Exchange prepared geometry/image state after draining the old resource generation.
  void replace(curf_backprojection_accumulator& prepared) noexcept {
    using std::swap;
    swap(grid, prepared.grid);
    swap(frame, prepared.frame);
    swap(lattice, prepared.lattice);
    swap(regular, prepared.regular);
    swap(shape, prepared.shape);
    swap(strides, prepared.strides);
    swap(image, prepared.image);
    swap(points, prepared.points);
    swap(scroll_scratch, prepared.scroll_scratch);
    swap(done.event, prepared.done.event);
    swap(done.recorded, prepared.done.recorded);
    swap(done.poisoned, prepared.done.poisoned);
    swap(done.recorded_stream, prepared.done.recorded_stream);
    swap(done.recorded_thread, prepared.done.recorded_thread);
    subtraction_allowed = true;
  }

  /// @brief Use MatX slices and retained staging to avoid overlapping in-place row copies.
  template <typename T>
  void scroll(std::int64_t rows, cudaStream_t stream) {
    if (!scroll_scratch) {
      drain();
      scroll_scratch = std::make_unique<Allocation>(image->capacity, matx::MATX_DEVICE_MEMORY);
    }
    auto descriptor = tensor();
    auto current = image_view<T>(curf::detail::tensor_view(&descriptor, 2, kDLComplex, sample * 2));
    auto staged = matx::detail::tensor_impl_t<cuda::std::complex<T>, 2>(
        static_cast<cuda::std::complex<T>*>(scroll_scratch->data),
        cuda::std::array<matx::index_t, 2>{shape[0], shape[1]});
    auto overlap = matx::slice(staged, {0, 0}, {shape[0] - rows, shape[1]});
    matx::copy(overlap,
               matx::slice(current, {rows, 0}, {shape[0], shape[1]}),
               matx::cudaExecutor{stream});
    auto fresh = matx::slice(staged, {shape[0] - rows, 0}, {shape[0], shape[1]});
    (fresh = cuda::std::complex<T>{0}).run(stream);
    matx::copy(current, staged, matx::cudaExecutor{stream});
  }

  /// @brief Copy through MatX to support the same injective layouts as finite formation.
  template <typename T>
  void copy(const curf::detail::TensorView& input,
            const curf::detail::TensorView& output,
            cudaStream_t stream) {
    auto destination_view = image_view<T>(output);
    matx::copy(destination_view, image_view<T>(input), matx::cudaExecutor{stream});
  }

  /// @brief Clear in place; no image allocation is needed for reset or observation.
  template <typename T>
  void clear(cudaStream_t stream) {
    auto source = tensor();
    auto view = image_view<T>(curf::detail::tensor_view(&source, 2, kDLComplex, sample * 2));
    (view = cuda::std::complex<T>{0}).run(stream);
  }
};

namespace {
  /// @brief Require a live owner before inspecting any retained metadata.
  curf_backprojection_accumulator& live(curf_backprojection_accumulator* owner) {
    if (!owner) throw std::invalid_argument("Accumulator handle is null");
    return *owner;
  }

}  // namespace

namespace curf::detail {
  /// @brief Dispatch creation-bound sample and geometry precision.
  void backprojection_accumulator_update(curf_backprojection_accumulator* owner,
                                         const DLTensor* profiles,
                                         const DLTensor* positions,
                                         const DLTensor* rx,
                                         const DLTensor* references,
                                         const DLTensor* weights,
                                         double spacing,
                                         double origin,
                                         double frequency,
                                         bool subtract,
                                         cudaStream_t stream) {
    auto& state = live(owner);
    if (state.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX) {
      if (!rx) throw std::invalid_argument("Explicit Tx/Rx requires receiver geometry");
      if (state.sample == 64)
        state.update_two_leg<double>(profiles,
                                     positions,
                                     rx,
                                     references,
                                     weights,
                                     spacing,
                                     origin,
                                     frequency,
                                     subtract,
                                     stream);
      else
        state.update_two_leg<float>(profiles,
                                    positions,
                                    rx,
                                    references,
                                    weights,
                                    spacing,
                                    origin,
                                    frequency,
                                    subtract,
                                    stream);
      return;
    }
    if (rx) throw std::invalid_argument("Midpoint formation takes no receiver geometry");
    if (state.sample == 64)
      state.update<double, double>(profiles,
                                   positions,
                                   references,
                                   weights,
                                   spacing,
                                   origin,
                                   frequency,
                                   subtract,
                                   stream);
    else if (state.geometry == 64)
      state.update<float, double>(profiles,
                                  positions,
                                  references,
                                  weights,
                                  spacing,
                                  origin,
                                  frequency,
                                  subtract,
                                  stream);
    else
      state.update<float, float>(profiles,
                                 positions,
                                 references,
                                 weights,
                                 spacing,
                                 origin,
                                 frequency,
                                 subtract,
                                 stream);
  }
  void backprojection_accumulator_defer_close(curf_backprojection_accumulator** owner) {
    if (!owner) throw std::invalid_argument("Accumulator handle storage is null");
    if (*owner) {
      // Do not inspect the borrowed last stream: callers may already have completed/destroyed
      // it. The owned event and graph token are sufficient to establish retirement on the worker.
      auto* state = std::exchange(*owner, nullptr);
      state->capture.defer(&state->retirement);
    }
  }

  void backprojection_accumulator_create(const curf_image_grid* grid,
                                         curf_precision sample,
                                         curf_precision geometry,
                                         curf_backprojection_backend backend,
                                         cudaStream_t stream,
                                         curf_backprojection_accumulator** output,
                                         const curf_midpoint_options* options,
                                         curf_backprojection_model model,
                                         double minimum_leg_range) {
    if (!output) throw std::invalid_argument("Accumulator output handle is null");
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = curf_image_grid_validate(grid, &diagnostic);
    if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
    curf::detail::validate_precision(sample);
    curf::detail::validate_precision(geometry);
    if (geometry < sample) throw std::invalid_argument("Geometry cannot be coarser than samples");
    curf::detail::check_stream_context(stream);
    curf::detail::reject_capture(stream);
    curf_midpoint_options controls{};
    if (model == CURF_BACKPROJECTION_EFFECTIVE_CENTER) {
      if (minimum_leg_range != 0)
        throw std::invalid_argument("Midpoint formation takes no leg bound");
      controls = options ? *options : midpoint_preset(backend);
      validate_midpoint_options(controls);
      validate_midpoint_height(controls.height_mode, grid, {}, stream);
    } else if (model == CURF_BACKPROJECTION_EXPLICIT_TX_RX) {
      if (geometry != 64) unsupported("Explicit Tx/Rx requires float64 geometry");
      validate_two_leg_config(*grid, {model, backend, minimum_leg_range});
    } else {
      throw std::invalid_argument("Unknown accumulator propagation model");
    }
    curf::detail::invoke_matx([&] {
      auto state = std::make_unique<curf_backprojection_accumulator>(grid,
                                                                     grid->frame,
                                                                     grid->rows,
                                                                     grid->columns,
                                                                     sample,
                                                                     geometry,
                                                                     backend,
                                                                     controls,
                                                                     model,
                                                                     minimum_leg_range);
      state->submit(stream, [&] {
        if (sample == 64)
          state->clear<double>(stream);
        else
          state->clear<float>(stream);
      });
      *output = state.release();
    });
  }

  void backprojection_accumulator_wait_for_graph_retirement(
      const curf_backprojection_accumulator* owner) {
    if (!owner) throw std::invalid_argument("Accumulator is null");
    owner->capture.wait();
  }

  void backprojection_accumulator_close(curf_backprojection_accumulator** owner) {
    if (!owner) throw std::invalid_argument("Accumulator handle storage is null");
    if (!*owner) return;
    curf::detail::ContextScope scope((*owner)->context);
    (*owner)->drain();
    delete *owner;
    *owner = nullptr;
  }

  void backprojection_accumulator_copy_image(curf_backprojection_accumulator* owner,
                                             const DLTensor* image,
                                             cudaStream_t stream) {
    auto& state = live(owner);
    const auto recording = state.begin(stream);
    const auto output = tensor_view(image, 2, kDLComplex, state.sample * 2);
    if (output.n0 != state.shape[0] || output.n1 != state.shape[1])
      throw std::invalid_argument("Snapshot shape differs from the retained image");
    const auto source = state.tensor();
    const auto input = tensor_view(&source, 2, kDLComplex, state.sample * 2);
    disjoint(input, output);
    state.submit(stream, recording, [&] {
      if (state.sample == 64)
        state.copy<double>(input, output, stream);
      else
        state.copy<float>(input, output, stream);
    });
  }

  void backprojection_accumulator_reset(curf_backprojection_accumulator* owner,
                                        cudaStream_t stream) {
    auto& state = live(owner);
    if (curf::detail::capture_info(stream).active() && !state.subtraction_allowed)
      curf::detail::unsupported("Reset after scrolling requires an eager host-state transition");
    state.submit(stream, [&] {
      if (state.sample == 64)
        state.clear<double>(stream);
      else
        state.clear<float>(stream);
    });
    state.subtraction_allowed = true;
  }

  void backprojection_accumulator_get_grid(const curf_backprojection_accumulator* owner,
                                           curf_image_grid* grid) {
    if (!owner || !grid) throw std::invalid_argument("Accumulator/grid output is null");
    if (!owner->regular)
      curf::detail::unsupported("Explicit-point geometry has no regular-grid descriptor");
    *grid = owner->grid;
  }

  void backprojection_accumulator_create_points(const DLTensor* points,
                                                const curf_coordinate_frame* frame,
                                                curf_precision sample,
                                                curf_precision geometry,
                                                curf_backprojection_backend backend,
                                                cudaStream_t stream,
                                                curf_backprojection_accumulator** output,
                                                const curf_midpoint_options* options,
                                                curf_backprojection_model model,
                                                double minimum_leg_range) {
    if (!output) throw std::invalid_argument("Accumulator output handle is null");
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = curf_coordinate_frame_validate(frame, &diagnostic);
    if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
    curf::detail::validate_precision(sample);
    curf::detail::validate_precision(geometry);
    if (geometry < sample) throw std::invalid_argument("Geometry cannot be coarser than samples");
    curf::detail::check_stream_context(stream);
    curf::detail::reject_capture(stream);
    const auto view = curf::detail::point_view(points, geometry);
    curf_midpoint_options controls{};
    if (model == CURF_BACKPROJECTION_EFFECTIVE_CENTER) {
      if (minimum_leg_range != 0)
        throw std::invalid_argument("Midpoint formation takes no leg bound");
      controls = options ? *options : midpoint_preset(backend);
      validate_midpoint_options(controls);
      validate_midpoint_height(controls.height_mode, nullptr, view, stream);
    } else if (model == CURF_BACKPROJECTION_EXPLICIT_TX_RX) {
      validate_two_leg_points(view, {model, backend, minimum_leg_range});
    } else {
      throw std::invalid_argument("Unknown accumulator propagation model");
    }
    curf::detail::invoke_matx([&] {
      auto state = std::make_unique<curf_backprojection_accumulator>(nullptr,
                                                                     *frame,
                                                                     view.rows,
                                                                     view.columns,
                                                                     sample,
                                                                     geometry,
                                                                     backend,
                                                                     controls,
                                                                     model,
                                                                     minimum_leg_range);
      state->submit(stream, [&] {
        if (geometry == 64)
          state->copy_points<double>(view, stream);
        else
          state->copy_points<float>(view, stream);
        if (sample == 64)
          state->clear<double>(stream);
        else
          state->clear<float>(stream);
      });
      *output = state.release();
    });
  }

  void backprojection_accumulator_get_info(const curf_backprojection_accumulator* owner,
                                           curf_backprojection_accumulator_info* info) {
    if (!owner || !info) throw std::invalid_argument("Accumulator/info output is null");
    const auto flags = (owner->regular ? CURF_ACCUMULATOR_REGULAR_GRID : 0) |
                       (owner->subtraction_allowed ? CURF_ACCUMULATOR_SUBTRACTION_ALLOWED : 0) |
                       (owner->capture.live() ? CURF_ACCUMULATOR_CAPTURE_REFERENCES : 0);
    *info = {owner->sample,
             owner->geometry,
             owner->model,
             owner->backend,
             owner->minimum_leg_range,
             flags,
             owner->shape[0],
             owner->shape[1],
             owner->frame};
  }

  void backprojection_accumulator_get_midpoint_options(const curf_backprojection_accumulator* owner,
                                                       curf_midpoint_options* options) {
    if (!owner || !options) throw std::invalid_argument("Accumulator/options output is null");
    if (owner->model == CURF_BACKPROJECTION_EXPLICIT_TX_RX)
      unsupported("Explicit Tx/Rx has no midpoint options");
    *options = owner->options;
  }

  void backprojection_accumulator_replace_grid(curf_backprojection_accumulator* owner,
                                               const curf_image_grid* grid,
                                               cudaStream_t stream) {
    auto& state = live(owner);
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = curf_image_grid_validate(grid, &diagnostic);
    if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
    state.begin(stream, false);
    if (state.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX) {
      if (state.backend != CURF_BACKPROJECTION_DIRECT_FP64)
        unsupported("Anchored Tx/Rx requires fixed accumulator geometry");
      validate_two_leg_config(*grid, {state.model, state.backend, state.minimum_leg_range});
    } else {
      validate_midpoint_height(state.options.height_mode, grid, {}, stream);
    }
    curf::detail::invoke_matx([&] {
      curf_backprojection_accumulator prepared(grid,
                                               grid->frame,
                                               grid->rows,
                                               grid->columns,
                                               state.sample,
                                               state.geometry,
                                               state.backend,
                                               state.options,
                                               state.model,
                                               state.minimum_leg_range);
      prepared.submit(stream, [&] {
        if (state.sample == 64)
          prepared.clear<double>(stream);
        else
          prepared.clear<float>(stream);
      });
      state.drain();
      state.replace(prepared);
    });
  }

  void backprojection_accumulator_replace_points(curf_backprojection_accumulator* owner,
                                                 const DLTensor* points,
                                                 const curf_coordinate_frame* frame,
                                                 cudaStream_t stream) {
    auto& state = live(owner);
    if (state.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX &&
        state.backend != CURF_BACKPROJECTION_DIRECT_FP64)
      unsupported("Anchored Tx/Rx requires fixed accumulator geometry");
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = curf_coordinate_frame_validate(frame, &diagnostic);
    if (status != CURF_SUCCESS) throw curf::Error(status, diagnostic);
    state.begin(stream, false);
    const auto view = curf::detail::point_view(points, state.geometry);
    if (state.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX)
      validate_two_leg_points(view, {state.model, state.backend, state.minimum_leg_range});
    else
      validate_midpoint_height(state.options.height_mode, nullptr, view, stream);
    curf::detail::invoke_matx([&] {
      curf_backprojection_accumulator prepared(nullptr,
                                               *frame,
                                               view.rows,
                                               view.columns,
                                               state.sample,
                                               state.geometry,
                                               state.backend,
                                               state.options,
                                               state.model,
                                               state.minimum_leg_range);
      prepared.submit(stream, [&] {
        if (state.geometry == 64)
          prepared.copy_points<double>(view, stream);
        else
          prepared.copy_points<float>(view, stream);
        if (state.sample == 64)
          prepared.clear<double>(stream);
        else
          prepared.clear<float>(stream);
      });
      state.drain();
      state.replace(prepared);
    });
  }

  void backprojection_accumulator_scroll_rows(curf_backprojection_accumulator* owner,
                                              std::int64_t rows,
                                              cudaStream_t stream) {
    auto& state = live(owner);
    curf::detail::reject_capture(stream);
    if (!state.regular) curf::detail::unsupported("Explicit-point geometry cannot scroll");
    if (rows < 0 || rows >= state.shape[0])
      throw std::invalid_argument("Scroll must be zero or smaller than the row count");
    auto advanced = state.grid;
    for (int i = 0; i < 3; ++i) {
      advanced.origin_m[i] += static_cast<double>(rows) * advanced.row_step_m[i];
      if (!std::isfinite(advanced.origin_m[i]))
        throw std::invalid_argument("Scrolled origin is not finite");
    }
    if (state.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX) {
      if (state.backend != CURF_BACKPROJECTION_DIRECT_FP64)
        unsupported("Anchored Tx/Rx requires fixed accumulator geometry");
      validate_two_leg_config(advanced, {state.model, state.backend, state.minimum_leg_range});
    }
    state.submit(stream, [&] {
      if (!rows) return;
      if (state.sample == 64)
        state.scroll<double>(rows, stream);
      else
        state.scroll<float>(rows, stream);
    });
    if (rows) {
      state.grid = advanced;
      state.subtraction_allowed = false;
    }
  }

  void backprojection_accumulator_image_requirements(const curf_backprojection_accumulator* owner,
                                                     curf_tensor_requirements* output,
                                                     std::int64_t* shape,
                                                     std::uint64_t capacity) {
    if (!owner) throw std::invalid_argument("Accumulator handle is null");
    const DLDataType dtype{kDLComplex, static_cast<std::uint8_t>(owner->sample * 2), 1};
    const auto region = curf::detail::metadata_region_for(std::span(owner, 1));
    auto prepared = curf::detail::prepare_tensor_requirements(dtype,
                                                              owner->shape,
                                                              owner->sample / 4,
                                                              owner->sample / 4,
                                                              output,
                                                              shape,
                                                              capacity,
                                                              std::span(&region, 1));
    prepared.publish();
  }
}  // namespace curf::detail
