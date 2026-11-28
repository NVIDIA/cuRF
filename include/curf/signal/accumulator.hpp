// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Header-only C++ owner for persistent configurable backprojection.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_ACCUMULATOR_HPP_
#define CURF_INCLUDE_CURF_SIGNAL_ACCUMULATOR_HPP_

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include <memory>
#include <type_traits>
#include <vector>

#include "curf/abi.hpp"
#include "curf/detail/generated_requirements.hpp"
#include "curf/error.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/accumulator.h"
#include "curf/signal/sar_processing.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::signal {

  /// @brief Independent host snapshot of geometry mode, shape/frame and retained choices.
  using BackprojectionAccumulatorInfo = ::curf_backprojection_accumulator_info;

  /**
   * @brief Move-only owner of one evolving SAR image with caller-managed pulse history.
   * @tparam T Sample/image component precision (float or double).
   * @tparam TGeom Geometry component precision, at least as wide as T.
   *
   * MatX forms each pulse tile in the selected compute mode and combines contributions
   * with the retained image in its storage type.
   * Methods serialize GPU uses across streams; host calls must not race. Keep the bound CUDA
   * context alive through resource retirement. Destruction is nonthrowing and hands off cleanup
   * without waiting for external graph destruction, including during an unfinished capture.
   * Graphs retain numerical storage until retirement. Explicit close reports observed errors and
   * preserves ownership when retirement is pending; use it before context teardown.
   */
  template <typename T, typename TGeom = double>
  class BackprojectionAccumulator {
    static_assert((std::is_same_v<T, float> || std::is_same_v<T, double>) &&
                  (std::is_same_v<TGeom, float> || std::is_same_v<TGeom, double>) &&
                  sizeof(TGeom) >= sizeof(T));

   public:
    /** @brief Copy grid metadata and create an empty image using an explicit numerical backend. */
    BackprojectionAccumulator(const coordinates::ImageGrid& grid,
                              BackprojectionBackend backend,
                              cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      curf_backprojection_accumulator* owner = nullptr;
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_backprojection_accumulator_create(&grid.c_record(),
                                                 &owner,
                                                 sizeof(T) * 8,
                                                 sizeof(TGeom) * 8,
                                                 static_cast<curf_backprojection_backend>(backend),
                                                 stream,
                                                 &error),
          error);
      owner_.reset(owner);
    }

    /** @brief Create a fixed-grid image bound to the supplied propagation configuration. */
    BackprojectionAccumulator(const coordinates::ImageGrid& grid,
                              BackprojectionConfig config,
                              cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      const curf_backprojection_config controls{
          static_cast<curf_backprojection_model>(config.model),
          static_cast<curf_backprojection_backend>(config.backend),
          config.minimum_leg_range_m};
      curf_backprojection_accumulator* owner = nullptr;
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_backprojection_accumulator_create_configured(&grid.c_record(),
                                                                              &owner,
                                                                              sizeof(T) * 8,
                                                                              sizeof(TGeom) * 8,
                                                                              &controls,
                                                                              stream,
                                                                              &error),
                            error);
      owner_.reset(owner);
    }

    /** @brief Create an image owning a copy of the configured explicit points. */
    BackprojectionAccumulator(const TensorInput& points,
                              const coordinates::CoordinateFrame& frame,
                              BackprojectionConfig config,
                              cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      const auto& points_tensor = points.tensor();
      detail::check_real_type<TGeom>(points_tensor);
      const curf_backprojection_config controls{
          static_cast<curf_backprojection_model>(config.model),
          static_cast<curf_backprojection_backend>(config.backend),
          config.minimum_leg_range_m};
      curf_backprojection_accumulator* owner = nullptr;
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_backprojection_accumulator_create_points_configured(&points_tensor,
                                                                   &frame.c_record(),
                                                                   &owner,
                                                                   sizeof(T) * 8,
                                                                   sizeof(TGeom) * 8,
                                                                   &controls,
                                                                   stream,
                                                                   &error),
          error);
      owner_.reset(owner);
    }

    /** @brief Copy explicit geometry and construct an empty image; no regular grid is invented. */
    BackprojectionAccumulator(const TensorInput& points,
                              const coordinates::CoordinateFrame& frame,
                              BackprojectionBackend backend,
                              cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      const auto& points_tensor = points.tensor();
      detail::check_real_type<TGeom>(points_tensor);
      curf_backprojection_accumulator* owner = nullptr;
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_backprojection_accumulator_create_points(
                                &points_tensor,
                                &frame.c_record(),
                                &owner,
                                sizeof(T) * 8,
                                sizeof(TGeom) * 8,
                                static_cast<curf_backprojection_backend>(backend),
                                stream,
                                &error),
                            error);
      owner_.reset(owner);
    }

    /** @brief Create a retained effective-centre image using explicit MatX controls. */
    BackprojectionAccumulator(const coordinates::ImageGrid& grid,
                              MidpointOptions options,
                              cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      curf_backprojection_accumulator* owner = nullptr;
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_backprojection_accumulator_create_with_midpoint_options(&grid.c_record(),
                                                                       &owner,
                                                                       sizeof(T) * 8,
                                                                       sizeof(TGeom) * 8,
                                                                       &options,
                                                                       stream,
                                                                       &error),
          error);
      owner_.reset(owner);
    }

    BackprojectionAccumulator(const TensorInput& points,
                              const coordinates::CoordinateFrame& frame,
                              MidpointOptions options,
                              cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      const auto& points_tensor = points.tensor();
      detail::check_real_type<TGeom>(points_tensor);
      curf_backprojection_accumulator* owner = nullptr;
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_backprojection_accumulator_create_points_with_midpoint_options(&points_tensor,
                                                                              &frame.c_record(),
                                                                              &owner,
                                                                              sizeof(T) * 8,
                                                                              sizeof(TGeom) * 8,
                                                                              &options,
                                                                              stream,
                                                                              &error),
          error);
      owner_.reset(owner);
    }

    MidpointOptions midpoint_options() const {
      MidpointOptions options{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_backprojection_accumulator_get_midpoint_options(native_handle(), &options, &error),
          error);
      return options;
    }

    /** @brief Hand off resource ownership without throwing; close explicitly to observe errors. */
    ~BackprojectionAccumulator() = default;
    /** @brief Transfer ownership; the source becomes closed. */
    BackprojectionAccumulator(BackprojectionAccumulator&&) noexcept = default;
    /** @brief Retire this image and transfer ownership; the source becomes closed. */
    BackprojectionAccumulator& operator=(BackprojectionAccumulator&&) noexcept = default;
    BackprojectionAccumulator(const BackprojectionAccumulator&) = delete;
    BackprojectionAccumulator& operator=(const BackprojectionAccumulator&) = delete;

    /** @brief Borrow the opaque handle; never close or mutate it concurrently with this owner. */
    curf_backprojection_accumulator* native_handle() const {
      check_contract();
      if (!owner_) {
        curf::detail::argument_error("BackprojectionAccumulator", "The image owner is closed");
      }
      return owner_.get();
    }

    /** @brief Await acknowledgement after retiring all external graph references; may block. */
    void wait_for_graph_retirement() const {
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_backprojection_accumulator_wait_for_graph_retirement(native_handle(), &error),
          error);
    }

    /** @brief Drain and release; repeated close is a no-op, failure preserves ownership. */
    void close() {
      check_contract();
      auto* raw = owner_.get();
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_backprojection_accumulator_close(&raw, &error), error);
      static_cast<void>(owner_.release());
    }

    /** @brief Snapshot the copied regular-grid metadata without waiting for image completion. */
    coordinates::ImageGrid grid() const {
      curf_image_grid grid{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_backprojection_accumulator_get_grid(native_handle(), &grid, &error),
          error);
      return coordinates::ImageGrid(grid);
    }

    /** @brief Query same-precision caller image storage using the current grid. */
    TensorRequirements image_requirements() const {
      return curf::detail::generated_query([&](curf_tensor_requirements* record,
                                               std::int64_t* shape,
                                               std::uint64_t capacity,
                                               curf_error* error) {
        return curf_backprojection_accumulator_image_requirements(native_handle(),
                                                                  record,
                                                                  shape,
                                                                  capacity,
                                                                  error);
      });
    }

    /** @brief Snapshot shape/frame/mode without waiting for GPU completion. */
    BackprojectionAccumulatorInfo info() const {
      BackprojectionAccumulatorInfo metadata{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_backprojection_accumulator_get_info(native_handle(), &metadata, &error),
          error);
      return metadata;
    }

    /** @brief Replace geometry and clear; previously queued snapshots retain their old meaning. */
    void replace_grid(const coordinates::ImageGrid& grid,
                      cudaStream_t stream = cudaStreamPerThread) {
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_backprojection_accumulator_replace_grid(native_handle(),
                                                                         &grid.c_record(),
                                                                         stream,
                                                                         &error),
                            error);
    }

    /** @brief Own a copy of new explicit points/frame and clear the image. */
    void replace_grid(const TensorInput& points,
                      const coordinates::CoordinateFrame& frame,
                      cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      const auto& points_tensor = points.tensor();
      detail::check_real_type<TGeom>(points_tensor);
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_backprojection_accumulator_replace_points(native_handle(),
                                                                           &points_tensor,
                                                                           &frame.c_record(),
                                                                           stream,
                                                                           &error),
                            error);
    }

    /** @brief Advance whole rows on regular grids; zero is a no-op, new rows are empty. */
    void scroll_rows(std::int64_t rows, cudaStream_t stream = cudaStreamPerThread) {
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(
          curf_backprojection_accumulator_scroll_rows(native_handle(), rows, stream, &error),
          error);
    }

    /** @brief Add a pulse batch using effective-centre positions. */
    void add_pulses(const TensorInput& profiles,
                    const TensorInput& tx_or_center,
                    const TensorInput& references,
                    double spacing,
                    double origin,
                    double frequency,
                    cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      update(false,
             profiles.tensor(),
             tx_or_center.tensor(),
             references.tensor(),
             nullptr,
             spacing,
             origin,
             frequency,
             stream,
             nullptr);
    }

    /** @brief Add a pulse batch using effective-centre positions and supplied aperture weights. */
    void add_pulses(const TensorInput& profiles,
                    const TensorInput& tx_or_center,
                    const TensorInput& references,
                    double spacing,
                    double origin,
                    double frequency,
                    const TensorInput& weights,
                    cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      update(false,
             profiles.tensor(),
             tx_or_center.tensor(),
             references.tensor(),
             weights.get(),
             spacing,
             origin,
             frequency,
             stream,
             nullptr);
    }

    /** @brief Add a pulse batch using separate Tx/Rx positions. */
    void add_pulses(const TensorInput& profiles,
                    const TensorInput& tx_or_center,
                    const TensorInput& rx,
                    const TensorInput& references,
                    double spacing,
                    double origin,
                    double frequency,
                    cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      update(false,
             profiles.tensor(),
             tx_or_center.tensor(),
             references.tensor(),
             nullptr,
             spacing,
             origin,
             frequency,
             stream,
             rx.get());
    }

    /** @brief Add a pulse batch using separate Tx/Rx positions and supplied aperture weights. */
    void add_pulses(const TensorInput& profiles,
                    const TensorInput& tx_or_center,
                    const TensorInput& rx,
                    const TensorInput& references,
                    double spacing,
                    double origin,
                    double frequency,
                    const TensorInput& weights,
                    cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      update(false,
             profiles.tensor(),
             tx_or_center.tensor(),
             references.tensor(),
             weights.get(),
             spacing,
             origin,
             frequency,
             stream,
             rx.get());
    }

    /** @brief Remove an original pulse batch using effective-centre positions. */
    void subtract_pulses(const TensorInput& profiles,
                         const TensorInput& tx_or_center,
                         const TensorInput& references,
                         double spacing,
                         double origin,
                         double frequency,
                         cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      update(true,
             profiles.tensor(),
             tx_or_center.tensor(),
             references.tensor(),
             nullptr,
             spacing,
             origin,
             frequency,
             stream,
             nullptr);
    }

    /** @brief Remove an original pulse batch using effective-centre positions and supplied aperture
     * weights. */
    void subtract_pulses(const TensorInput& profiles,
                         const TensorInput& tx_or_center,
                         const TensorInput& references,
                         double spacing,
                         double origin,
                         double frequency,
                         const TensorInput& weights,
                         cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      update(true,
             profiles.tensor(),
             tx_or_center.tensor(),
             references.tensor(),
             weights.get(),
             spacing,
             origin,
             frequency,
             stream,
             nullptr);
    }

    /** @brief Remove an original pulse batch using separate Tx/Rx positions. */
    void subtract_pulses(const TensorInput& profiles,
                         const TensorInput& tx_or_center,
                         const TensorInput& rx,
                         const TensorInput& references,
                         double spacing,
                         double origin,
                         double frequency,
                         cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      update(true,
             profiles.tensor(),
             tx_or_center.tensor(),
             references.tensor(),
             nullptr,
             spacing,
             origin,
             frequency,
             stream,
             rx.get());
    }

    /** @brief Remove an original pulse batch using separate Tx/Rx positions and supplied aperture
     * weights. */
    void subtract_pulses(const TensorInput& profiles,
                         const TensorInput& tx_or_center,
                         const TensorInput& rx,
                         const TensorInput& references,
                         double spacing,
                         double origin,
                         double frequency,
                         const TensorInput& weights,
                         cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      update(true,
             profiles.tensor(),
             tx_or_center.tensor(),
             references.tensor(),
             weights.get(),
             spacing,
             origin,
             frequency,
             stream,
             rx.get());
    }

    /** @brief Produce a caller-owned snapshot; storage must survive stream completion. */
    void copy_image(const TensorOutput& image, cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      const auto& image_tensor = image.tensor();
      detail::check_complex_type<T>(image_tensor);
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_backprojection_accumulator_copy_image(native_handle(),
                                                                       &image_tensor,
                                                                       stream,
                                                                       &error),
                            error);
    }

    /** @brief Clear values while retaining geometry and capacity. */
    void reset(cudaStream_t stream = cudaStreamPerThread) {
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_backprojection_accumulator_reset(native_handle(), stream, &error),
                            error);
    }

   private:
    struct Deleter {
      void operator()(curf_backprojection_accumulator* owner) const noexcept {
        static_cast<void>(curf_backprojection_accumulator_defer_close(&owner, nullptr));
      }
    };

    std::unique_ptr<curf_backprojection_accumulator, Deleter> owner_;

    void update(bool subtract,
                const DLTensor& profiles,
                const DLTensor& positions,
                const DLTensor& references,
                const DLTensor* weights,
                double spacing,
                double origin,
                double frequency,
                cudaStream_t stream,
                const DLTensor* rx) {
      check_contract();
      detail::check_complex_type<T>(profiles);
      detail::check_real_type<TGeom>(positions);
      detail::check_real_type<TGeom>(references);
      if (rx) detail::check_real_type<TGeom>(*rx);
      if (weights) {
        detail::check_real_type<T>(*weights);
      }
      curf_error error = CURF_ERROR_INIT;
      const auto operation =
          subtract ? curf_backprojection_accumulator_subtract : curf_backprojection_accumulator_add;
      curf::detail::checked(operation(native_handle(),
                                      &profiles,
                                      &positions,
                                      rx,
                                      &references,
                                      weights,
                                      spacing,
                                      origin,
                                      frequency,
                                      stream,
                                      &error),
                            error);
    }
  };
}  // namespace curf::signal

#endif  // CURF_INCLUDE_CURF_SIGNAL_ACCUMULATOR_HPP_
