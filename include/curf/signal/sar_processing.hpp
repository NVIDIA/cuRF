// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked C++ conveniences over the shared C SAR implementation.
 */

#ifndef CURF_INCLUDE_CURF_SIGNAL_SAR_HPP_
#define CURF_INCLUDE_CURF_SIGNAL_SAR_HPP_

#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "curf/abi.hpp"
#include "curf/coordinates/image_grid.hpp"
#include "curf/detail/generated_requirements.hpp"
#include "curf/error.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/fft.hpp"
#include "curf/signal/sar.h"
#include "curf/signal/window.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::coordinates {

  /// @brief Alias the C profile-bin spacing/origin/carrier record.
  using SarRangeProfileSampling = ::curf_sar_range_profile_sampling;

  /**
   * @brief Derive range-bin coordinates from ascending uniform frequencies, in Hz and metres.
   * @param first First stored frequency in hertz.
   * @param step Positive uniform frequency increment in hertz.
   * @param n Positive stored frequency count.
   * @param k Explicit transform length, at least n.
   * @throws Error On invalid sampling; std::runtime_error on C contract mismatch.
   * @see curf_derive_sar_range_sampling
   */
  inline SarRangeProfileSampling derive_sar_range_sampling(double first,
                                                           double step,
                                                           std::int64_t n,
                                                           std::int64_t k) {
    check_contract();
    SarRangeProfileSampling result{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_derive_sar_range_sampling(&result, first, step, n, k, &error);
    if (status != CURF_SUCCESS) {
      throw Error(status, error);
    }
    return result;
  }
}  // namespace curf::coordinates

namespace curf::signal {
  /// @brief Zero samples outside each device pulse's half-open [begin, end) FX interval.
  inline void mask_sar_fx(const TensorOutput& history,
                          const TensorInput& valid_intervals,
                          cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_sar_mask_fx(history.get(), valid_intervals.get(), stream, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /// @brief Remove a spatial carrier in cycles per sample while preserving phase at the reference.
  inline void center_sar_spatial_carrier(const TensorOutput& image,
                                         std::int64_t reference_row,
                                         std::int64_t reference_column,
                                         double row_cycles,
                                         double column_cycles,
                                         cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_sar_center_spatial_carrier(image.get(),
                                                        reference_row,
                                                        reference_column,
                                                        row_cycles,
                                                        column_cycles,
                                                        stream,
                                                        &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /// @brief Explicit formation profile; see curf_backproject for arithmetic and domain limits.
  enum class BackprojectionBackend : std::uint32_t {
    direct_fp64 = CURF_BACKPROJECTION_DIRECT_FP64,
    direct_mixed = CURF_BACKPROJECTION_DIRECT_MIXED,
    direct_fp64_phase_lut = CURF_BACKPROJECTION_DIRECT_FP64_PHASE_LUT,
    direct_mixed_phase_lut = CURF_BACKPROJECTION_DIRECT_MIXED_PHASE_LUT,
    direct_fp32 = CURF_BACKPROJECTION_DIRECT_FP32,
    direct_fp32_phase_lut = CURF_BACKPROJECTION_DIRECT_FP32_PHASE_LUT,
    direct_compensated_phase_lut = CURF_BACKPROJECTION_DIRECT_COMPENSATED_PHASE_LUT,
    /// Experimental build opt-in for eager fresh-image formation.
    block_taylor_expanded_fused = CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED,
    /// Experimental build opt-in for eager fresh-image formation.
    block_taylor_expanded_fused_phase_lut_vectorized =
        CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED_PHASE_LUT_VECTORIZED,
    block_taylor_two_leg_fp64 = CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64,
    block_taylor_fast = CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST
  };

  enum class BackprojectionModel : curf_backprojection_model {
    effective_center = CURF_BACKPROJECTION_EFFECTIVE_CENTER,
    explicit_tx_rx = CURF_BACKPROJECTION_EXPLICIT_TX_RX
  };

  struct BackprojectionConfig {
    BackprojectionModel model;
    BackprojectionBackend backend;
    double minimum_leg_range_m = 0;
  };

  namespace detail {
    template <typename T>
    void compress(const DLTensor& input,
                  const DLTensor* taps,
                  const DLTensor& output,
                  const curf_window_spec* spec,
                  std::int64_t length,
                  FftNormalization normalization,
                  cudaStream_t stream) {
      check_contract();
      check_complex_type<T>(input);
      check_complex_type<T>(output);
      if (taps) {
        check_real_type<T>(*taps);
      }
      curf_error error = CURF_ERROR_INIT;
      const auto status =
          curf_sar_range_compress(&input,
                                  taps,
                                  &output,
                                  spec,
                                  length,
                                  static_cast<curf_fft_normalization>(normalization),
                                  stream,
                                  &error);
      if (status != CURF_SUCCESS) {
        throw Error(status, error);
      }
    }
  }  // namespace detail

  /**
   * @brief Own the compact profile allocation requirements returned by the two-pass C query.
   * @tparam T Complex component precision, float or double, checked against input dtype.
   * @param input Complex [B...,pulses,N] metadata; payload contents are not read.
   * @param length Transform length K>=N; zero selects N.
   * @throws Error On invalid metadata; std::runtime_error on contract mismatch.
   * @throws std::bad_alloc If shape metadata cannot be allocated.
   */
  template <typename T>
  TensorRequirements sar_range_compress_requirements(const TensorInput& input,
                                                     std::int64_t length = 0) {
    check_contract();
    const auto& input_tensor = input.tensor();
    detail::check_complex_type<T>(input_tensor);
    return curf::detail::generated_query([&](curf_tensor_requirements* record,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_sar_range_compress_requirements(&input_tensor,
                                                  record,
                                                  shape,
                                                  capacity,
                                                  length,
                                                  error);
    });
  }

  /**
   * @brief Own compact complex image allocation requirements for the given grid.
   * @tparam T Image component precision, float or double.
   * @throws Error On invalid metadata; std::runtime_error on contract mismatch.
   * @throws std::bad_alloc If shape metadata cannot be allocated.
   */
  template <typename T>
  TensorRequirements backproject_requirements(const coordinates::ImageGrid& grid) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    check_contract();
    constexpr auto precision =
        std::is_same_v<T, float> ? CURF_PRECISION_FLOAT32 : CURF_PRECISION_FLOAT64;
    return curf::detail::generated_query([&](curf_tensor_requirements* record,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_backproject_requirements(&grid.c_record(),
                                           record,
                                           shape,
                                           capacity,
                                           precision,
                                           error);
    });
  }

  /**
   * @brief Own image requirements inferred only from explicit point metadata.
   * @tparam T Image component precision, float or double.
   * @tparam TGeom Explicit point component precision, at least as wide as T.
   * @details Uses the same two-pass protocol and full complex alignment as regular-grid sizing.
   */
  template <typename T, typename TGeom = double>
  TensorRequirements backproject_requirements(const TensorInput& sample_points) {
    check_contract();
    const auto& sample_points_tensor = sample_points.tensor();
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    static_assert(sizeof(TGeom) >= sizeof(T));
    check_contract();
    detail::check_real_type<TGeom>(sample_points_tensor);
    constexpr auto precision =
        std::is_same_v<T, float> ? CURF_PRECISION_FLOAT32 : CURF_PRECISION_FLOAT64;
    return curf::detail::generated_query([&](curf_tensor_requirements* record,
                                             std::int64_t* shape,
                                             std::uint64_t capacity,
                                             curf_error* error) {
      return curf_backproject_points_requirements(&sample_points_tensor,
                                                  record,
                                                  shape,
                                                  capacity,
                                                  precision,
                                                  error);
    });
  }

  /**
   * @brief Enqueue rectangular, unpadded compression with backward normalization.
   * @tparam T Sample/image component type, float or double.
   * @see curf_sar_range_compress
   * @throws Error On validation/submission failure; std::runtime_error on contract mismatch.
   * @note Payloads are borrowed until CUDA completion; this call performs no completion wait.
   */
  template <typename T>
  void sar_range_compress(const TensorInput& input,
                          const TensorOutput& output,
                          cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& input_tensor = input.tensor();
    const auto& output_tensor = output.tensor();
    detail::compress<T>(input_tensor,
                        nullptr,
                        output_tensor,
                        nullptr,
                        0,
                        FftNormalization::backward,
                        stream);
  }

  /**
   * @brief Enqueue compression with generated-window, padding and normalization controls.
   * @tparam T Sample/image component type, float or double.
   * @see curf_sar_range_compress
   * @throws Error On validation/submission failure; std::runtime_error on contract mismatch.
   * @note Payloads are borrowed until CUDA completion; this call performs no completion wait.
   */
  template <typename T>
  void sar_range_compress(const TensorInput& input,
                          const TensorOutput& output,
                          const WindowSpec& window,
                          std::int64_t length,
                          FftNormalization normalization,
                          cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& input_tensor = input.tensor();
    const auto& output_tensor = output.tensor();
    detail::compress<T>(input_tensor,
                        nullptr,
                        output_tensor,
                        &window.c_record(),
                        length,
                        normalization,
                        stream);
  }

  /**
   * @brief Enqueue compression with supplied real taps, preserving their scale.
   * @tparam T Sample/image component type, float or double.
   * @see curf_sar_range_compress
   * @throws Error On validation/submission failure; std::runtime_error on contract mismatch.
   * @note Payloads are borrowed until CUDA completion; this call performs no completion wait.
   */
  template <typename T>
  void sar_range_compress(const TensorInput& input,
                          const TensorInput& taps,
                          const TensorOutput& output,
                          std::int64_t length,
                          FftNormalization normalization,
                          cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& input_tensor = input.tensor();
    const auto& taps_tensor = taps.tensor();
    const auto& output_tensor = output.tensor();
    detail::compress<T>(input_tensor,
                        &taps_tensor,
                        output_tensor,
                        nullptr,
                        length,
                        normalization,
                        stream);
  }

  /**
   * @brief Enqueue regular-grid formation with a separately chosen propagation model and backend.
   * @param rx Required for explicit Tx/Rx and null for an effective phase centre.
   * @param weights Optional real sample-precision pulse weights.
   * @see curf_backproject_configured
   */
  template <typename T, typename TGeom = double>
  void backproject(const TensorInput& profiles,
                   const TensorInput& tx_or_center,
                   const TensorInput& rx,
                   const TensorInput& references,
                   const coordinates::ImageGrid& grid,
                   const TensorOutput& image,
                   double spacing,
                   double origin,
                   double frequency,
                   BackprojectionConfig config,
                   const TensorInput& weights = nullptr,
                   cudaStream_t stream = cudaStreamPerThread) {
    static_assert((std::is_same_v<T, float> || std::is_same_v<T, double>) &&
                  (std::is_same_v<TGeom, float> || std::is_same_v<TGeom, double>) &&
                  sizeof(TGeom) >= sizeof(T));
    check_contract();
    const auto& profile_tensor = profiles.tensor();
    const auto& tx_tensor = tx_or_center.tensor();
    const auto* rx_tensor = rx.get();
    const auto& reference_tensor = references.tensor();
    const auto& image_tensor = image.tensor();
    const auto* weight_tensor = weights.get();
    detail::check_complex_type<T>(profile_tensor);
    detail::check_real_type<TGeom>(tx_tensor);
    if (rx_tensor) detail::check_real_type<TGeom>(*rx_tensor);
    detail::check_real_type<TGeom>(reference_tensor);
    detail::check_complex_type<T>(image_tensor);
    if (weight_tensor) detail::check_real_type<T>(*weight_tensor);
    const curf_backprojection_config controls{
        static_cast<curf_backprojection_model>(config.model),
        static_cast<curf_backprojection_backend>(config.backend),
        config.minimum_leg_range_m};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_backproject_configured(&profile_tensor,
                                                    &tx_tensor,
                                                    rx_tensor,
                                                    &reference_tensor,
                                                    weight_tensor,
                                                    &grid.c_record(),
                                                    &image_tensor,
                                                    spacing,
                                                    origin,
                                                    frequency,
                                                    &controls,
                                                    stream,
                                                    &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Configured formation on explicit Cartesian points.
   * Optional weights follow the configuration, as in the configured affine-grid overload.
   */
  template <typename T, typename TGeom = double>
  void backproject(const TensorInput& profiles,
                   const TensorInput& tx_or_center,
                   const TensorInput& rx,
                   const TensorInput& references,
                   const TensorInput& points,
                   const coordinates::CoordinateFrame& frame,
                   const TensorOutput& image,
                   double spacing,
                   double origin,
                   double frequency,
                   BackprojectionConfig config,
                   const TensorInput& weights = nullptr,
                   cudaStream_t stream = cudaStreamPerThread) {
    static_assert((std::is_same_v<T, float> || std::is_same_v<T, double>) &&
                  (std::is_same_v<TGeom, float> || std::is_same_v<TGeom, double>) &&
                  sizeof(TGeom) >= sizeof(T));
    check_contract();
    const auto& profile_tensor = profiles.tensor();
    const auto& tx_tensor = tx_or_center.tensor();
    const auto* rx_tensor = rx.get();
    const auto& reference_tensor = references.tensor();
    const auto& point_tensor = points.tensor();
    detail::check_real_type<TGeom>(point_tensor);
    const auto& image_tensor = image.tensor();
    const auto* weight_tensor = weights.get();
    detail::check_complex_type<T>(profile_tensor);
    detail::check_real_type<TGeom>(tx_tensor);
    if (rx_tensor) detail::check_real_type<TGeom>(*rx_tensor);
    detail::check_real_type<TGeom>(reference_tensor);
    detail::check_complex_type<T>(image_tensor);
    if (weight_tensor) detail::check_real_type<T>(*weight_tensor);
    const curf_backprojection_config controls{
        static_cast<curf_backprojection_model>(config.model),
        static_cast<curf_backprojection_backend>(config.backend),
        config.minimum_leg_range_m};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_backproject_points_configured(&profile_tensor,
                                                           &tx_tensor,
                                                           rx_tensor,
                                                           &reference_tensor,
                                                           weight_tensor,
                                                           &point_tensor,
                                                           &frame.c_record(),
                                                           &image_tensor,
                                                           spacing,
                                                           origin,
                                                           frequency,
                                                           &controls,
                                                           stream,
                                                           &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /// @brief Effective-centre controls independent of the legacy backend presets.
  using MidpointOptions = curf_midpoint_options;

  namespace detail {
    template <typename T, typename TGeom = double>
    void backproject(const DLTensor& profiles,
                     const DLTensor& positions,
                     const DLTensor& references,
                     const DLTensor* weights,
                     const coordinates::ImageGrid& grid,
                     const DLTensor& image,
                     double spacing,
                     double origin,
                     double frequency,
                     auto backend,
                     cudaStream_t stream = cudaStreamPerThread) {
      static_assert((std::is_same_v<T, float> || std::is_same_v<T, double>) &&
                    (std::is_same_v<TGeom, float> || std::is_same_v<TGeom, double>) &&
                    sizeof(TGeom) >= sizeof(T));
      check_contract();
      detail::check_complex_type<T>(profiles);
      detail::check_complex_type<T>(image);
      detail::check_real_type<TGeom>(positions);
      detail::check_real_type<TGeom>(references);
      if (weights) {
        detail::check_real_type<T>(*weights);
      }
      curf_error error = CURF_ERROR_INIT;
      const auto status = [&] {
        if constexpr (std::is_same_v<decltype(backend), MidpointOptions>) {
          return curf_backproject_with_midpoint_options(&profiles,
                                                        &positions,
                                                        &references,
                                                        weights,
                                                        &grid.c_record(),
                                                        &image,
                                                        spacing,
                                                        origin,
                                                        frequency,
                                                        &backend,
                                                        stream,
                                                        &error);
        } else {
          return curf_backproject(&profiles,
                                  &positions,
                                  &references,
                                  weights,
                                  &grid.c_record(),
                                  &image,
                                  spacing,
                                  origin,
                                  frequency,
                                  static_cast<curf_backprojection_backend>(backend),
                                  stream,
                                  &error);
        }
      }();
      if (status != CURF_SUCCESS) {
        throw Error(status, error);
      }
    }
  }  // namespace detail

  /**
   * @brief Enqueue a fresh SAR image with unit pulse weights.
   * @tparam T Sample/image component type, float or double.
   * @tparam TGeom Geometry precision, default double, at least as wide as T.
   * @see curf_backproject
   * @throws Error On validation/submission failure; std::runtime_error on contract mismatch.
   * @note Payloads are borrowed until CUDA completion; this call performs no completion wait.
   */
  template <typename T, typename TGeom = double>
  void backproject(const TensorInput& profiles,
                   const TensorInput& positions,
                   const TensorInput& references,
                   const coordinates::ImageGrid& grid,
                   const TensorOutput& image,
                   double spacing,
                   double origin,
                   double frequency,
                   BackprojectionBackend backend,
                   cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& profiles_tensor = profiles.tensor();
    const auto& positions_tensor = positions.tensor();
    const auto& references_tensor = references.tensor();
    const auto& image_tensor = image.tensor();
    detail::backproject<T, TGeom>(profiles_tensor,
                                  positions_tensor,
                                  references_tensor,
                                  nullptr,
                                  grid,
                                  image_tensor,
                                  spacing,
                                  origin,
                                  frequency,
                                  backend,
                                  stream);
  }

  /**
   * @brief Enqueue a fresh SAR image with supplied sample-precision pulse weights.
   * @tparam T Sample/image component type, float or double.
   * @tparam TGeom Geometry precision, default double, at least as wide as T.
   * @see curf_backproject
   * @throws Error On validation/submission failure; std::runtime_error on contract mismatch.
   * @note Payloads are borrowed until CUDA completion; this call performs no completion wait.
   */
  template <typename T, typename TGeom = double>
  void backproject(const TensorInput& profiles,
                   const TensorInput& positions,
                   const TensorInput& references,
                   const TensorInput& weights,
                   const coordinates::ImageGrid& grid,
                   const TensorOutput& image,
                   double spacing,
                   double origin,
                   double frequency,
                   BackprojectionBackend backend,
                   cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& profiles_tensor = profiles.tensor();
    const auto& positions_tensor = positions.tensor();
    const auto& references_tensor = references.tensor();
    const auto& weights_tensor = weights.tensor();
    const auto& image_tensor = image.tensor();
    detail::backproject<T, TGeom>(profiles_tensor,
                                  positions_tensor,
                                  references_tensor,
                                  &weights_tensor,
                                  grid,
                                  image_tensor,
                                  spacing,
                                  origin,
                                  frequency,
                                  backend,
                                  stream);
  }

  namespace detail {
    /// @brief Preserve explicit C++ precision checks before generic point-geometry dispatch.
    template <typename T, typename TGeom>
    void backproject_points(const DLTensor& profiles,
                            const DLTensor& positions,
                            const DLTensor& references,
                            const DLTensor* weights,
                            const DLTensor& points,
                            const coordinates::CoordinateFrame& frame,
                            const DLTensor& image,
                            double spacing,
                            double origin,
                            double frequency,
                            auto backend,
                            cudaStream_t stream) {
      static_assert(sizeof(TGeom) >= sizeof(T));
      check_contract();
      check_complex_type<T>(profiles);
      check_complex_type<T>(image);
      check_real_type<TGeom>(positions);
      check_real_type<TGeom>(references);
      check_real_type<TGeom>(points);
      if (weights) check_real_type<T>(*weights);
      curf_error error = CURF_ERROR_INIT;
      const auto status = [&] {
        if constexpr (std::is_same_v<decltype(backend), MidpointOptions>) {
          return curf_backproject_points_with_midpoint_options(&profiles,
                                                               &positions,
                                                               &references,
                                                               weights,
                                                               &points,
                                                               &frame.c_record(),
                                                               &image,
                                                               spacing,
                                                               origin,
                                                               frequency,
                                                               &backend,
                                                               stream,
                                                               &error);
        } else {
          return curf_backproject_points(&profiles,
                                         &positions,
                                         &references,
                                         weights,
                                         &points,
                                         &frame.c_record(),
                                         &image,
                                         spacing,
                                         origin,
                                         frequency,
                                         static_cast<curf_backprojection_backend>(backend),
                                         stream,
                                         &error);
        }
      }();
      if (status != CURF_SUCCESS) throw Error(status, error);
    }
  }  // namespace detail

  /** @brief Form a fresh image at borrowed points[H,W,3] with unit pulse weights. */
  template <typename T, typename TGeom = double>
  void backproject(const TensorInput& profiles,
                   const TensorInput& positions,
                   const TensorInput& references,
                   const TensorInput& points,
                   const coordinates::CoordinateFrame& frame,
                   const TensorOutput& image,
                   double spacing,
                   double origin,
                   double frequency,
                   BackprojectionBackend backend,
                   cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& profiles_tensor = profiles.tensor();
    const auto& positions_tensor = positions.tensor();
    const auto& references_tensor = references.tensor();
    const auto& points_tensor = points.tensor();
    const auto& image_tensor = image.tensor();
    detail::backproject_points<T, TGeom>(profiles_tensor,
                                         positions_tensor,
                                         references_tensor,
                                         nullptr,
                                         points_tensor,
                                         frame,
                                         image_tensor,
                                         spacing,
                                         origin,
                                         frequency,
                                         backend,
                                         stream);
  }

  /** @brief Form a fresh image at borrowed points[H,W,3] with supplied pulse weights. */
  template <typename T, typename TGeom = double>
  void backproject(const TensorInput& profiles,
                   const TensorInput& positions,
                   const TensorInput& references,
                   const TensorInput& weights,
                   const TensorInput& points,
                   const coordinates::CoordinateFrame& frame,
                   const TensorOutput& image,
                   double spacing,
                   double origin,
                   double frequency,
                   BackprojectionBackend backend,
                   cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& profiles_tensor = profiles.tensor();
    const auto& positions_tensor = positions.tensor();
    const auto& references_tensor = references.tensor();
    const auto& weights_tensor = weights.tensor();
    const auto& points_tensor = points.tensor();
    const auto& image_tensor = image.tensor();
    detail::backproject_points<T, TGeom>(profiles_tensor,
                                         positions_tensor,
                                         references_tensor,
                                         &weights_tensor,
                                         points_tensor,
                                         frame,
                                         image_tensor,
                                         spacing,
                                         origin,
                                         frequency,
                                         backend,
                                         stream);
  }

  /** @brief Form fresh midpoint images using independent MatX controls. */
  template <typename T, typename TGeom = double>
  void backproject(const TensorInput& profiles,
                   const TensorInput& positions,
                   const TensorInput& references,
                   const coordinates::ImageGrid& grid,
                   const TensorOutput& image,
                   double spacing,
                   double origin,
                   double frequency,
                   MidpointOptions options,
                   cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& profiles_tensor = profiles.tensor();
    const auto& positions_tensor = positions.tensor();
    const auto& references_tensor = references.tensor();
    const auto& image_tensor = image.tensor();
    detail::backproject<T, TGeom>(profiles_tensor,
                                  positions_tensor,
                                  references_tensor,
                                  nullptr,
                                  grid,
                                  image_tensor,
                                  spacing,
                                  origin,
                                  frequency,
                                  options,
                                  stream);
  }

  template <typename T, typename TGeom = double>
  void backproject(const TensorInput& profiles,
                   const TensorInput& positions,
                   const TensorInput& references,
                   const TensorInput& weights,
                   const coordinates::ImageGrid& grid,
                   const TensorOutput& image,
                   double spacing,
                   double origin,
                   double frequency,
                   MidpointOptions options,
                   cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& profiles_tensor = profiles.tensor();
    const auto& positions_tensor = positions.tensor();
    const auto& references_tensor = references.tensor();
    const auto& weights_tensor = weights.tensor();
    const auto& image_tensor = image.tensor();
    detail::backproject<T, TGeom>(profiles_tensor,
                                  positions_tensor,
                                  references_tensor,
                                  &weights_tensor,
                                  grid,
                                  image_tensor,
                                  spacing,
                                  origin,
                                  frequency,
                                  options,
                                  stream);
  }

  template <typename T, typename TGeom = double>
  void backproject(const TensorInput& profiles,
                   const TensorInput& positions,
                   const TensorInput& references,
                   const TensorInput& points,
                   const coordinates::CoordinateFrame& frame,
                   const TensorOutput& image,
                   double spacing,
                   double origin,
                   double frequency,
                   MidpointOptions options,
                   cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& profiles_tensor = profiles.tensor();
    const auto& positions_tensor = positions.tensor();
    const auto& references_tensor = references.tensor();
    const auto& points_tensor = points.tensor();
    const auto& image_tensor = image.tensor();
    detail::backproject_points<T, TGeom>(profiles_tensor,
                                         positions_tensor,
                                         references_tensor,
                                         nullptr,
                                         points_tensor,
                                         frame,
                                         image_tensor,
                                         spacing,
                                         origin,
                                         frequency,
                                         options,
                                         stream);
  }

  template <typename T, typename TGeom = double>
  void backproject(const TensorInput& profiles,
                   const TensorInput& positions,
                   const TensorInput& references,
                   const TensorInput& weights,
                   const TensorInput& points,
                   const coordinates::CoordinateFrame& frame,
                   const TensorOutput& image,
                   double spacing,
                   double origin,
                   double frequency,
                   MidpointOptions options,
                   cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& profiles_tensor = profiles.tensor();
    const auto& positions_tensor = positions.tensor();
    const auto& references_tensor = references.tensor();
    const auto& weights_tensor = weights.tensor();
    const auto& points_tensor = points.tensor();
    const auto& image_tensor = image.tensor();
    detail::backproject_points<T, TGeom>(profiles_tensor,
                                         positions_tensor,
                                         references_tensor,
                                         &weights_tensor,
                                         points_tensor,
                                         frame,
                                         image_tensor,
                                         spacing,
                                         origin,
                                         frequency,
                                         options,
                                         stream);
  }

}  // namespace curf::signal
#endif  // CURF_INCLUDE_CURF_SIGNAL_SAR_HPP_
