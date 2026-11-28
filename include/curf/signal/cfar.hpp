// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_CFAR_HPP_
#define CURF_SIGNAL_CFAR_HPP_

#include <array>
#include <memory>
#include <span>

#include "curf/signal/cfar.h"
#include "curf/signal/sparse.hpp"

namespace curf::signal {
  using CfarStencil = curf_cfar_stencil;
  using CfarCalibrationInfo = curf_cfar_calibration_info;

  enum class CfarMethod : std::uint32_t {
    ca = CURF_CFAR_CA,
    go = CURF_CFAR_GO,
    so = CURF_CFAR_SO,
    os = CURF_CFAR_OS
  };
  enum class BoundaryMode : std::uint32_t {
    clipped = CURF_CFAR_CLIPPED,
    circular = CURF_CFAR_CIRCULAR
  };
  enum class CfarTableFormat : std::uint32_t {
    native = CURF_CFAR_NATIVE_TABLE,
    holoscan = CURF_CFAR_HOLOSCAN_TABLE,
    holoscan_legacy = CURF_CFAR_HOLOSCAN_LEGACY_TABLE
  };

  constexpr CfarStencil make_cfar_stencil_1d(CfarMethod method,
                                             BoundaryMode boundary,
                                             std::int64_t extent,
                                             std::int64_t guard,
                                             std::int64_t training,
                                             std::int64_t os_rank = 0) {
    return {static_cast<std::uint32_t>(method),
            1,
            static_cast<std::uint32_t>(boundary),
            {extent, 0},
            {guard, 0},
            {training, 0},
            os_rank};
  }

  constexpr CfarStencil make_cfar_stencil_2d(CfarMethod method,
                                             std::array<std::int64_t, 2> extent,
                                             std::array<std::int64_t, 2> guard,
                                             std::array<std::int64_t, 2> training,
                                             std::int64_t os_rank = 0) {
    return {static_cast<std::uint32_t>(method),
            2,
            CURF_CFAR_CLIPPED,
            {extent[0], extent[1]},
            {guard[0], guard[1]},
            {training[0], training[1]},
            os_rank};
  }

  struct CfarFitOptions {
    std::int64_t independent_looks = 1;
    double relative_error = 0.10;
    double confidence = 0.95;
    std::uint64_t trials = 0;
    std::uint64_t seed = CURF_CFAR_DEFAULT_SEED;
  };

  inline CfarCalibrationInfo plan_cfar_calibration(const CfarStencil& stencil,
                                                   double pfa,
                                                   const CfarFitOptions& fit = {}) {
    check_contract();
    CfarCalibrationInfo result{};
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(curf_cfar_plan(&stencil,
                                         fit.independent_looks,
                                         pfa,
                                         fit.relative_error,
                                         fit.confidence,
                                         fit.trials,
                                         fit.seed,
                                         &result,
                                         &error),
                          error);
    return result;
  }

  /** Immutable prepared coefficients. Retain through queued calls and graph retirement.
   * Destroy or close on the original CUDA context. */
  class CfarCalibration {
   public:
    CfarCalibration() = default;

    [[nodiscard]] static CfarCalibration prepare(const CfarStencil& stencil,
                                                 double pfa,
                                                 const CfarFitOptions& fit = {},
                                                 cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      curf_cfar_calibration* result = nullptr;
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cfar_prepare(&stencil,
                                              fit.independent_looks,
                                              pfa,
                                              fit.relative_error,
                                              fit.confidence,
                                              fit.trials,
                                              fit.seed,
                                              stream,
                                              &result,
                                              &error),
                            error);
      return CfarCalibration(result);
    }

    [[nodiscard]] static CfarCalibration import(const CfarStencil& stencil,
                                                std::span<const double> coefficients,
                                                std::int64_t independent_looks = 1,
                                                CfarTableFormat format = CfarTableFormat::native,
                                                cudaStream_t stream = cudaStreamPerThread) {
      check_contract();
      curf_cfar_calibration* result = nullptr;
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cfar_import(&stencil,
                                             independent_looks,
                                             static_cast<std::uint32_t>(format),
                                             coefficients.data(),
                                             coefficients.size(),
                                             stream,
                                             &result,
                                             &error),
                            error);
      return CfarCalibration(result);
    }

    [[nodiscard]] CfarCalibrationInfo info() const {
      check_contract();
      CfarCalibrationInfo result{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cfar_get(get(), &result, nullptr, &error), error);
      return result;
    }

    /// Borrow the computed host coefficients in native table order.
    [[nodiscard]] std::span<const double> coefficients() const {
      check_contract();
      CfarCalibrationInfo result{};
      const double* values = nullptr;
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cfar_get(get(), &result, &values, &error), error);
      return {values, result.coefficients};
    }

    void close() {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      const curf_status status = curf_cfar_destroy(owner_.get(), &error);
      // A CUDA runtime diagnostic means the free was attempted and consumed the handle.
      if (status == CURF_SUCCESS || error.domain == CURF_ERROR_DOMAIN_CUDA_RUNTIME)
        static_cast<void>(owner_.release());
      curf::detail::checked(status, error);
    }

    explicit operator bool() const noexcept { return owner_ != nullptr; }

    [[nodiscard]] const curf_cfar_calibration* get() const noexcept { return owner_.get(); }

   private:
    struct Delete {
      void operator()(curf_cfar_calibration* handle) const noexcept {
        static_cast<void>(curf_cfar_destroy(handle, nullptr));
      }
    };

    explicit CfarCalibration(curf_cfar_calibration* handle) : owner_(handle) {}
    std::unique_ptr<curf_cfar_calibration, Delete> owner_;
  };

  struct CfarRequirements {
    TensorRequirements grid, cell_status, coordinates, written_count, overflow, status, diagnostic;
  };

  /** For range–Doppler cascades, use dimensions = 2 and axis = -1. The sparse
   * coordinates and collection metadata apply to the cascade, and each of its
   * four optional outputs uses the returned diagnostic requirements.
   */
  template <typename T>
  CfarRequirements cfar_requirements(const TensorInput& power,
                                     std::uint32_t dimensions,
                                     std::int32_t axis = -1,
                                     std::int64_t capacity = 0) {
    const auto& input = power.tensor();
    detail::check_real_type<T>(input);
    curf_cfar_requirements result{};
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(curf_cfar_requirements_query(&input,
                                                       dimensions,
                                                       axis,
                                                       capacity,
                                                       &result,
                                                       nullptr,
                                                       0,
                                                       &error),
                          error);
    const auto size =
        result.grid.ndim + result.coordinates.ndim + result.status.ndim + result.diagnostic.ndim;
    std::vector<std::int64_t> storage(size);
    curf::detail::checked(curf_cfar_requirements_query(&input,
                                                       dimensions,
                                                       axis,
                                                       capacity,
                                                       &result,
                                                       storage.data(),
                                                       storage.size(),
                                                       &error),
                          error);
    auto shape = std::span(storage);
    const auto grid = shape.first(result.grid.ndim);
    shape = shape.subspan(grid.size());
    const auto coordinates = shape.first(result.coordinates.ndim);
    shape = shape.subspan(coordinates.size());
    const auto batch = shape.first(result.status.ndim);
    const auto rows = shape.subspan(batch.size());
    using sparse_detail::requirements;
    return {requirements(result.grid, grid),
            requirements(result.cell_status, grid),
            requirements(result.coordinates, coordinates),
            requirements(result.written_count, batch),
            requirements(result.overflow, batch),
            requirements(result.status, batch),
            requirements(result.diagnostic, rows)};
  }

  /// Output roles for prepared or one-shot CFAR. Omit any unused diagnostics.
  struct CfarOutputs {
    TensorOutput thresholds{}, noise{}, margin{}, cell_status{};
    TensorOutput coordinates{}, written_count{}, overflow{}, status{};
    TensorOutput sparse_thresholds{}, sparse_noise{}, sparse_margin{};
  };

  struct CfarOptions {
    std::int32_t axis = -1;  ///< Negative axes count from the end in 1D. Use -1 for 2D.
    std::span<const std::int64_t> peak_radii{};
    DetectionOrdering ordering = DetectionOrdering::scan_order;
    PartialResults partial = PartialResults::require_complete;
  };

  namespace cfar_detail {
    inline const std::int64_t* peak_radii(std::span<const std::int64_t> radii, std::uint32_t rank) {
      if (radii.empty()) return nullptr;
      if (radii.size() != rank)
        curf::detail::argument_error("cfar", "Peak radii must match the CFAR grid rank");
      return radii.data();
    }
  }  // namespace cfar_detail

  template <typename T>
  void cfar(const TensorInput& power,
            const CfarCalibration& calibration,
            const CfarOutputs& outputs,
            const CfarOptions& options = {},
            cudaStream_t stream = cudaStreamPerThread) {
    const auto& input = power.tensor();
    detail::check_real_type<T>(input);
    const auto* radii =
        options.peak_radii.empty()
            ? nullptr
            : cfar_detail::peak_radii(options.peak_radii, calibration.info().stencil.dimensions);
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(curf_cfar(&input,
                                    calibration.get(),
                                    options.axis,
                                    outputs.thresholds.get(),
                                    outputs.noise.get(),
                                    outputs.margin.get(),
                                    outputs.cell_status.get(),
                                    outputs.coordinates.get(),
                                    outputs.written_count.get(),
                                    outputs.overflow.get(),
                                    outputs.status.get(),
                                    outputs.sparse_thresholds.get(),
                                    outputs.sparse_noise.get(),
                                    outputs.sparse_margin.get(),
                                    radii,
                                    static_cast<std::uint32_t>(options.ordering),
                                    static_cast<std::uint32_t>(options.partial),
                                    stream,
                                    &error),
                          error);
  }

  namespace cfar_detail {
    template <typename T>
    void with_threshold(const TensorInput& power,
                        double scalar,
                        const DLTensor* map,
                        std::uint32_t dimensions,
                        const CfarOutputs& outputs,
                        const CfarOptions& options,
                        cudaStream_t stream) {
      const auto& input = power.tensor();
      detail::check_real_type<T>(input);
      if (outputs.noise.get() || outputs.sparse_noise.get())
        curf::detail::argument_error("cfar_with_threshold",
                                     "Supplied-threshold detection has no noise output");
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_cfar_with_threshold(&input,
                                                     scalar,
                                                     map,
                                                     dimensions,
                                                     options.axis,
                                                     outputs.thresholds.get(),
                                                     outputs.margin.get(),
                                                     outputs.cell_status.get(),
                                                     outputs.coordinates.get(),
                                                     outputs.written_count.get(),
                                                     outputs.overflow.get(),
                                                     outputs.status.get(),
                                                     outputs.sparse_thresholds.get(),
                                                     outputs.sparse_margin.get(),
                                                     peak_radii(options.peak_radii, dimensions),
                                                     static_cast<std::uint32_t>(options.ordering),
                                                     static_cast<std::uint32_t>(options.partial),
                                                     stream,
                                                     &error),
                            error);
    }
  }  // namespace cfar_detail

  /// Use one absolute power threshold in every cell. Omit both noise outputs.
  template <typename T>
  void cfar_with_threshold(const TensorInput& power,
                           double threshold,
                           std::uint32_t dimensions,
                           const CfarOutputs& outputs,
                           const CfarOptions& options = {},
                           cudaStream_t stream = cudaStreamPerThread) {
    cfar_detail::with_threshold<T>(power, threshold, nullptr, dimensions, outputs, options, stream);
  }

  /// Use a threshold map matching the power tensor's logical shape and dtype.
  template <typename T>
  void cfar_with_threshold(const TensorInput& power,
                           const TensorInput& threshold_map,
                           std::uint32_t dimensions,
                           const CfarOutputs& outputs,
                           const CfarOptions& options = {},
                           cudaStream_t stream = cudaStreamPerThread) {
    cfar_detail::with_threshold<T>(power,
                                   0,
                                   &threshold_map.tensor(),
                                   dimensions,
                                   outputs,
                                   options,
                                   stream);
  }

  template <typename T>
  void cfar_thresholds(const TensorInput& power,
                       const CfarCalibration& calibration,
                       const TensorOutput& thresholds,
                       const TensorOutput& noise,
                       const TensorOutput& margin,
                       const TensorOutput& cell_status,
                       const TensorOutput& status,
                       std::int32_t axis = -1,
                       cudaStream_t stream = cudaStreamPerThread) {
    cfar<T>(power,
            calibration,
            {.thresholds = thresholds,
             .noise = noise,
             .margin = margin,
             .cell_status = cell_status,
             .status = status},
            {.axis = axis},
            stream);
  }

  template <typename T>
  void cfar_thresholds(const TensorInput& power,
                       const CfarCalibration& calibration,
                       const TensorOutput& thresholds,
                       std::int32_t axis = -1,
                       cudaStream_t stream = cudaStreamPerThread) {
    cfar_thresholds<T>(power, calibration, thresholds, {}, {}, {}, {}, axis, stream);
  }

  template <typename T>
  void cfar_detect(const TensorInput& power,
                   const CfarCalibration& calibration,
                   const TensorOutput& coordinates,
                   const TensorOutput& written_count,
                   const TensorOutput& overflow,
                   const TensorOutput& status,
                   std::int32_t axis = -1,
                   DetectionOrdering ordering = DetectionOrdering::scan_order,
                   PartialResults partial = PartialResults::require_complete,
                   cudaStream_t stream = cudaStreamPerThread) {
    cfar<T>(power,
            calibration,
            {.coordinates = coordinates,
             .written_count = written_count,
             .overflow = overflow,
             .status = status},
            {.axis = axis, .ordering = ordering, .partial = partial},
            stream);
  }

  /** Prepare temporary calibration, run CFAR, and synchronize the stream
   * before releasing the calibration. Use prepared cfar() for async execution.
   */
  template <typename T>
  void cfar_calibrated(const TensorInput& power,
                       const CfarStencil& stencil,
                       double pfa,
                       const CfarOutputs& outputs,
                       const CfarOptions& options = {},
                       const CfarFitOptions& fit = {},
                       cudaStream_t stream = cudaStreamPerThread) {
    const auto& input = power.tensor();
    detail::check_real_type<T>(input);
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(
        curf_cfar_calibrated(&input,
                             &stencil,
                             fit.independent_looks,
                             pfa,
                             fit.relative_error,
                             fit.confidence,
                             fit.trials,
                             fit.seed,
                             options.axis,
                             outputs.thresholds.get(),
                             outputs.noise.get(),
                             outputs.margin.get(),
                             outputs.cell_status.get(),
                             outputs.coordinates.get(),
                             outputs.written_count.get(),
                             outputs.overflow.get(),
                             outputs.status.get(),
                             outputs.sparse_thresholds.get(),
                             outputs.sparse_noise.get(),
                             outputs.sparse_margin.get(),
                             cfar_detail::peak_radii(options.peak_radii, stencil.dimensions),
                             static_cast<std::uint32_t>(options.ordering),
                             static_cast<std::uint32_t>(options.partial),
                             stream,
                             &error),
        error);
  }

  struct CfarCascadeOutputs {
    TensorOutput coordinates{}, written_count{}, overflow{}, status{};
    TensorOutput range_thresholds{}, range_noise{}, doppler_thresholds{}, doppler_noise{};
  };

  struct CfarCascadeOptions {
    std::span<const std::int64_t> peak_radii{};
    DetectionOrdering ordering = DetectionOrdering::scan_order;
    PartialResults partial = PartialResults::require_complete;
  };

  template <typename T>
  void cfar_detect_range_doppler(const TensorInput& power,
                                 const CfarCalibration& range,
                                 const CfarCalibration& doppler,
                                 const CfarCascadeOutputs& outputs,
                                 const CfarCascadeOptions& options = {},
                                 cudaStream_t stream = cudaStreamPerThread) {
    const auto& input = power.tensor();
    detail::check_real_type<T>(input);
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(curf_cfar_cascade(&input,
                                            range.get(),
                                            doppler.get(),
                                            &outputs.coordinates.tensor(),
                                            &outputs.written_count.tensor(),
                                            &outputs.overflow.tensor(),
                                            &outputs.status.tensor(),
                                            outputs.range_thresholds.get(),
                                            outputs.range_noise.get(),
                                            outputs.doppler_thresholds.get(),
                                            outputs.doppler_noise.get(),
                                            cfar_detail::peak_radii(options.peak_radii, 2),
                                            static_cast<std::uint32_t>(options.ordering),
                                            static_cast<std::uint32_t>(options.partial),
                                            stream,
                                            &error),
                          error);
  }

  /** Prepare both temporary calibrations, run the cascade, and synchronize
   * the stream before releasing them. Use the prepared overload for async execution.
   */
  template <typename T>
  void cfar_detect_range_doppler(const TensorInput& power,
                                 const CfarStencil& range,
                                 const CfarStencil& doppler,
                                 double range_pfa,
                                 double doppler_pfa,
                                 const CfarCascadeOutputs& outputs,
                                 const CfarCascadeOptions& options = {},
                                 const CfarFitOptions& fit = {},
                                 cudaStream_t stream = cudaStreamPerThread) {
    const auto& input = power.tensor();
    detail::check_real_type<T>(input);
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(
        curf_cfar_cascade_calibrated(&input,
                                     &range,
                                     &doppler,
                                     fit.independent_looks,
                                     range_pfa,
                                     doppler_pfa,
                                     fit.relative_error,
                                     fit.confidence,
                                     fit.trials,
                                     fit.seed,
                                     &outputs.coordinates.tensor(),
                                     &outputs.written_count.tensor(),
                                     &outputs.overflow.tensor(),
                                     &outputs.status.tensor(),
                                     outputs.range_thresholds.get(),
                                     outputs.range_noise.get(),
                                     outputs.doppler_thresholds.get(),
                                     outputs.doppler_noise.get(),
                                     cfar_detail::peak_radii(options.peak_radii, 2),
                                     static_cast<std::uint32_t>(options.ordering),
                                     static_cast<std::uint32_t>(options.partial),
                                     stream,
                                     &error),
        error);
  }
}  // namespace curf::signal
#endif
