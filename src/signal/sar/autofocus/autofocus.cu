// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <matx.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cuda/std/array>
#include <cuda/std/complex>
#include <cuda/std/limits>
#include <limits>
#include <stdexcept>
#include <utility>

#include "common/processing/matx_views.hpp"
#include "common/processing/scalar_controls.hpp"
#include "signal/sar/autofocus/autofocus.hpp"
#include "signal/sar/autofocus/math.hpp"

namespace curf::detail {
  namespace {
    /// @brief Bound finite complex components in double without squaring sample-precision values.
    struct ComponentBound {
      template <typename T>
      __host__ __device__ double operator()(cuda::std::complex<T> value) const {
        const double real = fabs(static_cast<double>(value.real()));
        const double imag = fabs(static_cast<double>(value.imag()));
        if (!cuda::std::isfinite(real) || !cuda::std::isfinite(imag))
          return cuda::std::numeric_limits<double>::infinity();
        return real > imag ? real : imag;
      }
    };

    /// @brief Power-of-two conditioning preserves phase and avoids an unrepresentable scale factor.
    struct ScaleComplex {
      int exponent;

      template <typename T>
      __host__ __device__ cuda::std::complex<T> operator()(cuda::std::complex<T> value) const {
        return {static_cast<T>(scalbn(static_cast<double>(value.real()), exponent)),
                static_cast<T>(scalbn(static_cast<double>(value.imag()), exponent))};
      }
    };

    struct ScaleMetric {
      int exponent;

      __host__ __device__ double operator()(double value) const { return scalbn(value, exponent); }
    };

    /// @brief Reject lost nonzero metrics as well as overflow while restoring original units.
    struct UnrepresentableMetric {
      int exponent;

      __host__ __device__ bool operator()(double value) const {
        const double restored = scalbn(value, exponent);
        return !cuda::std::isfinite(restored) || (value != 0 && restored == 0);
      }
    };

    /// @brief Copy a compact stage result into an optional checked caller view.
    template <typename T, int Rank>
    void publish(T* data, const TensorLayout& output, cudaStream_t stream) {
      if (!data) return;
      cuda::std::array<matx::index_t, Rank> shape{};
      for (int axis = 0; axis < Rank; ++axis) shape[axis] = output.shape[axis];
      const auto source = matx::detail::tensor_impl_t<T, Rank>(data, std::move(shape));
      auto destination = matx_view<T, Rank>(output);
      matx::copy(destination, source, matx::cudaExecutor{stream});
    }

    /// @brief Pack strided roles once, preserve the source PGA mathematics, and publish
    /// selectively.
    template <typename T>
    void run(const DLTensor* image,
             const DLTensor* corrected,
             const DLTensor* phase,
             const DLTensor* sharpness,
             const DLTensor* termination,
             const DLTensor* iterations,
             int axis,
             std::int64_t max_iterations,
             double fraction,
             std::int64_t scatterers,
             double max_span,
             cudaStream_t stream) {
      const auto input = device_layout(image, kDLComplex, sizeof(T) * 16);
      if (input.rank != 2 || axis < 0 || axis > 1 || max_iterations < 1 ||
          max_iterations > std::numeric_limits<std::int32_t>::max() || scatterers < 1 ||
          !std::isfinite(fraction) || fraction <= 0 || fraction > 1 || !(max_span > 0) ||
          std::isnan(max_span) || (!corrected && !phase))
        throw std::invalid_argument("Invalid PGA image, primary outputs, axis or tuning");
      const auto azimuth = input.shape[axis], ranges = input.shape[1 - axis];
      if (azimuth < 2 || ranges < 1)
        throw std::invalid_argument("PGA requires at least two azimuth bins and one range bin");
      if (azimuth > std::numeric_limits<int>::max() || ranges > std::numeric_limits<int>::max())
        unsupported("PGA axes exceed the initial FFT/count profile");
      static_cast<void>(pga::grid_for(input.count, pga::kAutofocusBlock));
      TensorLayout out{}, estimate{}, trace{};
      TensorView reason{}, accepted{};
      std::array<MetadataRegion, 5> regions;
      regions.fill({0, 0, true});
      if (corrected) {
        out = device_layout(corrected, kDLComplex, sizeof(T) * 16);
        if (out.rank != 2 || out.shape[0] != input.shape[0] || out.shape[1] != input.shape[1])
          throw std::invalid_argument("PGA corrected image differs from input shape");
        primary_alias(input, out);
        regions[0] = out.region;
      }
      if (phase) {
        estimate = device_layout(phase, kDLFloat, sizeof(T) * 8);
        if (estimate.rank != 1 || estimate.shape[0] != azimuth)
          throw std::invalid_argument("PGA phase output must match the selected azimuth length");
        regions[1] = estimate.region;
      }
      if (sharpness) {
        trace = device_layout(sharpness, kDLFloat, 64);
        if (trace.rank != 1 || trace.shape[0] != max_iterations + 1)
          throw std::invalid_argument("PGA sharpness output must contain max_iterations+1 doubles");
        regions[2] = trace.region;
      }
      if (termination) {
        reason = device_scalar(termination, kDLInt, 32);
        regions[3] = reason.region;
      }
      if (iterations) {
        accepted = device_scalar(iterations, kDLInt, 32);
        regions[4] = accepted.region;
      }
      for (std::size_t i = 0; i < regions.size(); ++i) {
        if (i > 0 && metadata_regions_overlap(input.region, regions[i]))
          throw std::invalid_argument("PGA auxiliary output overlaps input");
        for (std::size_t j = 0; j < i; ++j)
          if (metadata_regions_overlap(regions[i], regions[j]))
            throw std::invalid_argument("PGA outputs overlap");
      }
      check_stream_context(stream);
      reject_capture(stream);
      pga::AutofocusState<T> state(stream);
      auto* packed = state.template allocate<cuda::std::complex<T>>(input.count);
      auto* result =
          corrected ? state.template allocate<cuda::std::complex<T>>(input.count) : nullptr;
      auto* errors = phase ? state.template allocate<T>(azimuth) : nullptr;
      auto* metrics = sharpness ? state.template allocate<double>(max_iterations + 1) : nullptr;
      invoke_matx([&] {
        auto compact = matx::detail::tensor_impl_t<cuda::std::complex<T>, 2>(
            packed,
            cuda::std::array<matx::index_t, 2>{input.shape[0], input.shape[1]});
        matx::copy(compact, matx_view<cuda::std::complex<T>, 2>(input), matx::cudaExecutor{stream});
      });
      // Estimation is homogeneous in image amplitude. Keep ordinary source-domain values unchanged,
      // but condition extreme amplitudes before sample-power/FFT intermediates and the LUE floor.
      auto* bound_storage = state.template allocate<double>(1);
      auto bound = matx::detail::tensor_impl_t<double, 0>(bound_storage,
                                                          cuda::std::array<matx::index_t, 0>{});
      auto compact = matx::detail::tensor_impl_t<cuda::std::complex<T>, 2>(
          packed,
          cuda::std::array<matx::index_t, 2>{input.shape[0], input.shape[1]});
      invoke_matx([&] { (bound = matx::max(matx::apply(ComponentBound{}, compact))).run(stream); });
      double maximum = 0;
      cuda_check(cudaMemcpyAsync(&maximum,
                                 bound_storage,
                                 sizeof(maximum),
                                 cudaMemcpyDeviceToHost,
                                 stream));
      cuda_check(cudaStreamSynchronize(stream));
      if (!std::isfinite(maximum)) throw std::invalid_argument("PGA input samples must be finite");
      const int scale_exponent =
          maximum > 0 && (maximum < 0x1p-8 || maximum > 0x1p8) ? std::ilogb(maximum) : 0;
      if (scale_exponent) {
        invoke_matx(
            [&] { (compact = matx::apply(ScaleComplex{-scale_exponent}, compact)).run(stream); });
      }
      const pga::AutofocusConfig config{
          axis == 1 ? pga::AutofocusAzimuthAxis::kU : pga::AutofocusAzimuthAxis::kV,
          max_iterations,
          fraction,
          scatterers,
          max_span};
      pga::AutofocusOutcome outcome{};
      invoke_matx([&] {
        pga::run_autofocus<T>(config,
                              state,
                              packed,
                              1,
                              input.shape[0],
                              input.shape[1],
                              result,
                              errors,
                              metrics,
                              &outcome,
                              stream,
                              "curf_pga_autofocus");
        if (scale_exponent) {
          if (result) {
            auto values = matx::detail::tensor_impl_t<cuda::std::complex<T>, 1>(
                result,
                cuda::std::array<matx::index_t, 1>{input.count});
            (values = matx::apply(ScaleComplex{scale_exponent}, values)).run(stream);
            (bound = matx::max(matx::apply(ComponentBound{}, values))).run(stream);
            cuda_check(cudaMemcpyAsync(&maximum,
                                       bound_storage,
                                       sizeof(maximum),
                                       cudaMemcpyDeviceToHost,
                                       stream));
            cuda_check(cudaStreamSynchronize(stream));
            if (!std::isfinite(maximum))
              unsupported("Corrected PGA image is outside the requested sample precision");
          }
          if (metrics) {
            auto values = matx::detail::tensor_impl_t<double, 1>(
                metrics,
                cuda::std::array<matx::index_t, 1>{max_iterations + 1});
            (bound = matx::max(matx::apply(UnrepresentableMetric{4 * scale_exponent}, values)))
                .run(stream);
            cuda_check(cudaMemcpyAsync(&maximum,
                                       bound_storage,
                                       sizeof(maximum),
                                       cudaMemcpyDeviceToHost,
                                       stream));
            cuda_check(cudaStreamSynchronize(stream));
            if (maximum != 0)
              unsupported("PGA sharpness is outside float64 range at this image scale");
            (values = matx::apply(ScaleMetric{4 * scale_exponent}, values)).run(stream);
          }
        }
        publish<cuda::std::complex<T>, 2>(result, out, stream);
        publish<T, 1>(errors, estimate, stream);
        publish<double, 1>(metrics, trace, stream);
        if (termination) {
          auto value =
              matx::detail::tensor_impl_t<std::int32_t, 0>(static_cast<std::int32_t*>(reason.data),
                                                           cuda::std::array<matx::index_t, 0>{});
          (value = static_cast<std::int32_t>(outcome.termination)).run(stream);
        }
        if (iterations) {
          auto value = matx::detail::tensor_impl_t<std::int32_t, 0>(
              static_cast<std::int32_t*>(accepted.data),
              cuda::std::array<matx::index_t, 0>{});
          (value = static_cast<std::int32_t>(outcome.iterations_accepted)).run(stream);
        }
      });
      cuda_check(cudaGetLastError());
      // Observe completion while the local allocations and host decision buffers still exist.
      cuda_check(cudaStreamSynchronize(stream));
    }
  }  // namespace

  void pga_autofocus(const DLTensor* image,
                     const DLTensor* corrected,
                     const DLTensor* phase,
                     const DLTensor* sharpness,
                     const DLTensor* termination,
                     const DLTensor* iterations,
                     int axis,
                     std::int64_t max_iterations,
                     double fraction,
                     std::int64_t scatterers,
                     double max_span,
                     cudaStream_t stream) {
    if (!image || image->dtype.code != kDLComplex)
      throw std::invalid_argument("PGA requires complex64/128 input");
    if (image->dtype.bits == 64)
      run<float>(image,
                 corrected,
                 phase,
                 sharpness,
                 termination,
                 iterations,
                 axis,
                 max_iterations,
                 fraction,
                 scatterers,
                 max_span,
                 stream);
    else if (image->dtype.bits == 128)
      run<double>(image,
                  corrected,
                  phase,
                  sharpness,
                  termination,
                  iterations,
                  axis,
                  max_iterations,
                  fraction,
                  scatterers,
                  max_span,
                  stream);
    else
      throw std::invalid_argument("PGA requires complex64/128 input");
  }
}  // namespace curf::detail
