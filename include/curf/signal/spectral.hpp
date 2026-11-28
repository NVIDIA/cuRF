// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_SPECTRAL_HPP_
#define CURF_SIGNAL_SPECTRAL_HPP_
#include <vector>

#include "curf/abi.hpp"
#include "curf/detail/generated_requirements.hpp"
#include "curf/detail/signal_precision.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/fft.hpp"
#include "curf/signal/spectral.h"
#include "curf/signal/window.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  namespace spectral_detail {
    template <typename T>
    void spectral_precision(const DLTensor& input) {
      if (input.dtype.code == kDLComplex)
        curf::detail::check_complex_type<T>(input);
      else
        curf::detail::check_real_type<T>(input);
    }

    template <typename T>
    void spectral_call(const TensorInput& input,
                       const TensorInput* taps,
                       const TensorOutput& output,
                       int axis,
                       std::int64_t length,
                       const curf_window_spec* window,
                       FftNormalization normalization,
                       SpectrumOrdering ordering,
                       cudaStream_t stream,
                       bool doppler) {
      check_contract();
      const auto& in = input.tensor();
      const auto& out = output.tensor();
      spectral_precision<T>(in);
      curf::detail::check_complex_type<T>(out);
      const DLTensor* coefficients = taps ? &taps->tensor() : nullptr;
      if (coefficients) curf::detail::check_real_type<T>(*coefficients);
      curf_error error = CURF_ERROR_INIT;
      const auto call = doppler ? curf_doppler_fft : curf_windowed_spectrum;
      const auto status = call(&in,
                               coefficients,
                               &out,
                               axis,
                               length,
                               window,
                               static_cast<curf_fft_normalization>(normalization),
                               static_cast<curf_spectrum_ordering>(ordering),
                               stream,
                               &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

    template <typename T>
    TensorRequirements spectral_query(const TensorInput& input,
                                      const TensorInput* taps,
                                      int axis,
                                      std::int64_t length,
                                      const curf_window_spec* window,
                                      FftNormalization normalization,
                                      SpectrumOrdering ordering,
                                      bool doppler) {
      check_contract();
      const auto& in = input.tensor();
      spectral_precision<T>(in);
      const DLTensor* coefficients = taps ? &taps->tensor() : nullptr;
      if (coefficients) curf::detail::check_real_type<T>(*coefficients);
      const auto call =
          doppler ? curf_doppler_fft_requirements : curf_windowed_spectrum_requirements;
      return curf::detail::generated_query([&](curf_tensor_requirements* record,
                                               std::int64_t* shape,
                                               std::uint64_t capacity,
                                               curf_error* error) {
        return call(&in,
                    coefficients,
                    record,
                    shape,
                    capacity,
                    axis,
                    length,
                    window,
                    static_cast<curf_fft_normalization>(normalization),
                    static_cast<curf_spectrum_ordering>(ordering),
                    error);
      });
    }
  }  // namespace spectral_detail

  /** @brief Checked independent windowed spectrum. */
  template <typename T>
  void windowed_spectrum(const TensorInput& input,
                         const TensorOutput& output,
                         int axis,
                         cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      axis,
                                      0,
                                      nullptr,
                                      FftNormalization::backward,
                                      SpectrumOrdering::uncentered,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for windowed spectrum. */
  template <typename T>
  TensorRequirements windowed_spectrum_requirements(const TensorInput& input, int axis) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              axis,
                                              0,
                                              nullptr,
                                              FftNormalization::backward,
                                              SpectrumOrdering::uncentered,
                                              false);
  }

  /** @brief Checked independent windowed spectrum. */
  template <typename T>
  void windowed_spectrum(const TensorInput& input,
                         const TensorOutput& output,
                         int axis,
                         std::int64_t fft_length,
                         FftNormalization normalization,
                         SpectrumOrdering ordering,
                         cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      axis,
                                      fft_length,
                                      nullptr,
                                      normalization,
                                      ordering,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for windowed spectrum. */
  template <typename T>
  TensorRequirements windowed_spectrum_requirements(const TensorInput& input,
                                                    int axis,
                                                    std::int64_t fft_length,
                                                    FftNormalization normalization,
                                                    SpectrumOrdering ordering) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              axis,
                                              fft_length,
                                              nullptr,
                                              normalization,
                                              ordering,
                                              false);
  }

  /** @brief Checked independent windowed spectrum. */
  template <typename T>
  void windowed_spectrum(const TensorInput& input,
                         const TensorInput& taps,
                         const TensorOutput& output,
                         int axis,
                         cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      &taps,
                                      output,
                                      axis,
                                      0,
                                      nullptr,
                                      FftNormalization::backward,
                                      SpectrumOrdering::uncentered,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for windowed spectrum. */
  template <typename T>
  TensorRequirements windowed_spectrum_requirements(const TensorInput& input,
                                                    const TensorInput& taps,
                                                    int axis) {
    return spectral_detail::spectral_query<T>(input,
                                              &taps,
                                              axis,
                                              0,
                                              nullptr,
                                              FftNormalization::backward,
                                              SpectrumOrdering::uncentered,
                                              false);
  }

  /** @brief Checked independent windowed spectrum. */
  template <typename T>
  void windowed_spectrum(const TensorInput& input,
                         const TensorInput& taps,
                         const TensorOutput& output,
                         int axis,
                         std::int64_t fft_length,
                         FftNormalization normalization,
                         SpectrumOrdering ordering,
                         cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<
        T>(input, &taps, output, axis, fft_length, nullptr, normalization, ordering, stream, false);
  }

  /** @brief Metadata-only output requirements for windowed spectrum. */
  template <typename T>
  TensorRequirements windowed_spectrum_requirements(const TensorInput& input,
                                                    const TensorInput& taps,
                                                    int axis,
                                                    std::int64_t fft_length,
                                                    FftNormalization normalization,
                                                    SpectrumOrdering ordering) {
    return spectral_detail::spectral_query<T>(input,
                                              &taps,
                                              axis,
                                              fft_length,
                                              nullptr,
                                              normalization,
                                              ordering,
                                              false);
  }

  /** @brief Checked independent windowed spectrum. */
  template <typename T>
  void windowed_spectrum(const TensorInput& input,
                         const TensorOutput& output,
                         int axis,
                         const WindowSpec& window,
                         cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      axis,
                                      0,
                                      &window.c_record(),
                                      FftNormalization::backward,
                                      SpectrumOrdering::uncentered,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for windowed spectrum. */
  template <typename T>
  TensorRequirements windowed_spectrum_requirements(const TensorInput& input,
                                                    int axis,
                                                    const WindowSpec& window) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              axis,
                                              0,
                                              &window.c_record(),
                                              FftNormalization::backward,
                                              SpectrumOrdering::uncentered,
                                              false);
  }

  /** @brief Checked independent windowed spectrum. */
  template <typename T>
  void windowed_spectrum(const TensorInput& input,
                         const TensorOutput& output,
                         int axis,
                         const WindowSpec& window,
                         std::int64_t fft_length,
                         FftNormalization normalization,
                         SpectrumOrdering ordering,
                         cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      axis,
                                      fft_length,
                                      &window.c_record(),
                                      normalization,
                                      ordering,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for windowed spectrum. */
  template <typename T>
  TensorRequirements windowed_spectrum_requirements(const TensorInput& input,
                                                    int axis,
                                                    const WindowSpec& window,
                                                    std::int64_t fft_length,
                                                    FftNormalization normalization,
                                                    SpectrumOrdering ordering) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              axis,
                                              fft_length,
                                              &window.c_record(),
                                              normalization,
                                              ordering,
                                              false);
  }

  /** @brief Checked independent range fft. */
  template <typename T>
  void range_fft(const TensorInput& input,
                 const TensorOutput& output,
                 cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      -1,
                                      0,
                                      nullptr,
                                      FftNormalization::backward,
                                      SpectrumOrdering::uncentered,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for range fft. */
  template <typename T>
  TensorRequirements range_fft_requirements(const TensorInput& input) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              -1,
                                              0,
                                              nullptr,
                                              FftNormalization::backward,
                                              SpectrumOrdering::uncentered,
                                              false);
  }

  /** @brief Checked independent range fft. */
  template <typename T>
  void range_fft(const TensorInput& input,
                 const TensorOutput& output,
                 std::int64_t fft_length,
                 FftNormalization normalization,
                 cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      -1,
                                      fft_length,
                                      nullptr,
                                      normalization,
                                      SpectrumOrdering::uncentered,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for range fft. */
  template <typename T>
  TensorRequirements range_fft_requirements(const TensorInput& input,
                                            std::int64_t fft_length,
                                            FftNormalization normalization) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              -1,
                                              fft_length,
                                              nullptr,
                                              normalization,
                                              SpectrumOrdering::uncentered,
                                              false);
  }

  /** @brief Checked independent range fft. */
  template <typename T>
  void range_fft(const TensorInput& input,
                 const TensorInput& taps,
                 const TensorOutput& output,
                 cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      &taps,
                                      output,
                                      -1,
                                      0,
                                      nullptr,
                                      FftNormalization::backward,
                                      SpectrumOrdering::uncentered,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for range fft. */
  template <typename T>
  TensorRequirements range_fft_requirements(const TensorInput& input, const TensorInput& taps) {
    return spectral_detail::spectral_query<T>(input,
                                              &taps,
                                              -1,
                                              0,
                                              nullptr,
                                              FftNormalization::backward,
                                              SpectrumOrdering::uncentered,
                                              false);
  }

  /** @brief Checked independent range fft. */
  template <typename T>
  void range_fft(const TensorInput& input,
                 const TensorInput& taps,
                 const TensorOutput& output,
                 std::int64_t fft_length,
                 FftNormalization normalization,
                 cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      &taps,
                                      output,
                                      -1,
                                      fft_length,
                                      nullptr,
                                      normalization,
                                      SpectrumOrdering::uncentered,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for range fft. */
  template <typename T>
  TensorRequirements range_fft_requirements(const TensorInput& input,
                                            const TensorInput& taps,
                                            std::int64_t fft_length,
                                            FftNormalization normalization) {
    return spectral_detail::spectral_query<T>(input,
                                              &taps,
                                              -1,
                                              fft_length,
                                              nullptr,
                                              normalization,
                                              SpectrumOrdering::uncentered,
                                              false);
  }

  /** @brief Checked independent range fft. */
  template <typename T>
  void range_fft(const TensorInput& input,
                 const TensorOutput& output,
                 const WindowSpec& window,
                 cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      -1,
                                      0,
                                      &window.c_record(),
                                      FftNormalization::backward,
                                      SpectrumOrdering::uncentered,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for range fft. */
  template <typename T>
  TensorRequirements range_fft_requirements(const TensorInput& input, const WindowSpec& window) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              -1,
                                              0,
                                              &window.c_record(),
                                              FftNormalization::backward,
                                              SpectrumOrdering::uncentered,
                                              false);
  }

  /** @brief Checked independent range fft. */
  template <typename T>
  void range_fft(const TensorInput& input,
                 const TensorOutput& output,
                 const WindowSpec& window,
                 std::int64_t fft_length,
                 FftNormalization normalization,
                 cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      -1,
                                      fft_length,
                                      &window.c_record(),
                                      normalization,
                                      SpectrumOrdering::uncentered,
                                      stream,
                                      false);
  }

  /** @brief Metadata-only output requirements for range fft. */
  template <typename T>
  TensorRequirements range_fft_requirements(const TensorInput& input,
                                            const WindowSpec& window,
                                            std::int64_t fft_length,
                                            FftNormalization normalization) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              -1,
                                              fft_length,
                                              &window.c_record(),
                                              normalization,
                                              SpectrumOrdering::uncentered,
                                              false);
  }

  /** @brief Checked independent doppler fft. */
  template <typename T>
  void doppler_fft(const TensorInput& input,
                   const TensorOutput& output,
                   cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      -2,
                                      0,
                                      nullptr,
                                      FftNormalization::backward,
                                      SpectrumOrdering::centered,
                                      stream,
                                      true);
  }

  /** @brief Metadata-only output requirements for doppler fft. */
  template <typename T>
  TensorRequirements doppler_fft_requirements(const TensorInput& input) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              -2,
                                              0,
                                              nullptr,
                                              FftNormalization::backward,
                                              SpectrumOrdering::centered,
                                              true);
  }

  /** @brief Checked independent doppler fft. */
  template <typename T>
  void doppler_fft(const TensorInput& input,
                   const TensorOutput& output,
                   int axis,
                   std::int64_t fft_length,
                   FftNormalization normalization,
                   SpectrumOrdering ordering,
                   cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      axis,
                                      fft_length,
                                      nullptr,
                                      normalization,
                                      ordering,
                                      stream,
                                      true);
  }

  /** @brief Metadata-only output requirements for doppler fft. */
  template <typename T>
  TensorRequirements doppler_fft_requirements(const TensorInput& input,
                                              int axis,
                                              std::int64_t fft_length,
                                              FftNormalization normalization,
                                              SpectrumOrdering ordering) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              axis,
                                              fft_length,
                                              nullptr,
                                              normalization,
                                              ordering,
                                              true);
  }

  /** @brief Checked independent doppler fft. */
  template <typename T>
  void doppler_fft(const TensorInput& input,
                   const TensorInput& taps,
                   const TensorOutput& output,
                   cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      &taps,
                                      output,
                                      -2,
                                      0,
                                      nullptr,
                                      FftNormalization::backward,
                                      SpectrumOrdering::centered,
                                      stream,
                                      true);
  }

  /** @brief Metadata-only output requirements for doppler fft. */
  template <typename T>
  TensorRequirements doppler_fft_requirements(const TensorInput& input, const TensorInput& taps) {
    return spectral_detail::spectral_query<T>(input,
                                              &taps,
                                              -2,
                                              0,
                                              nullptr,
                                              FftNormalization::backward,
                                              SpectrumOrdering::centered,
                                              true);
  }

  /** @brief Checked independent doppler fft. */
  template <typename T>
  void doppler_fft(const TensorInput& input,
                   const TensorInput& taps,
                   const TensorOutput& output,
                   int axis,
                   std::int64_t fft_length,
                   FftNormalization normalization,
                   SpectrumOrdering ordering,
                   cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<
        T>(input, &taps, output, axis, fft_length, nullptr, normalization, ordering, stream, true);
  }

  /** @brief Metadata-only output requirements for doppler fft. */
  template <typename T>
  TensorRequirements doppler_fft_requirements(const TensorInput& input,
                                              const TensorInput& taps,
                                              int axis,
                                              std::int64_t fft_length,
                                              FftNormalization normalization,
                                              SpectrumOrdering ordering) {
    return spectral_detail::spectral_query<T>(input,
                                              &taps,
                                              axis,
                                              fft_length,
                                              nullptr,
                                              normalization,
                                              ordering,
                                              true);
  }

  /** @brief Checked independent doppler fft. */
  template <typename T>
  void doppler_fft(const TensorInput& input,
                   const TensorOutput& output,
                   const WindowSpec& window,
                   cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      -2,
                                      0,
                                      &window.c_record(),
                                      FftNormalization::backward,
                                      SpectrumOrdering::centered,
                                      stream,
                                      true);
  }

  /** @brief Metadata-only output requirements for doppler fft. */
  template <typename T>
  TensorRequirements doppler_fft_requirements(const TensorInput& input, const WindowSpec& window) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              -2,
                                              0,
                                              &window.c_record(),
                                              FftNormalization::backward,
                                              SpectrumOrdering::centered,
                                              true);
  }

  /** @brief Checked independent doppler fft. */
  template <typename T>
  void doppler_fft(const TensorInput& input,
                   const TensorOutput& output,
                   int axis,
                   const WindowSpec& window,
                   std::int64_t fft_length,
                   FftNormalization normalization,
                   SpectrumOrdering ordering,
                   cudaStream_t stream = cudaStreamPerThread) {
    spectral_detail::spectral_call<T>(input,
                                      nullptr,
                                      output,
                                      axis,
                                      fft_length,
                                      &window.c_record(),
                                      normalization,
                                      ordering,
                                      stream,
                                      true);
  }

  /** @brief Metadata-only output requirements for doppler fft. */
  template <typename T>
  TensorRequirements doppler_fft_requirements(const TensorInput& input,
                                              int axis,
                                              const WindowSpec& window,
                                              std::int64_t fft_length,
                                              FftNormalization normalization,
                                              SpectrumOrdering ordering) {
    return spectral_detail::spectral_query<T>(input,
                                              nullptr,
                                              axis,
                                              fft_length,
                                              &window.c_record(),
                                              normalization,
                                              ordering,
                                              true);
  }
}  // namespace curf::signal
#endif
