// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_PULSE_COMPRESSION_HPP_
#define CURF_SIGNAL_PULSE_COMPRESSION_HPP_

#include <concepts>
#include <memory>
#include <optional>
#include <span>
#include <utility>

#include "curf/abi.hpp"
#include "curf/detail/numeric_precision.hpp"
#include "curf/error.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/fft.hpp"
#include "curf/signal/pulse_compression.h"
#include "curf/signal/window.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  enum class CompressionOutput : std::uint32_t {
    input_length = CURF_COMPRESSION_INPUT_LENGTH,
    full = CURF_COMPRESSION_FULL,
    valid = CURF_COMPRESSION_VALID
  };

  enum class CompressionNormalization : std::uint32_t {
    none = CURF_COMPRESSION_NONE,
    unit_energy = CURF_COMPRESSION_UNIT_ENERGY,
    unit_peak = CURF_COMPRESSION_UNIT_PEAK
  };

  enum class ReferenceStatus : std::uint32_t {
    success = CURF_REFERENCE_SUCCESS,
    nonfinite = CURF_REFERENCE_NONFINITE,
    invalid_normalization = CURF_REFERENCE_INVALID_NORMALIZATION
  };

  class PulseWeighting {
   public:
    PulseWeighting(std::int64_t taps,
                   const WindowSpec& window,
                   double rate,
                   double band_start,
                   double band_end)
        : taps_(taps), window_(window), rate_(rate), lo_(band_start), hi_(band_end) {}
    PulseWeighting(std::int64_t taps, const TensorInput& coefficients, SpectrumOrdering order)
        : taps_(taps), weights_(coefficients), ordering_(order) {}

    [[nodiscard]] std::int64_t tap_count() const noexcept { return taps_; }
    [[nodiscard]] std::optional<WindowSpec> window() const { return window_; }
    [[nodiscard]] SpectrumOrdering ordering() const noexcept { return ordering_; }
    [[nodiscard]] double sample_rate_hz() const noexcept { return rate_; }
    [[nodiscard]] double band_start_hz() const noexcept { return lo_; }
    [[nodiscard]] double band_end_hz() const noexcept { return hi_; }

    [[nodiscard]] curf_pulse_weighting c_record() const& {
      return {taps_,
              window_ ? &window_->c_record() : nullptr,
              weights_.get(),
              static_cast<curf_spectrum_ordering>(ordering_),
              rate_,
              lo_,
              hi_};
    }
    curf_pulse_weighting c_record() const&& = delete;

   private:
    std::int64_t taps_;
    std::optional<WindowSpec> window_;
    TensorInput weights_;
    SpectrumOrdering ordering_ = SpectrumOrdering::uncentered;
    double rate_ = 0, lo_ = 0, hi_ = 0;
  };

  struct WeightedCompressionRequirements {
    ProcessingRequirements tensors;
    std::int64_t first_lag;
  };

}  // namespace curf::signal

namespace curf::detail {
  template <typename Query>
  signal::WeightedCompressionRequirements compression_requirements(
      const curf_weighted_compression_requirements& result,
      Query&& query) {
    query({}, {});
    const auto& out = result.tensors.output;
    const auto& flags = result.tensors.validation_status;
    std::vector<std::int64_t> output_shape(out.ndim), status_shape(flags.ndim);
    query(output_shape, status_shape);
    return {{{out.dtype, std::move(output_shape), out.minimum_alignment, out.storage_bytes},
             TensorRequirements{flags.dtype,
                                std::move(status_shape),
                                flags.minimum_alignment,
                                flags.storage_bytes}},
            result.first_lag};
  }
}  // namespace curf::detail

namespace curf::signal {
  template <typename T>
    requires(std::same_as<T, float> || std::same_as<T, double>)
  WeightedCompressionRequirements pulse_compress_requirements(
      const TensorInput& input,
      const TensorInput& reference,
      const PulseWeighting& weighting,
      int axis = -1,
      CompressionOutput mode = CompressionOutput::input_length,
      CompressionNormalization normalization = CompressionNormalization::none) {
    check_contract();
    const auto& in = input.tensor();
    const auto& ref = reference.tensor();
    curf::detail::check_complex_type<T>(in);
    curf::detail::check_complex_type<T>(ref);
    const auto design = weighting.c_record();
    curf_weighted_compression_requirements result{};
    curf_error error = CURF_ERROR_INIT;
    const auto query = [&](std::span<std::int64_t> values, std::span<std::int64_t> flags) {
      const auto status =
          curf_pulse_compress_weighted_requirements(&in,
                                                    &ref,
                                                    &design,
                                                    axis,
                                                    static_cast<std::uint32_t>(mode),
                                                    static_cast<std::uint32_t>(normalization),
                                                    &result,
                                                    values.data(),
                                                    values.size(),
                                                    flags.data(),
                                                    flags.size(),
                                                    &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    };
    return curf::detail::compression_requirements(result, query);
  }

  template <typename T>
    requires(std::same_as<T, float> || std::same_as<T, double>)
  void pulse_compress(const TensorInput& input,
                      const TensorInput& reference,
                      const PulseWeighting& weighting,
                      const TensorOutput& output,
                      const TensorOutput& reference_status,
                      int axis,
                      CompressionOutput mode,
                      CompressionNormalization normalization,
                      cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& ref = reference.tensor();
    const auto& out = output.tensor();
    curf::detail::check_complex_type<T>(in);
    curf::detail::check_complex_type<T>(ref);
    curf::detail::check_complex_type<T>(out);
    const auto design = weighting.c_record();
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_pulse_compress_weighted(&in,
                                                     &ref,
                                                     &design,
                                                     &out,
                                                     &reference_status.tensor(),
                                                     axis,
                                                     static_cast<std::uint32_t>(mode),
                                                     static_cast<std::uint32_t>(normalization),
                                                     stream,
                                                     &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  template <typename T>
    requires(std::same_as<T, float> || std::same_as<T, double>)
  void pulse_compress(const TensorInput& input,
                      const TensorInput& reference,
                      const PulseWeighting& weighting,
                      const TensorOutput& output,
                      const TensorOutput& reference_status,
                      cudaStream_t stream = cudaStreamPerThread) {
    pulse_compress<T>(input,
                      reference,
                      weighting,
                      output,
                      reference_status,
                      -1,
                      CompressionOutput::input_length,
                      CompressionNormalization::none,
                      stream);
  }

  template <typename T>
    requires(std::same_as<T, float> || std::same_as<T, double>)
  ProcessingRequirements pulse_compress_requirements(
      const TensorInput& input,
      const TensorInput& reference,
      int axis = -1,
      CompressionOutput mode = CompressionOutput::input_length,
      CompressionNormalization normalization = CompressionNormalization::none) {
    check_contract();
    const auto& in = input.tensor();
    const auto& ref = reference.tensor();
    curf::detail::check_complex_type<T>(in);
    curf::detail::check_complex_type<T>(ref);
    curf_processing_requirements requirements{};
    curf_error error = CURF_ERROR_INIT;
    const auto query = [&](std::int64_t* shape, std::uint64_t capacity) {
      const auto status =
          curf_pulse_compress_requirements(&in,
                                           &ref,
                                           axis,
                                           static_cast<std::uint32_t>(mode),
                                           static_cast<std::uint32_t>(normalization),
                                           &requirements,
                                           shape,
                                           capacity,
                                           &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    };
    query(nullptr, 0);
    std::vector<std::int64_t> shape(requirements.output.ndim);
    query(shape.data(), shape.size());
    const auto& out = requirements.output;
    const auto& flags = requirements.validation_status;
    std::vector<std::int64_t> status_shape;
    if (ref.ndim > 1) {
      const auto processing_axis = axis < 0 ? axis + in.ndim : axis;
      status_shape.assign(ref.shape, ref.shape + ref.ndim);
      status_shape.erase(status_shape.begin() + processing_axis);
    }
    return {{out.dtype, std::move(shape), out.minimum_alignment, out.storage_bytes},
            TensorRequirements{flags.dtype,
                               std::move(status_shape),
                               flags.minimum_alignment,
                               flags.storage_bytes}};
  }

  template <typename T>
    requires(std::same_as<T, float> || std::same_as<T, double>)
  void pulse_compress(const TensorInput& input,
                      const TensorInput& reference,
                      const TensorOutput& output,
                      const TensorOutput& reference_status,
                      int axis,
                      CompressionOutput mode,
                      CompressionNormalization normalization,
                      cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& in = input.tensor();
    const auto& ref = reference.tensor();
    const auto& out = output.tensor();
    curf::detail::check_complex_type<T>(in);
    curf::detail::check_complex_type<T>(ref);
    curf::detail::check_complex_type<T>(out);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_pulse_compress(&in,
                                            &ref,
                                            &out,
                                            &reference_status.tensor(),
                                            axis,
                                            static_cast<std::uint32_t>(mode),
                                            static_cast<std::uint32_t>(normalization),
                                            stream,
                                            &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  template <typename T>
    requires(std::same_as<T, float> || std::same_as<T, double>)
  void pulse_compress(const TensorInput& input,
                      const TensorInput& reference,
                      const TensorOutput& output,
                      const TensorOutput& reference_status,
                      cudaStream_t stream = cudaStreamPerThread) {
    pulse_compress<T>(input,
                      reference,
                      output,
                      reference_status,
                      -1,
                      CompressionOutput::input_length,
                      CompressionNormalization::none,
                      stream);
  }
  template <typename T>
    requires(std::same_as<T, float> || std::same_as<T, double>)
  class PreparedPulseCompression {
   public:
    PreparedPulseCompression(
        const TensorInput& input_metadata,
        const TensorInput& reference,
        int axis = -1,
        CompressionOutput mode = CompressionOutput::input_length,
        CompressionNormalization normalization = CompressionNormalization::none,
        cudaStream_t stream = cudaStreamPerThread)
        : stream_(stream) {
      check_contract();
      const auto& in = input_metadata.tensor();
      const auto& ref = reference.tensor();
      curf::detail::check_complex_type<T>(in);
      curf::detail::check_complex_type<T>(ref);
      curf_prepared_pulse_compression* owner = nullptr;
      curf_error error = CURF_ERROR_INIT;
      const auto status =
          curf_prepared_pulse_compression_create(&in,
                                                 &ref,
                                                 axis,
                                                 static_cast<std::uint32_t>(mode),
                                                 static_cast<std::uint32_t>(normalization),
                                                 stream_,
                                                 &owner,
                                                 &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      owner_.reset(owner);
    }

    PreparedPulseCompression(const TensorInput& input_metadata,
                             const TensorInput& reference,
                             const PulseWeighting& weighting,
                             int axis,
                             CompressionOutput mode,
                             CompressionNormalization normalization,
                             cudaStream_t stream = cudaStreamPerThread)
        : stream_(stream) {
      check_contract();
      const auto& in = input_metadata.tensor();
      const auto& ref = reference.tensor();
      curf::detail::check_complex_type<T>(in);
      curf::detail::check_complex_type<T>(ref);
      const auto design = weighting.c_record();
      curf_prepared_pulse_compression* owner = nullptr;
      curf_error error = CURF_ERROR_INIT;
      const auto status =
          curf_prepared_pulse_compression_create_weighted(&in,
                                                          &ref,
                                                          &design,
                                                          axis,
                                                          static_cast<std::uint32_t>(mode),
                                                          static_cast<std::uint32_t>(normalization),
                                                          stream_,
                                                          &owner,
                                                          &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      owner_.reset(owner);
    }

    PreparedPulseCompression(const TensorInput& input_metadata,
                             const TensorInput& reference,
                             const PulseWeighting& weighting,
                             cudaStream_t stream = cudaStreamPerThread)
        : PreparedPulseCompression(input_metadata,
                                   reference,
                                   weighting,
                                   -1,
                                   CompressionOutput::input_length,
                                   CompressionNormalization::none,
                                   stream) {}

    PreparedPulseCompression(const PreparedPulseCompression&) = delete;
    PreparedPulseCompression& operator=(const PreparedPulseCompression&) = delete;

    PreparedPulseCompression(PreparedPulseCompression&&) noexcept = default;
    PreparedPulseCompression& operator=(PreparedPulseCompression&&) noexcept = default;

    /** @brief Inspect the output, status and first lag without GPU work. */
    [[nodiscard]] WeightedCompressionRequirements requirements() const {
      check_contract();
      curf_weighted_compression_requirements result{};
      return curf::detail::compression_requirements(
          result,
          [&](std::span<std::int64_t> output, std::span<std::int64_t> status) {
            query_requirements(result, output, status);
          });
    }

    [[nodiscard]] std::int64_t first_lag() const {
      check_contract();
      curf_weighted_compression_requirements result{};
      query_requirements(result, {}, {});
      return result.first_lag;
    }

    void run(const TensorInput& input,
             const TensorOutput& output,
             const TensorOutput& reference_status) {
      check_contract();
      const auto& in = input.tensor();
      const auto& out = output.tensor();
      curf::detail::check_complex_type<T>(in);
      curf::detail::check_complex_type<T>(out);
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_prepared_pulse_compression_run(owner_.get(),
                                                              &in,
                                                              &out,
                                                              &reference_status.tensor(),
                                                              stream_,
                                                              &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

    /** @brief Wait for acknowledgement after releasing every captured graph reference. */
    void wait_for_graph_retirement() const {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      const auto status =
          curf_prepared_pulse_compression_wait_for_graph_retirement(owner_.get(), &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

    /** @brief Drain and release synchronously. Failure preserves ownership. */
    void close() {
      check_contract();
      auto* raw = owner_.get();
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_prepared_pulse_compression_close(&raw, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      static_cast<void>(owner_.release());
    }

   private:
    void query_requirements(curf_weighted_compression_requirements& result,
                            std::span<std::int64_t> output,
                            std::span<std::int64_t> status) const {
      curf_error error = CURF_ERROR_INIT;
      const auto code = curf_prepared_pulse_compression_requirements(owner_.get(),
                                                                     &result,
                                                                     output.data(),
                                                                     output.size(),
                                                                     status.data(),
                                                                     status.size(),
                                                                     &error);
      if (code != CURF_SUCCESS) throw Error(code, error);
    }

    struct Destroy {
      void operator()(curf_prepared_pulse_compression* owner) const noexcept {
        curf_prepared_pulse_compression_destroy(owner);
      }
    };

    std::unique_ptr<curf_prepared_pulse_compression, Destroy> owner_;
    cudaStream_t stream_;
  };
}  // namespace curf::signal
#endif
