// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked C++ covariance and conditioning with DLPack and registered tensor producers.
 *
 * T is float or double. Pass nullable tensor roles directly as nullptr, a
 * DLTensor pointer or reference, or a registered producer. Full overloads
 * accept explicit row counts and a writable status. Short overloads omit
 * those roles. Requirements own only host allocation metadata.
 */

#ifndef CURF_SIGNAL_COVARIANCE_HPP_
#define CURF_SIGNAL_COVARIANCE_HPP_

#include <optional>
#include <span>

#include "curf/coordinates/array_geometry.hpp"
#include "curf/detail/numeric_precision.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/covariance.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  /** @brief Host allocation metadata for covariance and requested side outputs. */
  struct CovarianceRequirements {
    TensorRequirements output;  ///< Covariance output.
    std::optional<TensorRequirements>
        look_counts;  ///< Present for masked or explicitly counted calls.
    std::optional<TensorRequirements> row_status;  ///< Present with active-row metadata.
  };

  /** @brief Host allocation metadata and the matching canonical reference aperture. */
  struct SmoothingRequirements {
    TensorRequirements output;                     ///< Smoothed covariance output.
    std::optional<TensorRequirements> row_status;  ///< Present with active-row metadata.
    coordinates::ArrayGeometry geometry;           ///< Reduced positions in output matrix order.
    std::uint64_t nominal_multiplier;  ///< Number of forward and backward contributions per look.
  };

  namespace covariance_detail {
    inline CovarianceRequirements unpack(const curf_covariance_requirements_result& record,
                                         std::span<const std::int64_t> shape) {
      std::size_t offset = 0;
      const auto tensor = [&](curf_tensor_requirements value) {
        const auto dims = shape.subspan(offset, value.ndim);
        offset += value.ndim;
        return TensorRequirements{value.dtype,
                                  {dims.begin(), dims.end()},
                                  value.minimum_alignment,
                                  value.storage_bytes};
      };
      CovarianceRequirements result{tensor(record.output), {}, {}};
      if (record.flags & CURF_COVARIANCE_HAS_LOOK_COUNTS)
        result.look_counts = tensor(record.look_counts);
      if (record.flags & CURF_REQUIREMENTS_HAS_VALIDATION_STATUS)
        result.row_status = tensor(record.row_status);
      return result;
    }
    inline ProcessingRequirements unpack(const curf_processing_requirements& record,
                                         std::span<const std::int64_t> shape) {
      const auto primary = shape.first(record.output.ndim);
      ProcessingRequirements result{{record.output.dtype,
                                     {primary.begin(), primary.end()},
                                     record.output.minimum_alignment,
                                     record.output.storage_bytes},
                                    {}};
      if (record.flags & CURF_REQUIREMENTS_HAS_VALIDATION_STATUS) {
        const auto status = shape.subspan(primary.size());
        result.validation_status = TensorRequirements{record.validation_status.dtype,
                                                      {status.begin(), status.end()},
                                                      record.validation_status.minimum_alignment,
                                                      record.validation_status.storage_bytes};
      }
      return result;
    }
  }  // namespace covariance_detail

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_covariance */
  template <typename T>
  void covariance(const TensorInput& input,
                  const TensorInput& mask,
                  const TensorInput& valid_rows,
                  const TensorOutput& output,
                  const TensorOutput& look_counts,
                  const TensorOutput& row_status,
                  cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(input.tensor(), "curf_covariance");
    detail::check_complex_type<T>(output.tensor(), "curf_covariance");
    coordinates::geometry_detail::call_checked([&](auto* error) {
      return curf_covariance(&input.tensor(),
                             mask.get(),
                             valid_rows.get(),
                             &output.tensor(),
                             look_counts.get(),
                             row_status.get(),
                             stream,
                             error);
    });
  }

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_covariance */
  template <typename T>
  void covariance(const TensorInput& input,
                  const TensorOutput& output,
                  cudaStream_t stream = cudaStreamPerThread) {
    covariance<T>(input, nullptr, nullptr, output, nullptr, nullptr, stream);
  }

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_covariance */
  template <typename T>
  void covariance(const TensorInput& input,
                  const TensorInput& mask,
                  const TensorOutput& output,
                  const TensorOutput& look_counts,
                  cudaStream_t stream = cudaStreamPerThread) {
    covariance<T>(input, mask, nullptr, output, look_counts, nullptr, stream);
  }

  /** @brief Query host allocation metadata with explicitly checked precision. @see
   * curf_covariance_requirements */
  template <typename T>
  CovarianceRequirements covariance_requirements(const TensorInput& input,
                                                 const TensorInput& mask,
                                                 const TensorInput& valid_rows = nullptr,
                                                 bool report_look_counts = false) {
    detail::check_complex_type<T>(input.tensor(), "curf_covariance_requirements");
    curf_covariance_requirements_result record{};

    const auto query = [&](std::span<std::int64_t> shape) {
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_covariance_requirements(&input.tensor(),
                                            mask.get(),
                                            report_look_counts,
                                            valid_rows.get(),
                                            &record,
                                            shape.data(),
                                            shape.size(),
                                            error);
      });
    };
    query({});
    std::vector<std::int64_t> shape(static_cast<std::size_t>(record.output.ndim) +
                                    record.look_counts.ndim + record.row_status.ndim);

    query(shape);
    return covariance_detail::unpack(record, shape);
  }

  /** @brief Query host allocation metadata with explicitly checked precision. @see
   * curf_covariance_requirements */
  template <typename T>
  TensorRequirements covariance_requirements(const TensorInput& input) {
    return covariance_requirements<T>(input, nullptr, nullptr).output;
  }

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_spatial_smoothing */
  template <typename T>
  void spatial_smoothing(const TensorInput& input,
                         const coordinates::ArrayGeometry& array,
                         const TensorInput& valid_rows,
                         const TensorOutput& output,
                         const TensorOutput& row_status,
                         std::span<const std::int64_t> subarray_counts,
                         bool forward_backward,
                         cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(input.tensor(), "curf_spatial_smoothing");
    detail::check_complex_type<T>(output.tensor(), "curf_spatial_smoothing");
    coordinates::geometry_detail::call_checked([&](auto* error) {
      return curf_spatial_smoothing(&input.tensor(),
                                    coordinates::array_view(array),
                                    valid_rows.get(),
                                    &output.tensor(),
                                    row_status.get(),
                                    subarray_counts.data(),
                                    subarray_counts.size(),
                                    forward_backward,
                                    stream,
                                    error);
    });
  }

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_spatial_smoothing */
  template <typename T>
  void spatial_smoothing(const TensorInput& input,
                         const coordinates::ArrayGeometry& array,
                         const TensorOutput& output,
                         std::span<const std::int64_t> subarray_counts,
                         bool forward_backward = false,
                         cudaStream_t stream = cudaStreamPerThread) {
    spatial_smoothing<T>(input,
                         array,
                         nullptr,
                         output,
                         nullptr,
                         subarray_counts,
                         forward_backward,
                         stream);
  }

  /** @brief Query host allocation metadata with explicitly checked precision. @see
   * curf_spatial_smoothing_requirements */
  template <typename T>
  SmoothingRequirements spatial_smoothing_requirements(
      const TensorInput& input,
      const coordinates::ArrayGeometry& array,
      const TensorInput& valid_rows,
      std::span<const std::int64_t> subarray_counts,
      bool forward_backward) {
    detail::check_complex_type<T>(input.tensor(), "curf_spatial_smoothing_requirements");
    curf_processing_requirements record{};
    std::uint64_t channels = 0, multiplier = 0;
    const auto query = [&](std::span<std::int64_t> shape,
                           std::span<coordinates::Position> positions) {
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_spatial_smoothing_requirements(&input.tensor(),
                                                   coordinates::array_view(array),
                                                   valid_rows.get(),
                                                   subarray_counts.data(),
                                                   subarray_counts.size(),
                                                   forward_backward,
                                                   &record,
                                                   shape.data(),
                                                   shape.size(),
                                                   positions.data(),
                                                   positions.size(),
                                                   &channels,
                                                   &multiplier,
                                                   error);
      });
    };
    query({}, {});
    std::vector<std::int64_t> shape(static_cast<std::size_t>(record.output.ndim) +
                                    record.validation_status.ndim);
    coordinates::ArrayGeometry reduced{std::vector<coordinates::Position>(channels),
                                       array.wavelength_m};
    query(shape, reduced.positions);
    auto required = covariance_detail::unpack(record, shape);
    return {std::move(required.output),
            std::move(required.validation_status),
            std::move(reduced),
            multiplier};
  }

  /** @brief Query host allocation metadata with explicitly checked precision. @see
   * curf_spatial_smoothing_requirements */
  template <typename T>
  SmoothingRequirements spatial_smoothing_requirements(
      const TensorInput& input,
      const coordinates::ArrayGeometry& array,
      std::span<const std::int64_t> subarray_counts,
      bool forward_backward = false) {
    return spatial_smoothing_requirements<T>(input,
                                             array,
                                             nullptr,
                                             subarray_counts,
                                             forward_backward);
  }

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_forward_backward_average */
  template <typename T>
  void forward_backward_average(const TensorInput& input,
                                const coordinates::ArrayGeometry& array,
                                const TensorInput& valid_rows,
                                const TensorOutput& output,
                                const TensorOutput& row_status,
                                cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(input.tensor(), "curf_forward_backward_average");
    detail::check_complex_type<T>(output.tensor(), "curf_forward_backward_average");
    coordinates::geometry_detail::call_checked([&](auto* error) {
      return curf_forward_backward_average(&input.tensor(),
                                           coordinates::array_view(array),
                                           valid_rows.get(),
                                           &output.tensor(),
                                           row_status.get(),
                                           stream,
                                           error);
    });
  }

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_forward_backward_average */
  template <typename T>
  void forward_backward_average(const TensorInput& input,
                                const coordinates::ArrayGeometry& array,
                                const TensorOutput& output,
                                cudaStream_t stream = cudaStreamPerThread) {
    forward_backward_average<T>(input, array, nullptr, output, nullptr, stream);
  }

  /** @brief Query host allocation metadata with explicitly checked precision. @see
   * curf_forward_backward_average_requirements */
  template <typename T>
  ProcessingRequirements forward_backward_average_requirements(
      const TensorInput& input,
      const coordinates::ArrayGeometry& array,
      const TensorInput& valid_rows) {
    detail::check_complex_type<T>(input.tensor(), "curf_forward_backward_average_requirements");
    curf_processing_requirements record{};

    const auto query = [&](std::span<std::int64_t> shape) {
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_forward_backward_average_requirements(&input.tensor(),
                                                          coordinates::array_view(array),
                                                          valid_rows.get(),
                                                          &record,
                                                          shape.data(),
                                                          shape.size(),
                                                          error);
      });
    };
    query({});
    std::vector<std::int64_t> shape(static_cast<std::size_t>(record.output.ndim) +
                                    record.validation_status.ndim);

    query(shape);
    return covariance_detail::unpack(record, shape);
  }

  /** @brief Query host allocation metadata with explicitly checked precision. @see
   * curf_forward_backward_average_requirements */
  template <typename T>
  TensorRequirements forward_backward_average_requirements(
      const TensorInput& input,
      const coordinates::ArrayGeometry& array) {
    return forward_backward_average_requirements<T>(input, array, nullptr).output;
  }

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_diagonal_load_absolute */
  template <typename T>
  void diagonal_load_absolute(const TensorInput& input,
                              const TensorInput& valid_rows,
                              const TensorOutput& output,
                              const TensorOutput& row_status,
                              T load,
                              cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(input.tensor(), "curf_diagonal_load_absolute");
    detail::check_complex_type<T>(output.tensor(), "curf_diagonal_load_absolute");
    coordinates::geometry_detail::call_checked([&](auto* error) {
      return curf_diagonal_load_absolute(&input.tensor(),
                                         valid_rows.get(),
                                         &output.tensor(),
                                         row_status.get(),
                                         load,
                                         stream,
                                         error);
    });
  }

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_diagonal_load_absolute */
  template <typename T>
  void diagonal_load_absolute(const TensorInput& input,
                              const TensorOutput& output,
                              T load,
                              cudaStream_t stream = cudaStreamPerThread) {
    diagonal_load_absolute<T>(input, nullptr, output, nullptr, load, stream);
  }

  /** @brief Query host allocation metadata with explicitly checked precision. @see
   * curf_diagonal_load_absolute_requirements */
  template <typename T>
  ProcessingRequirements diagonal_load_absolute_requirements(const TensorInput& input,
                                                             const TensorInput& valid_rows,
                                                             T load) {
    detail::check_complex_type<T>(input.tensor(), "curf_diagonal_load_absolute_requirements");
    curf_processing_requirements record{};

    const auto query = [&](std::span<std::int64_t> shape) {
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_diagonal_load_absolute_requirements(&input.tensor(),
                                                        valid_rows.get(),
                                                        load,
                                                        &record,
                                                        shape.data(),
                                                        shape.size(),
                                                        error);
      });
    };
    query({});
    std::vector<std::int64_t> shape(static_cast<std::size_t>(record.output.ndim) +
                                    record.validation_status.ndim);

    query(shape);
    return covariance_detail::unpack(record, shape);
  }

  /** @brief Query host allocation metadata with explicitly checked precision. @see
   * curf_diagonal_load_absolute_requirements */
  template <typename T>
  TensorRequirements diagonal_load_absolute_requirements(const TensorInput& input, T load) {
    return diagonal_load_absolute_requirements<T>(input, nullptr, load).output;
  }

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_diagonal_load_relative */
  template <typename T>
  void diagonal_load_relative(const TensorInput& input,
                              const TensorInput& valid_rows,
                              const TensorOutput& output,
                              const TensorOutput& row_status,
                              T load,
                              cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(input.tensor(), "curf_diagonal_load_relative");
    detail::check_complex_type<T>(output.tensor(), "curf_diagonal_load_relative");
    coordinates::geometry_detail::call_checked([&](auto* error) {
      return curf_diagonal_load_relative(&input.tensor(),
                                         valid_rows.get(),
                                         &output.tensor(),
                                         row_status.get(),
                                         load,
                                         stream,
                                         error);
    });
  }

  /** @brief Submit work on the caller stream with explicitly checked precision. @see
   * curf_diagonal_load_relative */
  template <typename T>
  void diagonal_load_relative(const TensorInput& input,
                              const TensorOutput& output,
                              T load,
                              cudaStream_t stream = cudaStreamPerThread) {
    diagonal_load_relative<T>(input, nullptr, output, nullptr, load, stream);
  }

  /** @brief Query host allocation metadata with explicitly checked precision. @see
   * curf_diagonal_load_relative_requirements */
  template <typename T>
  ProcessingRequirements diagonal_load_relative_requirements(const TensorInput& input,
                                                             const TensorInput& valid_rows,
                                                             T load) {
    detail::check_complex_type<T>(input.tensor(), "curf_diagonal_load_relative_requirements");
    curf_processing_requirements record{};

    const auto query = [&](std::span<std::int64_t> shape) {
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_diagonal_load_relative_requirements(&input.tensor(),
                                                        valid_rows.get(),
                                                        load,
                                                        &record,
                                                        shape.data(),
                                                        shape.size(),
                                                        error);
      });
    };
    query({});
    std::vector<std::int64_t> shape(static_cast<std::size_t>(record.output.ndim) +
                                    record.validation_status.ndim);

    query(shape);
    return covariance_detail::unpack(record, shape);
  }

  /** @brief Query host allocation metadata with explicitly checked precision. @see
   * curf_diagonal_load_relative_requirements */
  template <typename T>
  TensorRequirements diagonal_load_relative_requirements(const TensorInput& input, T load) {
    return diagonal_load_relative_requirements<T>(input, nullptr, load).output;
  }

}  // namespace curf::signal
#endif
