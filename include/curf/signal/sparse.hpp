// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_SPARSE_HPP_
#define CURF_SIGNAL_SPARSE_HPP_

#include <span>
#include <type_traits>

#include "curf/detail/signal_precision.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/sparse.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  enum class DetectionOrdering : std::uint32_t {
    scan_order = CURF_DETECTION_SCAN_ORDER,
    power_descending = CURF_DETECTION_POWER_DESCENDING
  };

  enum class PartialResults : std::uint32_t {
    require_complete = CURF_REQUIRE_COMPLETE,
    allow_partial = CURF_ALLOW_PARTIAL
  };

  struct SparseRequirements {
    TensorRequirements coordinates, written_count, overflow, status;
  };

  struct DetectionExpansionRequirements {
    TensorRequirements parent_rows, child_slots, written_count, overflow, status;
  };

  namespace sparse_detail {
    inline TensorRequirements requirements(const curf_tensor_requirements& record,
                                           std::span<const std::int64_t> shape) {
      return {record.dtype,
              std::vector<std::int64_t>(shape.begin(), shape.end()),
              record.minimum_alignment,
              record.storage_bytes};
    }

    template <typename T>
    void check_attribute_type(const DLTensor& values) {
      if constexpr (std::is_floating_point_v<T>) {
        detail::check_real_type<T>(values);
      } else {
        static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>);
        const int code = std::is_signed_v<T> ? kDLInt : kDLUInt;
        if (values.dtype.code != code || values.dtype.bits != sizeof(T) * 8 ||
            values.dtype.lanes != 1)
          curf::detail::argument_error("gather_detection_results",
                                       "Attribute dtype does not match T");
      }
    }

    template <typename Query>
    SparseRequirements sparse_requirements(Query&& query) {
      curf_sparse_requirements result{};
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(query(&result, nullptr, 0, &error), error);
      const auto coordinate_rank = static_cast<std::size_t>(result.coordinates.ndim);
      const auto status_rank = static_cast<std::size_t>(result.status.ndim);
      std::vector<std::int64_t> storage(coordinate_rank + status_rank);
      curf::detail::checked(query(&result, storage.data(), storage.size(), &error), error);
      const auto shape = std::span(storage);
      const auto batch = shape.subspan(coordinate_rank);
      return {requirements(result.coordinates, shape.first(coordinate_rank)),
              requirements(result.written_count, batch),
              requirements(result.overflow, batch),
              requirements(result.status, batch)};
    }
  }  // namespace sparse_detail

  inline SparseRequirements compact_detections_requirements(const TensorInput& mask,
                                                            std::uint32_t grid_rank,
                                                            std::int64_t capacity) {
    return sparse_detail::sparse_requirements(
        [&](auto* result, std::int64_t* shape, std::uint64_t size, auto* error) {
          return curf_compact_detections_requirements(&mask.tensor(),
                                                      grid_rank,
                                                      capacity,
                                                      result,
                                                      shape,
                                                      size,
                                                      error);
        });
  }

  template <typename T>
  TensorRequirements local_maxima_requirements(const TensorInput& values,
                                               std::span<const std::int32_t> axes,
                                               std::span<const std::int64_t> radii) {
    const auto& input = values.tensor();
    detail::check_real_type<T>(input);
    if (axes.size() != radii.size())
      curf::detail::argument_error("local_maxima", "Peak axes and radii must have the same size");
    if (axes.size() > 62)
      curf::detail::argument_error("local_maxima", "Peak selection accepts at most 62 axes");
    curf_tensor_requirements result{};
    curf_error error = CURF_ERROR_INIT;
    const auto count = static_cast<std::uint32_t>(axes.size());
    curf::detail::checked(curf_local_maxima_requirements(&input,
                                                         axes.data(),
                                                         radii.data(),
                                                         count,
                                                         &result,
                                                         nullptr,
                                                         0,
                                                         &error),
                          error);
    std::vector<std::int64_t> shape(result.ndim);
    curf::detail::checked(curf_local_maxima_requirements(&input,
                                                         axes.data(),
                                                         radii.data(),
                                                         count,
                                                         &result,
                                                         shape.data(),
                                                         shape.size(),
                                                         &error),
                          error);
    return sparse_detail::requirements(result, shape);
  }

  template <typename T>
  void local_maxima(const TensorInput& values,
                    std::span<const std::int32_t> axes,
                    std::span<const std::int64_t> radii,
                    const TensorOutput& maxima,
                    const TensorInput& candidates = {},
                    cudaStream_t stream = cudaStreamPerThread) {
    const auto& input = values.tensor();
    detail::check_real_type<T>(input);
    if (axes.size() != radii.size())
      curf::detail::argument_error("local_maxima", "Peak axes and radii must have the same size");
    if (axes.size() > 62)
      curf::detail::argument_error("local_maxima", "Peak selection accepts at most 62 axes");
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(curf_local_maxima(&input,
                                            candidates.get(),
                                            axes.data(),
                                            radii.data(),
                                            static_cast<std::uint32_t>(axes.size()),
                                            &maxima.tensor(),
                                            stream,
                                            &error),
                          error);
  }

  template <typename T = float>
  void compact_detections(const TensorInput& mask,
                          std::uint32_t grid_rank,
                          const TensorOutput& coordinates,
                          const TensorOutput& written_count,
                          const TensorOutput& overflow,
                          const TensorOutput& status,
                          const TensorInput& values = {},
                          DetectionOrdering ordering = DetectionOrdering::scan_order,
                          PartialResults partial = PartialResults::require_complete,
                          cudaStream_t stream = cudaStreamPerThread) {
    const auto* power = values.get();
    if (power) detail::check_real_type<T>(*power);
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(curf_compact_detections(&mask.tensor(),
                                                  power,
                                                  grid_rank,
                                                  &coordinates.tensor(),
                                                  &written_count.tensor(),
                                                  &overflow.tensor(),
                                                  &status.tensor(),
                                                  static_cast<std::uint32_t>(ordering),
                                                  static_cast<std::uint32_t>(partial),
                                                  stream,
                                                  &error),
                          error);
  }

  template <typename T>
  ProcessingRequirements detection_mapping_requirements(const TensorInput& indices,
                                                        const TensorInput& values) {
    const auto& input = indices.tensor();
    const auto& real = values.tensor();
    detail::check_real_type<T>(real);
    curf_processing_requirements result{};
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(
        curf_detection_mapping_requirements(&input, &real, &result, nullptr, 0, &error),
        error);
    std::vector<std::int64_t> storage(result.output.ndim);
    curf::detail::checked(curf_detection_mapping_requirements(&input,
                                                              &real,
                                                              &result,
                                                              storage.data(),
                                                              storage.size(),
                                                              &error),
                          error);
    return {sparse_detail::requirements(result.output, storage),
            sparse_detail::requirements(result.validation_status,
                                        std::span(storage).first(result.validation_status.ndim))};
  }

  template <typename T>
  void lookup_detection_coordinates(const TensorInput& indices,
                                    const TensorInput& axis,
                                    const TensorOutput& output,
                                    const TensorOutput& status,
                                    const TensorInput& valid_rows = {},
                                    const TensorInput& upstream_status = {},
                                    cudaStream_t stream = cudaStreamPerThread) {
    const auto& coordinates = axis.tensor();
    detail::check_real_type<T>(coordinates);
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(curf_lookup_detection_coordinates(&indices.tensor(),
                                                            valid_rows.get(),
                                                            &coordinates,
                                                            upstream_status.get(),
                                                            &output.tensor(),
                                                            &status.tensor(),
                                                            stream,
                                                            &error),
                          error);
  }

  inline DetectionExpansionRequirements expand_detection_requirements(
      const TensorInput& child_counts,
      std::int64_t capacity) {
    const auto& input = child_counts.tensor();
    curf_expansion_requirements result{};
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(
        curf_expand_detection_requirements(&input, capacity, &result, nullptr, 0, &error),
        error);
    std::vector<std::int64_t> storage(result.parent_rows.ndim + result.status.ndim);
    curf::detail::checked(curf_expand_detection_requirements(&input,
                                                             capacity,
                                                             &result,
                                                             storage.data(),
                                                             storage.size(),
                                                             &error),
                          error);
    const auto shape = std::span(storage);
    const auto rows = shape.first(result.parent_rows.ndim);
    const auto batch = shape.subspan(rows.size());
    using sparse_detail::requirements;
    return {requirements(result.parent_rows, rows),
            requirements(result.child_slots, rows),
            requirements(result.written_count, batch),
            requirements(result.overflow, batch),
            requirements(result.status, batch)};
  }

  struct ExpandDetectionOutputs {
    TensorOutput parent_rows, child_slots, written_count, overflow, status;
  };

  struct ExpandDetectionOptions {
    TensorInput valid_rows{}, upstream_status{}, upstream_overflow{};
    PartialResults partial = PartialResults::require_complete;
  };

  inline void expand_detection_results(const TensorInput& child_counts,
                                       std::int64_t child_extent,
                                       const ExpandDetectionOutputs& outputs,
                                       const ExpandDetectionOptions& options = {},
                                       cudaStream_t stream = cudaStreamPerThread) {
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(curf_expand_detection_results(&child_counts.tensor(),
                                                        options.valid_rows.get(),
                                                        child_extent,
                                                        options.upstream_status.get(),
                                                        options.upstream_overflow.get(),
                                                        &outputs.parent_rows.tensor(),
                                                        &outputs.child_slots.tensor(),
                                                        &outputs.written_count.tensor(),
                                                        &outputs.overflow.tensor(),
                                                        &outputs.status.tensor(),
                                                        static_cast<std::uint32_t>(options.partial),
                                                        stream,
                                                        &error),
                          error);
  }

  template <typename T>
  ProcessingRequirements gather_detection_requirements(const TensorInput& source,
                                                       const TensorInput& parent_rows,
                                                       bool with_child_slots = true) {
    const auto& values = source.tensor();
    const auto& parents = parent_rows.tensor();
    sparse_detail::check_attribute_type<T>(values);
    curf_processing_requirements result{};
    curf_error error = CURF_ERROR_INIT;
    const auto query =
        with_child_slots ? curf_gather_detection_requirements : curf_gather_parent_requirements;
    curf::detail::checked(query(&values, &parents, &result, nullptr, 0, &error), error);
    std::vector<std::int64_t> shape(result.output.ndim);
    curf::detail::checked(query(&values, &parents, &result, shape.data(), shape.size(), &error),
                          error);
    return {sparse_detail::requirements(result.output, shape),
            sparse_detail::requirements(result.validation_status,
                                        std::span(shape).first(result.validation_status.ndim))};
  }

  struct GatherDetectionOptions {
    TensorInput child_slots{}, valid_rows{}, upstream_status{};
  };

  template <typename T>
  void gather_detection_results(const TensorInput& source,
                                const TensorInput& parent_rows,
                                const TensorOutput& output,
                                const TensorOutput& status,
                                const GatherDetectionOptions& options = {},
                                cudaStream_t stream = cudaStreamPerThread) {
    const auto& values = source.tensor();
    sparse_detail::check_attribute_type<T>(values);
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(curf_gather_detection_results(&values,
                                                        &parent_rows.tensor(),
                                                        options.child_slots.get(),
                                                        options.valid_rows.get(),
                                                        options.upstream_status.get(),
                                                        &output.tensor(),
                                                        &status.tensor(),
                                                        stream,
                                                        &error),
                          error);
  }

}  // namespace curf::signal
#endif
