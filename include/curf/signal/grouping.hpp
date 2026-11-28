// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_GROUPING_HPP_
#define CURF_SIGNAL_GROUPING_HPP_

#include "curf/signal/grouping.h"
#include "curf/signal/sparse.hpp"

namespace curf::signal {
  enum class ClusterOrdering : std::uint32_t {
    component_order = CURF_DBSCAN_COMPONENT_ORDER,
    size_descending = CURF_DBSCAN_SIZE_DESCENDING
  };

  enum class DbscanMetric : std::uint32_t {
    euclidean = CURF_DBSCAN_EUCLIDEAN,
    manhattan = CURF_DBSCAN_MANHATTAN
  };

  struct DbscanOutputs {
    TensorOutput labels, cluster_count, status;
    TensorOutput sizes{}, sizes_overflow{};
    TensorOutput core_mask{};
  };

  struct DbscanOptions {
    TensorInput valid_rows{}, upstream_status{};
    ClusterOrdering ordering = ClusterOrdering::component_order;
    DbscanMetric metric = DbscanMetric::euclidean;
  };

  /** All reductions require status and accept optional group_status.
   * Centroids require centers and omit representatives. All other reductions
   * require representatives. Only nearest-centroid-member also accepts centers.
   */
  struct GroupOutputs {
    TensorOutput status;
    TensorOutput representatives{}, centers{}, group_status{};
  };

  struct GroupOptions {
    TensorInput valid_rows{}, upstream_status{};
  };

  struct GroupCentroidOptions {
    TensorInput weights{}, valid_rows{}, upstream_status{};
  };

  struct DbscanRequirements {
    TensorRequirements labels, cluster_count, status, sizes, sizes_overflow;
  };

  struct GroupRequirements {
    TensorRequirements representatives;
    std::optional<TensorRequirements> centers;
    TensorRequirements group_status, status;
  };

  template <typename T>
  DbscanRequirements dbscan_requirements(const TensorInput& points,
                                         std::int64_t sizes_capacity = 0) {
    const auto& input = points.tensor();
    detail::check_real_type<T>(input);
    curf_dbscan_requirements result{};
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(
        curf_dbscan_requirements_query(&input, sizes_capacity, &result, nullptr, 0, &error),
        error);
    std::vector<std::int64_t> storage(result.labels.ndim + result.status.ndim + result.sizes.ndim);
    curf::detail::checked(curf_dbscan_requirements_query(&input,
                                                         sizes_capacity,
                                                         &result,
                                                         storage.data(),
                                                         storage.size(),
                                                         &error),
                          error);
    const auto shape = std::span(storage);
    const auto labels = shape.first(result.labels.ndim);
    const auto batch = shape.subspan(labels.size(), result.status.ndim);
    const auto sizes = shape.last(result.sizes.ndim);
    using sparse_detail::requirements;
    return {requirements(result.labels, labels),
            requirements(result.cluster_count, batch),
            requirements(result.status, batch),
            requirements(result.sizes, sizes),
            requirements(result.sizes_overflow, batch)};
  }

  /** Extended DBSCAN with Euclidean or Manhattan distance and an optional core mask.
   * A zero radius ignores its feature. With all radii zero, all eligible rows are neighbors.
   * The plain C curf_dbscan entry point requires at least one positive radius.
   */
  template <typename T>
  void dbscan(const TensorInput& points,
              std::span<const double> radii,
              std::int64_t min_points,
              const DbscanOutputs& outputs,
              const DbscanOptions& options = {},
              cudaStream_t stream = cudaStreamPerThread) {
    const auto& input = points.tensor();
    detail::check_real_type<T>(input);
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(curf_dbscan_ex(&input,
                                         options.valid_rows.get(),
                                         options.upstream_status.get(),
                                         radii.data(),
                                         radii.size(),
                                         min_points,
                                         static_cast<std::uint32_t>(options.ordering),
                                         &outputs.labels.tensor(),
                                         &outputs.cluster_count.tensor(),
                                         &outputs.status.tensor(),
                                         outputs.sizes.get(),
                                         outputs.sizes_overflow.get(),
                                         static_cast<std::uint32_t>(options.metric),
                                         outputs.core_mask.get(),
                                         stream,
                                         &error),
                          error);
  }

  template <typename T>
  void dbscan(const TensorInput& points,
              double radius,
              std::int64_t min_points,
              const DbscanOutputs& outputs,
              const DbscanOptions& options = {},
              cudaStream_t stream = cudaStreamPerThread) {
    dbscan<T>(points, std::span(&radius, 1), min_points, outputs, options, stream);
  }

  template <typename T = float>
  GroupRequirements group_requirements(const TensorInput& labels,
                                       std::int64_t capacity,
                                       const TensorInput& points = {}) {
    const auto& input = labels.tensor();
    const auto* values = points.get();
    if (values) detail::check_real_type<T>(*values);
    curf_group_requirements result{};
    curf_error error = CURF_ERROR_INIT;
    curf::detail::checked(
        curf_group_requirements_query(&input, values, capacity, &result, nullptr, 0, &error),
        error);
    std::vector<std::int64_t> storage(result.representatives.ndim + result.centers.ndim +
                                      result.status.ndim);
    curf::detail::checked(curf_group_requirements_query(&input,
                                                        values,
                                                        capacity,
                                                        &result,
                                                        storage.data(),
                                                        storage.size(),
                                                        &error),
                          error);
    const auto shape = std::span(storage);
    const auto rows = shape.first(result.representatives.ndim);
    using sparse_detail::requirements;
    GroupRequirements output{requirements(result.representatives, rows),
                             {},
                             requirements(result.group_status, rows),
                             requirements(result.status, shape.last(result.status.ndim))};
    if (values)
      output.centers =
          requirements(result.centers, shape.subspan(rows.size(), result.centers.ndim));
    return output;
  }

  namespace grouping_detail {
    template <typename T>
    void reduce(std::uint32_t operation,
                const TensorInput& labels,
                const TensorInput& valid_rows,
                std::int64_t group_count,
                const TensorInput& device_count,
                const TensorInput& upstream_status,
                const TensorInput& points,
                const TensorInput& scores_or_weights,
                const TensorInput& supplied_centers,
                const GroupOutputs& outputs,
                cudaStream_t stream) {
      const auto* values = points.get();
      const auto* scores = scores_or_weights.get();
      if (values) detail::check_real_type<T>(*values);
      if (scores) detail::check_real_type<T>(*scores);
      if (const auto* input_centers = supplied_centers.get())
        detail::check_real_type<T>(*input_centers);
      if (const auto* output_centers = outputs.centers.get())
        detail::check_real_type<T>(*output_centers);
      curf_error error = CURF_ERROR_INIT;
      curf::detail::checked(curf_group_reduce(operation,
                                              &labels.tensor(),
                                              valid_rows.get(),
                                              group_count,
                                              device_count.get(),
                                              upstream_status.get(),
                                              values,
                                              scores,
                                              supplied_centers.get(),
                                              outputs.representatives.get(),
                                              outputs.centers.get(),
                                              outputs.group_status.get(),
                                              &outputs.status.tensor(),
                                              stream,
                                              &error),
                            error);
    }
  }  // namespace grouping_detail

  inline void group_first(const TensorInput& labels,
                          std::int64_t group_count,
                          const GroupOutputs& outputs,
                          const GroupOptions& options = {},
                          cudaStream_t stream = cudaStreamPerThread) {
    grouping_detail::reduce<float>(CURF_GROUP_FIRST,
                                   labels,
                                   options.valid_rows,
                                   group_count,
                                   {},
                                   options.upstream_status,
                                   {},
                                   {},
                                   {},
                                   outputs,
                                   stream);
  }

  template <typename T>
  void group_argmax(const TensorInput& labels,
                    std::int64_t group_count,
                    const TensorInput& scores,
                    const GroupOutputs& outputs,
                    const GroupOptions& options = {},
                    cudaStream_t stream = cudaStreamPerThread) {
    grouping_detail::reduce<T>(CURF_GROUP_ARGMAX,
                               labels,
                               options.valid_rows,
                               group_count,
                               {},
                               options.upstream_status,
                               {},
                               scores,
                               {},
                               outputs,
                               stream);
  }

  template <typename T>
  void group_centroids(const TensorInput& labels,
                       std::int64_t group_count,
                       const TensorInput& points,
                       const GroupOutputs& outputs,
                       const GroupCentroidOptions& options = {},
                       cudaStream_t stream = cudaStreamPerThread) {
    grouping_detail::reduce<T>(CURF_GROUP_CENTROID,
                               labels,
                               options.valid_rows,
                               group_count,
                               {},
                               options.upstream_status,
                               points,
                               options.weights,
                               {},
                               outputs,
                               stream);
  }

  template <typename T>
  void group_nearest_members(const TensorInput& labels,
                             std::int64_t group_count,
                             const TensorInput& points,
                             const TensorInput& supplied_centers,
                             const GroupOutputs& outputs,
                             const GroupOptions& options = {},
                             cudaStream_t stream = cudaStreamPerThread) {
    grouping_detail::reduce<T>(CURF_GROUP_NEAREST_MEMBER,
                               labels,
                               options.valid_rows,
                               group_count,
                               {},
                               options.upstream_status,
                               points,
                               {},
                               supplied_centers,
                               outputs,
                               stream);
  }

  template <typename T>
  void group_nearest_centroid_members(const TensorInput& labels,
                                      std::int64_t group_count,
                                      const TensorInput& points,
                                      const GroupOutputs& outputs,
                                      const GroupCentroidOptions& options = {},
                                      cudaStream_t stream = cudaStreamPerThread) {
    grouping_detail::reduce<T>(CURF_GROUP_NEAREST_CENTROID_MEMBER,
                               labels,
                               options.valid_rows,
                               group_count,
                               {},
                               options.upstream_status,
                               points,
                               options.weights,
                               {},
                               outputs,
                               stream);
  }

  inline void group_first(const TensorInput& labels,
                          const TensorInput& device_count,
                          const GroupOutputs& outputs,
                          const GroupOptions& options = {},
                          cudaStream_t stream = cudaStreamPerThread) {
    grouping_detail::reduce<float>(CURF_GROUP_FIRST,
                                   labels,
                                   options.valid_rows,
                                   0,
                                   device_count,
                                   options.upstream_status,
                                   {},
                                   {},
                                   {},
                                   outputs,
                                   stream);
  }

  template <typename T>
  void group_argmax(const TensorInput& labels,
                    const TensorInput& device_count,
                    const TensorInput& scores,
                    const GroupOutputs& outputs,
                    const GroupOptions& options = {},
                    cudaStream_t stream = cudaStreamPerThread) {
    grouping_detail::reduce<T>(CURF_GROUP_ARGMAX,
                               labels,
                               options.valid_rows,
                               0,
                               device_count,
                               options.upstream_status,
                               {},
                               scores,
                               {},
                               outputs,
                               stream);
  }

  template <typename T>
  void group_centroids(const TensorInput& labels,
                       const TensorInput& device_count,
                       const TensorInput& points,
                       const GroupOutputs& outputs,
                       const GroupCentroidOptions& options = {},
                       cudaStream_t stream = cudaStreamPerThread) {
    grouping_detail::reduce<T>(CURF_GROUP_CENTROID,
                               labels,
                               options.valid_rows,
                               0,
                               device_count,
                               options.upstream_status,
                               points,
                               options.weights,
                               {},
                               outputs,
                               stream);
  }

  template <typename T>
  void group_nearest_members(const TensorInput& labels,
                             const TensorInput& device_count,
                             const TensorInput& points,
                             const TensorInput& supplied_centers,
                             const GroupOutputs& outputs,
                             const GroupOptions& options = {},
                             cudaStream_t stream = cudaStreamPerThread) {
    grouping_detail::reduce<T>(CURF_GROUP_NEAREST_MEMBER,
                               labels,
                               options.valid_rows,
                               0,
                               device_count,
                               options.upstream_status,
                               points,
                               {},
                               supplied_centers,
                               outputs,
                               stream);
  }

  template <typename T>
  void group_nearest_centroid_members(const TensorInput& labels,
                                      const TensorInput& device_count,
                                      const TensorInput& points,
                                      const GroupOutputs& outputs,
                                      const GroupCentroidOptions& options = {},
                                      cudaStream_t stream = cudaStreamPerThread) {
    grouping_detail::reduce<T>(CURF_GROUP_NEAREST_CENTROID_MEMBER,
                               labels,
                               options.valid_rows,
                               0,
                               device_count,
                               options.upstream_status,
                               points,
                               options.weights,
                               {},
                               outputs,
                               stream);
  }
}  // namespace curf::signal
#endif
