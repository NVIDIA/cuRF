// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_EIGENSYSTEM_HPP_
#define CURF_SIGNAL_EIGENSYSTEM_HPP_

#include <optional>
#include <span>

#include "curf/detail/numeric_precision.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/eigensystem.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  /** @brief Host allocation guidance for requested covariance eigenpair outputs. */
  struct EigensystemRequirements {
    TensorRequirements eigenvalues;
    std::optional<TensorRequirements> eigenvectors;
    TensorRequirements status;
    std::optional<TensorRequirements> row_count_status;
  };

  /** @brief Host allocation guidance for EFT counts and outcome tensors. */
  struct EftRequirements {
    TensorRequirements num_sources, status;
    std::optional<TensorRequirements> row_count_status;
  };

  namespace eigensystem_detail {
    template <class Call>
    void checked(Call call) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      const auto status = call(&error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

    inline TensorRequirements consume(const curf_tensor_requirements& record,
                                      std::span<const std::int64_t>& remaining) {
      const auto shape = remaining.first(record.ndim);
      remaining = remaining.subspan(record.ndim);
      return {record.dtype,
              {shape.begin(), shape.end()},
              record.minimum_alignment,
              record.storage_bytes};
    }
  }  // namespace eigensystem_detail

  /** @brief Compute ascending covariance eigenvalues and optional paired columns. */
  template <class T>
  void covariance_eigendecompose(const TensorInput& covariance,
                                 const TensorInput& valid_rows,
                                 const TensorOutput& eigenvalues,
                                 const TensorOutput& eigenvectors,
                                 const TensorOutput& status,
                                 const TensorOutput& row_count_status,
                                 cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(covariance.tensor(), "curf_covariance_eigendecompose");
    detail::check_real_type<T>(eigenvalues.tensor());
    if (const auto* v = eigenvectors.get())
      detail::check_complex_type<T>(*v, "curf_covariance_eigendecompose");
    eigensystem_detail::checked([&](auto* error) {
      return curf_covariance_eigendecompose(&covariance.tensor(),
                                            valid_rows.get(),
                                            &eigenvalues.tensor(),
                                            eigenvectors.get(),
                                            &status.tensor(),
                                            row_count_status.get(),
                                            stream,
                                            error);
    });
  }

  /** @brief Decompose every item without supplying a row-count tensor. */
  template <class T>
  void covariance_eigendecompose(const TensorInput& covariance,
                                 const TensorOutput& eigenvalues,
                                 const TensorOutput& eigenvectors,
                                 const TensorOutput& status,
                                 cudaStream_t stream = cudaStreamPerThread) {
    covariance_eigendecompose<T>(covariance,
                                 nullptr,
                                 eigenvalues,
                                 eigenvectors,
                                 status,
                                 nullptr,
                                 stream);
  }

  /** @brief Query matching eigenpair and status storage using host metadata. */
  template <class T>
  EigensystemRequirements covariance_eigendecompose_requirements(
      const TensorInput& covariance,
      bool eigenvectors,
      const TensorInput& valid_rows = nullptr) {
    detail::check_complex_type<T>(covariance.tensor(),
                                  "curf_covariance_eigendecompose_requirements");
    curf_eigensystem_requirements result{};
    const auto query = [&](std::span<std::int64_t> shape) {
      eigensystem_detail::checked([&](auto* error) {
        return curf_covariance_eigendecompose_requirements(&covariance.tensor(),
                                                           valid_rows.get(),
                                                           eigenvectors,
                                                           &result,
                                                           shape.data(),
                                                           shape.size(),
                                                           error);
      });
    };
    query({});
    const std::size_t rank = static_cast<std::size_t>(result.eigenvalues.ndim) +
                             result.eigenvectors.ndim + result.status.ndim +
                             result.row_count_status.ndim;
    std::vector<std::int64_t> storage(rank);
    query(storage);
    std::span<const std::int64_t> shape(storage);
    auto values = eigensystem_detail::consume(result.eigenvalues, shape);
    std::optional<TensorRequirements> vectors, row_status;
    if (result.flags & CURF_EIGENSYSTEM_HAS_EIGENVECTORS)
      vectors = eigensystem_detail::consume(result.eigenvectors, shape);
    auto status = eigensystem_detail::consume(result.status, shape);
    if (result.flags & CURF_REQUIREMENTS_HAS_VALIDATION_STATUS)
      row_status = eigensystem_detail::consume(result.row_count_status, shape);
    return {std::move(values), std::move(vectors), std::move(status), std::move(row_status)};
  }

  namespace eigensystem_detail {
    template <class T>
    void estimate_eft(const TensorInput& eigenvalues,
                      const DLTensor* look_counts,
                      std::int64_t uniform_count,
                      const TensorInput& valid_rows,
                      const TensorOutput& num_sources,
                      const TensorOutput& status,
                      const TensorOutput& row_count_status,
                      double pfa,
                      std::int32_t max_sources,
                      std::int32_t min_sources,
                      cudaStream_t stream) {
      detail::check_real_type<T>(eigenvalues.tensor());
      checked([&](auto* error) {
        if (look_counts)
          return curf_estimate_num_sources_eft(&eigenvalues.tensor(),
                                               look_counts,
                                               valid_rows.get(),
                                               &num_sources.tensor(),
                                               &status.tensor(),
                                               row_count_status.get(),
                                               pfa,
                                               max_sources,
                                               min_sources,
                                               stream,
                                               error);
        return curf_estimate_num_sources_eft_uniform(&eigenvalues.tensor(),
                                                     uniform_count,
                                                     valid_rows.get(),
                                                     &num_sources.tensor(),
                                                     &status.tensor(),
                                                     row_count_status.get(),
                                                     pfa,
                                                     max_sources,
                                                     min_sources,
                                                     stream,
                                                     error);
      });
    }

    template <class T>
    EftRequirements eft_requirements(const TensorInput& eigenvalues,
                                     const DLTensor* look_counts,
                                     std::int64_t uniform_count,
                                     const TensorInput& valid_rows,
                                     double pfa,
                                     std::int32_t max_sources,
                                     std::int32_t min_sources) {
      detail::check_real_type<T>(eigenvalues.tensor());
      curf_eft_requirements result{};
      const auto query = [&](std::span<std::int64_t> shape) {
        checked([&](auto* error) {
          return curf_estimate_num_sources_eft_requirements(&eigenvalues.tensor(),
                                                            look_counts,
                                                            uniform_count,
                                                            valid_rows.get(),
                                                            pfa,
                                                            max_sources,
                                                            min_sources,
                                                            &result,
                                                            shape.data(),
                                                            shape.size(),
                                                            error);
        });
      };
      query({});
      const std::size_t rank = static_cast<std::size_t>(result.num_sources.ndim) +
                               result.status.ndim + result.row_count_status.ndim;
      std::vector<std::int64_t> storage(rank);
      query(storage);
      std::span<const std::int64_t> shape(storage);
      auto sources = consume(result.num_sources, shape);
      auto status = consume(result.status, shape);
      std::optional<TensorRequirements> row_status;
      if (result.flags & CURF_REQUIREMENTS_HAS_VALIDATION_STATUS)
        row_status = consume(result.row_count_status, shape);
      return {std::move(sources), std::move(status), std::move(row_status)};
    }
  }  // namespace eigensystem_detail

  /** @brief Estimate source counts using explicit looks and optional active rows. */
  template <class T>
  void estimate_num_sources_eft(const TensorInput& eigenvalues,
                                const TensorInput& valid_look_count,
                                const TensorInput& valid_rows,
                                const TensorOutput& num_sources,
                                const TensorOutput& status,
                                const TensorOutput& row_count_status,
                                double pfa,
                                std::int32_t max_sources,
                                std::int32_t min_sources,
                                cudaStream_t stream = cudaStreamPerThread) {
    eigensystem_detail::estimate_eft<T>(eigenvalues,
                                        &valid_look_count.tensor(),
                                        0,
                                        valid_rows,
                                        num_sources,
                                        status,
                                        row_count_status,
                                        pfa,
                                        max_sources,
                                        min_sources,
                                        stream);
  }

  /** @brief Estimate source counts with explicit numerical controls. */
  template <class T>
  void estimate_num_sources_eft(const TensorInput& eigenvalues,
                                const TensorInput& valid_look_count,
                                const TensorOutput& num_sources,
                                const TensorOutput& status,
                                double pfa,
                                std::int32_t max_sources,
                                std::int32_t min_sources,
                                cudaStream_t stream = cudaStreamPerThread) {
    estimate_num_sources_eft<T>(eigenvalues,
                                valid_look_count,
                                nullptr,
                                num_sources,
                                status,
                                nullptr,
                                pfa,
                                max_sources,
                                min_sources,
                                stream);
  }

  /** @brief Estimate source counts with the documented defaults. */
  template <class T>
  void estimate_num_sources_eft(const TensorInput& eigenvalues,
                                const TensorInput& valid_look_count,
                                const TensorOutput& num_sources,
                                const TensorOutput& status,
                                cudaStream_t stream = cudaStreamPerThread) {
    estimate_num_sources_eft<T>(eigenvalues,
                                valid_look_count,
                                num_sources,
                                status,
                                CURF_EFT_DEFAULT_PFA,
                                CURF_EFT_DEFAULT_MAX_SOURCES,
                                CURF_EFT_DEFAULT_MIN_SOURCES,
                                stream);
  }

  /** @brief Query EFT count and outcome storage using host metadata. */
  template <class T>
  EftRequirements estimate_num_sources_eft_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& valid_look_count,
      const TensorInput& valid_rows = nullptr,
      double pfa = CURF_EFT_DEFAULT_PFA,
      std::int32_t max_sources = CURF_EFT_DEFAULT_MAX_SOURCES,
      std::int32_t min_sources = CURF_EFT_DEFAULT_MIN_SOURCES) {
    return eigensystem_detail::eft_requirements<T>(eigenvalues,
                                                   &valid_look_count.tensor(),
                                                   0,
                                                   valid_rows,
                                                   pfa,
                                                   max_sources,
                                                   min_sources);
  }

  /** @brief Estimate source counts using explicit looks and optional active rows. */
  template <class T>
  void estimate_num_sources_eft(const TensorInput& eigenvalues,
                                std::int64_t valid_look_count,
                                const TensorInput& valid_rows,
                                const TensorOutput& num_sources,
                                const TensorOutput& status,
                                const TensorOutput& row_count_status,
                                double pfa,
                                std::int32_t max_sources,
                                std::int32_t min_sources,
                                cudaStream_t stream = cudaStreamPerThread) {
    eigensystem_detail::estimate_eft<T>(eigenvalues,
                                        nullptr,
                                        valid_look_count,
                                        valid_rows,
                                        num_sources,
                                        status,
                                        row_count_status,
                                        pfa,
                                        max_sources,
                                        min_sources,
                                        stream);
  }

  /** @brief Estimate source counts with explicit numerical controls. */
  template <class T>
  void estimate_num_sources_eft(const TensorInput& eigenvalues,
                                std::int64_t valid_look_count,
                                const TensorOutput& num_sources,
                                const TensorOutput& status,
                                double pfa,
                                std::int32_t max_sources,
                                std::int32_t min_sources,
                                cudaStream_t stream = cudaStreamPerThread) {
    estimate_num_sources_eft<T>(eigenvalues,
                                valid_look_count,
                                nullptr,
                                num_sources,
                                status,
                                nullptr,
                                pfa,
                                max_sources,
                                min_sources,
                                stream);
  }

  /** @brief Estimate source counts with the documented defaults. */
  template <class T>
  void estimate_num_sources_eft(const TensorInput& eigenvalues,
                                std::int64_t valid_look_count,
                                const TensorOutput& num_sources,
                                const TensorOutput& status,
                                cudaStream_t stream = cudaStreamPerThread) {
    estimate_num_sources_eft<T>(eigenvalues,
                                valid_look_count,
                                num_sources,
                                status,
                                CURF_EFT_DEFAULT_PFA,
                                CURF_EFT_DEFAULT_MAX_SOURCES,
                                CURF_EFT_DEFAULT_MIN_SOURCES,
                                stream);
  }

  /** @brief Query EFT count and outcome storage using host metadata. */
  template <class T>
  EftRequirements estimate_num_sources_eft_requirements(
      const TensorInput& eigenvalues,
      std::int64_t valid_look_count,
      const TensorInput& valid_rows = nullptr,
      double pfa = CURF_EFT_DEFAULT_PFA,
      std::int32_t max_sources = CURF_EFT_DEFAULT_MAX_SOURCES,
      std::int32_t min_sources = CURF_EFT_DEFAULT_MIN_SOURCES) {
    return eigensystem_detail::eft_requirements<T>(eigenvalues,
                                                   nullptr,
                                                   valid_look_count,
                                                   valid_rows,
                                                   pfa,
                                                   max_sources,
                                                   min_sources);
  }
  /** @brief Estimate counts with active rows and the documented EFT defaults. */
  template <class T>
  void estimate_num_sources_eft(const TensorInput& eigenvalues,
                                const TensorInput& valid_look_count,
                                const TensorInput& valid_rows,
                                const TensorOutput& num_sources,
                                const TensorOutput& status,
                                const TensorOutput& row_count_status,
                                cudaStream_t stream = cudaStreamPerThread) {
    estimate_num_sources_eft<T>(eigenvalues,
                                valid_look_count,
                                valid_rows,
                                num_sources,
                                status,
                                row_count_status,
                                CURF_EFT_DEFAULT_PFA,
                                CURF_EFT_DEFAULT_MAX_SOURCES,
                                CURF_EFT_DEFAULT_MIN_SOURCES,
                                stream);
  }

  /** @brief Estimate counts with active rows and the documented EFT defaults. */
  template <class T>
  void estimate_num_sources_eft(const TensorInput& eigenvalues,
                                std::int64_t valid_look_count,
                                const TensorInput& valid_rows,
                                const TensorOutput& num_sources,
                                const TensorOutput& status,
                                const TensorOutput& row_count_status,
                                cudaStream_t stream = cudaStreamPerThread) {
    estimate_num_sources_eft<T>(eigenvalues,
                                valid_look_count,
                                valid_rows,
                                num_sources,
                                status,
                                row_count_status,
                                CURF_EFT_DEFAULT_PFA,
                                CURF_EFT_DEFAULT_MAX_SOURCES,
                                CURF_EFT_DEFAULT_MIN_SOURCES,
                                stream);
  }

}  // namespace curf::signal
#endif
