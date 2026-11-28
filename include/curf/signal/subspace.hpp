// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_SUBSPACE_HPP_
#define CURF_SIGNAL_SUBSPACE_HPP_

#include <optional>
#include <span>

#include "curf/coordinates/array_geometry.hpp"
#include "curf/detail/numeric_precision.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/angle_selection.hpp"
#include "curf/signal/subspace.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  /** @brief Compact host allocation metadata for a spectrum or residual. */
  struct SubspaceRequirements {
    TensorRequirements output, status;
    std::optional<TensorRequirements> row_count_status;
  };

  /** @brief Allocation metadata for combined MUSIC. */
  struct MusicEstimateRequirements {
    AngleSelectionRequirements selection;
    std::optional<TensorRequirements> spectrum;
  };

  namespace subspace_detail {
    template <class Call>
    MusicEstimateRequirements music_requirements(Call&& call, bool include_spectrum) {
      curf_angle_selection_requirements record{};
      curf_tensor_requirements spectrum{};
      const auto query = [&](std::span<std::int64_t> extents) {
        coordinates::geometry_detail::call_checked([&](auto* error) {
          return call(&record,
                      include_spectrum ? &spectrum : nullptr,
                      extents.data(),
                      extents.size(),
                      error);
        });
      };
      query({});
      std::vector<std::int64_t> shape(angle_selection_detail::shape_size(record) + spectrum.ndim);
      query(shape);
      std::span<const std::int64_t> remaining(shape);
      auto result = angle_selection_detail::unpack(record, remaining);
      return {std::move(result),
              include_spectrum ? std::optional{angle_selection_detail::take(spectrum, remaining)}
                               : std::nullopt};
    }

    template <class Call>
    SubspaceRequirements requirements(Call&& call) {
      curf_subspace_requirements record{};
      const auto query = [&](std::span<std::int64_t> shape) {
        coordinates::geometry_detail::call_checked(
            [&](auto* error) { return call(&record, shape.data(), shape.size(), error); });
      };
      query({});
      std::vector<std::int64_t> shape(record.output.ndim + record.status.ndim +
                                      record.row_count_status.ndim);
      query(shape);
      std::span<const std::int64_t> remaining(shape);
      const auto unpack = [&](curf_tensor_requirements role) {
        const auto extents = remaining.first(role.ndim);
        remaining = remaining.subspan(role.ndim);
        return TensorRequirements{role.dtype,
                                  {extents.begin(), extents.end()},
                                  role.minimum_alignment,
                                  role.storage_bytes};
      };
      SubspaceRequirements result{unpack(record.output), unpack(record.status), {}};
      if (record.flags & CURF_REQUIREMENTS_HAS_VALIDATION_STATUS)
        result.row_count_status = unpack(record.row_count_status);
      return result;
    }
  }  // namespace subspace_detail

  namespace subspace_detail {
    template <class T>
    void music_spectrum_from_eigendecomposition_impl(const TensorInput& eigenvalues,
                                                     const TensorInput& eigenvectors,
                                                     const TensorInput& steering,
                                                     const TensorInput& direction_validity,
                                                     const TensorInput& valid_rows,
                                                     const angle_selection_detail::Model& model,
                                                     const TensorOutput& spectrum,
                                                     const TensorOutput& status,
                                                     const TensorOutput& row_count_status,
                                                     cudaStream_t stream) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_music_spectrum_from_eigendecomposition");
      detail::check_complex_type<T>(steering.tensor(),
                                    "curf_music_spectrum_from_eigendecomposition");
      detail::check_real_type<T>(spectrum.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_music_spectrum_from_eigendecomposition(eigenvalues.get(),
                                                           eigenvectors.get(),
                                                           steering.get(),
                                                           direction_validity.get(),
                                                           valid_rows.get(),
                                                           model.scalar,
                                                           model.device.get(),
                                                           spectrum.get(),
                                                           status.get(),
                                                           row_count_status.get(),
                                                           stream,
                                                           error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_music_spectrum_from_eigendecomposition */
  template <class T>
  void music_spectrum_from_eigendecomposition(const TensorInput& eigenvalues,
                                              const TensorInput& eigenvectors,
                                              const TensorInput& steering,
                                              const TensorInput& direction_validity,
                                              const TensorInput& valid_rows,
                                              std::int32_t num_sources,
                                              const TensorOutput& spectrum,
                                              const TensorOutput& status,
                                              const TensorOutput& row_count_status,
                                              cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        row_count_status,
        stream);
  }

  /** @see curf_music_spectrum_from_eigendecomposition */
  template <class T>
  void music_spectrum_from_eigendecomposition(const TensorInput& eigenvalues,
                                              const TensorInput& eigenvectors,
                                              const TensorInput& steering,
                                              std::int32_t num_sources,
                                              const TensorOutput& spectrum,
                                              const TensorOutput& status,
                                              cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        nullptr,
        stream);
  }

  /** @see curf_music_spectrum_from_eigendecomposition */
  template <class T>
  void music_spectrum_from_eigendecomposition(const TensorInput& eigenvalues,
                                              const TensorInput& eigenvectors,
                                              const TensorInput& steering,
                                              const TensorInput& direction_validity,
                                              const TensorInput& valid_rows,
                                              const TensorInput& num_sources,
                                              const TensorOutput& spectrum,
                                              const TensorOutput& status,
                                              const TensorOutput& row_count_status,
                                              cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        row_count_status,
        stream);
  }

  /** @see curf_music_spectrum_from_eigendecomposition */
  template <class T>
  void music_spectrum_from_eigendecomposition(const TensorInput& eigenvalues,
                                              const TensorInput& eigenvectors,
                                              const TensorInput& steering,
                                              const TensorInput& num_sources,
                                              const TensorOutput& spectrum,
                                              const TensorOutput& status,
                                              cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        nullptr,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    SubspaceRequirements music_spectrum_from_eigendecomposition_requirements_impl(
        const TensorInput& eigenvalues,
        const TensorInput& eigenvectors,
        const TensorInput& steering,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_music_spectrum_from_eigendecomposition_requirements");
      detail::check_complex_type<T>(steering.tensor(),
                                    "curf_music_spectrum_from_eigendecomposition_requirements");
      return subspace_detail::requirements(
          [&](auto* record, auto* shape, auto capacity, auto* error) {
            return curf_music_spectrum_from_eigendecomposition_requirements(
                eigenvalues.get(),
                eigenvectors.get(),
                steering.get(),
                direction_validity.get(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                record,
                shape,
                capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_music_spectrum_from_eigendecomposition_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t num_sources) {
    return subspace_detail::music_spectrum_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources));
  }

  /** @see curf_music_spectrum_from_eigendecomposition_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      std::int32_t num_sources) {
    return subspace_detail::music_spectrum_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources));
  }

  /** @see curf_music_spectrum_from_eigendecomposition_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& num_sources) {
    return subspace_detail::music_spectrum_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources));
  }

  /** @see curf_music_spectrum_from_eigendecomposition_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& num_sources) {
    return subspace_detail::music_spectrum_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources));
  }

  namespace subspace_detail {
    template <class T>
    void music_spectrum_from_covariance_impl(const TensorInput& covariance,
                                             const TensorInput& steering,
                                             const TensorInput& direction_validity,
                                             const TensorInput& valid_rows,
                                             const angle_selection_detail::Model& model,
                                             const TensorOutput& spectrum,
                                             const TensorOutput& status,
                                             const TensorOutput& row_count_status,
                                             cudaStream_t stream) {
      detail::check_complex_type<T>(covariance.tensor(), "curf_music_spectrum_from_covariance");
      detail::check_complex_type<T>(steering.tensor(), "curf_music_spectrum_from_covariance");
      detail::check_real_type<T>(spectrum.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_music_spectrum_from_covariance(covariance.get(),
                                                   steering.get(),
                                                   direction_validity.get(),
                                                   valid_rows.get(),
                                                   model.scalar,
                                                   model.device.get(),
                                                   spectrum.get(),
                                                   status.get(),
                                                   row_count_status.get(),
                                                   stream,
                                                   error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_music_spectrum_from_covariance */
  template <class T>
  void music_spectrum_from_covariance(const TensorInput& covariance,
                                      const TensorInput& steering,
                                      const TensorInput& direction_validity,
                                      const TensorInput& valid_rows,
                                      std::int32_t num_sources,
                                      const TensorOutput& spectrum,
                                      const TensorOutput& status,
                                      const TensorOutput& row_count_status,
                                      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_covariance_impl<T>(
        covariance,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        row_count_status,
        stream);
  }

  /** @see curf_music_spectrum_from_covariance */
  template <class T>
  void music_spectrum_from_covariance(const TensorInput& covariance,
                                      const TensorInput& steering,
                                      std::int32_t num_sources,
                                      const TensorOutput& spectrum,
                                      const TensorOutput& status,
                                      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_covariance_impl<T>(
        covariance,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        nullptr,
        stream);
  }

  /** @see curf_music_spectrum_from_covariance */
  template <class T>
  void music_spectrum_from_covariance(const TensorInput& covariance,
                                      const TensorInput& steering,
                                      const TensorInput& direction_validity,
                                      const TensorInput& valid_rows,
                                      const TensorInput& num_sources,
                                      const TensorOutput& spectrum,
                                      const TensorOutput& status,
                                      const TensorOutput& row_count_status,
                                      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_covariance_impl<T>(
        covariance,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        row_count_status,
        stream);
  }

  /** @see curf_music_spectrum_from_covariance */
  template <class T>
  void music_spectrum_from_covariance(const TensorInput& covariance,
                                      const TensorInput& steering,
                                      const TensorInput& num_sources,
                                      const TensorOutput& spectrum,
                                      const TensorOutput& status,
                                      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_covariance_impl<T>(
        covariance,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        nullptr,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    SubspaceRequirements music_spectrum_from_covariance_requirements_impl(
        const TensorInput& covariance,
        const TensorInput& steering,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model) {
      detail::check_complex_type<T>(covariance.tensor(),
                                    "curf_music_spectrum_from_covariance_requirements");
      detail::check_complex_type<T>(steering.tensor(),
                                    "curf_music_spectrum_from_covariance_requirements");
      return subspace_detail::requirements(
          [&](auto* record, auto* shape, auto capacity, auto* error) {
            return curf_music_spectrum_from_covariance_requirements(covariance.get(),
                                                                    steering.get(),
                                                                    direction_validity.get(),
                                                                    valid_rows.get(),
                                                                    model.scalar,
                                                                    model.device.get(),
                                                                    record,
                                                                    shape,
                                                                    capacity,
                                                                    error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_music_spectrum_from_covariance_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t num_sources) {
    return subspace_detail::music_spectrum_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources));
  }

  /** @see curf_music_spectrum_from_covariance_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_covariance_requirements(const TensorInput& covariance,
                                                                   const TensorInput& steering,
                                                                   std::int32_t num_sources) {
    return subspace_detail::music_spectrum_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources));
  }

  /** @see curf_music_spectrum_from_covariance_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& num_sources) {
    return subspace_detail::music_spectrum_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources));
  }

  /** @see curf_music_spectrum_from_covariance_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_covariance_requirements(const TensorInput& covariance,
                                                                   const TensorInput& steering,
                                                                   const TensorInput& num_sources) {
    return subspace_detail::music_spectrum_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources));
  }

  namespace subspace_detail {
    template <class T>
    void music_spectrum_from_snapshots_impl(const TensorInput& snapshots,
                                            const TensorInput& look_mask,
                                            const TensorInput& steering,
                                            const TensorInput& direction_validity,
                                            const TensorInput& valid_rows,
                                            const angle_selection_detail::Model& model,
                                            const TensorOutput& spectrum,
                                            const TensorOutput& status,
                                            const TensorOutput& row_count_status,
                                            cudaStream_t stream) {
      detail::check_complex_type<T>(snapshots.tensor(), "curf_music_spectrum_from_snapshots");
      detail::check_complex_type<T>(steering.tensor(), "curf_music_spectrum_from_snapshots");
      detail::check_real_type<T>(spectrum.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_music_spectrum_from_snapshots(snapshots.get(),
                                                  look_mask.get(),
                                                  steering.get(),
                                                  direction_validity.get(),
                                                  valid_rows.get(),
                                                  model.scalar,
                                                  model.device.get(),
                                                  spectrum.get(),
                                                  status.get(),
                                                  row_count_status.get(),
                                                  stream,
                                                  error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_music_spectrum_from_snapshots */
  template <class T>
  void music_spectrum_from_snapshots(const TensorInput& snapshots,
                                     const TensorInput& look_mask,
                                     const TensorInput& steering,
                                     const TensorInput& direction_validity,
                                     const TensorInput& valid_rows,
                                     std::int32_t num_sources,
                                     const TensorOutput& spectrum,
                                     const TensorOutput& status,
                                     const TensorOutput& row_count_status,
                                     cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        row_count_status,
        stream);
  }

  /** @see curf_music_spectrum_from_snapshots */
  template <class T>
  void music_spectrum_from_snapshots(const TensorInput& snapshots,
                                     const TensorInput& steering,
                                     std::int32_t num_sources,
                                     const TensorOutput& spectrum,
                                     const TensorOutput& status,
                                     cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        nullptr,
        stream);
  }

  /** @see curf_music_spectrum_from_snapshots */
  template <class T>
  void music_spectrum_from_snapshots(const TensorInput& snapshots,
                                     const TensorInput& look_mask,
                                     const TensorInput& steering,
                                     const TensorInput& direction_validity,
                                     const TensorInput& valid_rows,
                                     const TensorInput& num_sources,
                                     const TensorOutput& spectrum,
                                     const TensorOutput& status,
                                     const TensorOutput& row_count_status,
                                     cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        row_count_status,
        stream);
  }

  /** @see curf_music_spectrum_from_snapshots */
  template <class T>
  void music_spectrum_from_snapshots(const TensorInput& snapshots,
                                     const TensorInput& steering,
                                     const TensorInput& num_sources,
                                     const TensorOutput& spectrum,
                                     const TensorOutput& status,
                                     cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::music_spectrum_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        status,
        nullptr,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    SubspaceRequirements music_spectrum_from_snapshots_requirements_impl(
        const TensorInput& snapshots,
        const TensorInput& look_mask,
        const TensorInput& steering,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model) {
      detail::check_complex_type<T>(snapshots.tensor(),
                                    "curf_music_spectrum_from_snapshots_requirements");
      detail::check_complex_type<T>(steering.tensor(),
                                    "curf_music_spectrum_from_snapshots_requirements");
      return subspace_detail::requirements(
          [&](auto* record, auto* shape, auto capacity, auto* error) {
            return curf_music_spectrum_from_snapshots_requirements(snapshots.get(),
                                                                   look_mask.get(),
                                                                   steering.get(),
                                                                   direction_validity.get(),
                                                                   valid_rows.get(),
                                                                   model.scalar,
                                                                   model.device.get(),
                                                                   record,
                                                                   shape,
                                                                   capacity,
                                                                   error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_music_spectrum_from_snapshots_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const TensorInput& steering,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t num_sources) {
    return subspace_detail::music_spectrum_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources));
  }

  /** @see curf_music_spectrum_from_snapshots_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_snapshots_requirements(const TensorInput& snapshots,
                                                                  const TensorInput& steering,
                                                                  std::int32_t num_sources) {
    return subspace_detail::music_spectrum_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources));
  }

  /** @see curf_music_spectrum_from_snapshots_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const TensorInput& steering,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& num_sources) {
    return subspace_detail::music_spectrum_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        steering,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources));
  }

  /** @see curf_music_spectrum_from_snapshots_requirements */
  template <class T>
  SubspaceRequirements music_spectrum_from_snapshots_requirements(const TensorInput& snapshots,
                                                                  const TensorInput& steering,
                                                                  const TensorInput& num_sources) {
    return subspace_detail::music_spectrum_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        steering,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources));
  }

  /** @see curf_rank_one_residual */
  template <class T>
  void rank_one_residual(const TensorInput& snapshots,
                         const TensorInput& expected_response,
                         const TensorInput& look_mask,
                         const TensorInput& valid_rows,
                         const TensorOutput& residual,
                         const TensorOutput& status,
                         const TensorOutput& row_count_status,
                         cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(snapshots.tensor(), "curf_rank_one_residual");
    detail::check_complex_type<T>(expected_response.tensor(), "curf_rank_one_residual");
    detail::check_real_type<T>(residual.tensor());
    coordinates::geometry_detail::call_checked([&](auto* error) {
      return curf_rank_one_residual(snapshots.get(),
                                    expected_response.get(),
                                    look_mask.get(),
                                    valid_rows.get(),
                                    residual.get(),
                                    status.get(),
                                    row_count_status.get(),
                                    stream,
                                    error);
    });
  }

  /** @see curf_rank_one_residual */
  template <class T>
  void rank_one_residual(const TensorInput& snapshots,
                         const TensorInput& expected_response,
                         const TensorOutput& residual,
                         const TensorOutput& status,
                         cudaStream_t stream = cudaStreamPerThread) {
    rank_one_residual<T>(snapshots,
                         expected_response,
                         nullptr,
                         nullptr,
                         residual,
                         status,
                         nullptr,
                         stream);
  }

  /** @see curf_rank_one_residual_requirements */
  template <class T>
  SubspaceRequirements rank_one_residual_requirements(const TensorInput& snapshots,
                                                      const TensorInput& expected_response,
                                                      const TensorInput& look_mask,
                                                      const TensorInput& valid_rows) {
    detail::check_complex_type<T>(snapshots.tensor(), "curf_rank_one_residual_requirements");
    detail::check_complex_type<T>(expected_response.tensor(),
                                  "curf_rank_one_residual_requirements");
    return subspace_detail::requirements(
        [&](auto* record, auto* shape, auto capacity, auto* error) {
          return curf_rank_one_residual_requirements(snapshots.get(),
                                                     expected_response.get(),
                                                     look_mask.get(),
                                                     valid_rows.get(),
                                                     record,
                                                     shape,
                                                     capacity,
                                                     error);
        });
  }

  /** @see curf_rank_one_residual_requirements */
  template <class T>
  SubspaceRequirements rank_one_residual_requirements(const TensorInput& snapshots,
                                                      const TensorInput& expected_response) {
    return rank_one_residual_requirements<T>(snapshots, expected_response, nullptr, nullptr);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_root_music_from_eigendecomposition_impl(
        const TensorInput& eigenvalues,
        const TensorInput& eigenvectors,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        const TensorOutput& row_count_status,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        cudaStream_t stream) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_estimate_root_music_from_eigendecomposition");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_root_music_from_eigendecomposition(
            eigenvalues.get(),
            eigenvectors.get(),
            coordinates::array_view(array),
            reference,
            valid_rows.get(),
            model.scalar,
            model.device.get(),
            angles.get(),
            written_count.get(),
            overflow.get(),
            status.get(),
            row_count_status.get(),
            static_cast<std::uint8_t>(ordering),
            static_cast<std::uint8_t>(partial_results),
            convention.c_record(),
            stream,
            error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_root_music_from_eigendecomposition */
  template <class T>
  void estimate_root_music_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_root_music_from_eigendecomposition */
  template <class T>
  void estimate_root_music_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_root_music_from_eigendecomposition */
  template <class T>
  void estimate_root_music_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_root_music_from_eigendecomposition */
  template <class T>
  void estimate_root_music_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_root_music_from_covariance_impl(const TensorInput& covariance,
                                                  const coordinates::ArrayGeometry& array,
                                                  coordinates::Direction reference,
                                                  const TensorInput& valid_rows,
                                                  const angle_selection_detail::Model& model,
                                                  const TensorOutput& angles,
                                                  const TensorOutput& written_count,
                                                  const TensorOutput& overflow,
                                                  const TensorOutput& status,
                                                  const TensorOutput& row_count_status,
                                                  DirectionOrdering ordering,
                                                  PartialAngleResults partial_results,
                                                  const coordinates::AngleConvention& convention,
                                                  cudaStream_t stream) {
      detail::check_complex_type<T>(covariance.tensor(),
                                    "curf_estimate_root_music_from_covariance");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_root_music_from_covariance(covariance.get(),
                                                        coordinates::array_view(array),
                                                        reference,
                                                        valid_rows.get(),
                                                        model.scalar,
                                                        model.device.get(),
                                                        angles.get(),
                                                        written_count.get(),
                                                        overflow.get(),
                                                        status.get(),
                                                        row_count_status.get(),
                                                        static_cast<std::uint8_t>(ordering),
                                                        static_cast<std::uint8_t>(partial_results),
                                                        convention.c_record(),
                                                        stream,
                                                        error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_root_music_from_covariance */
  template <class T>
  void estimate_root_music_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_root_music_from_covariance */
  template <class T>
  void estimate_root_music_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_root_music_from_covariance */
  template <class T>
  void estimate_root_music_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_root_music_from_covariance */
  template <class T>
  void estimate_root_music_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_root_music_from_snapshots_impl(const TensorInput& snapshots,
                                                 const TensorInput& look_mask,
                                                 const coordinates::ArrayGeometry& array,
                                                 coordinates::Direction reference,
                                                 const TensorInput& valid_rows,
                                                 const angle_selection_detail::Model& model,
                                                 const TensorOutput& angles,
                                                 const TensorOutput& written_count,
                                                 const TensorOutput& overflow,
                                                 const TensorOutput& status,
                                                 const TensorOutput& row_count_status,
                                                 DirectionOrdering ordering,
                                                 PartialAngleResults partial_results,
                                                 const coordinates::AngleConvention& convention,
                                                 cudaStream_t stream) {
      detail::check_complex_type<T>(snapshots.tensor(), "curf_estimate_root_music_from_snapshots");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_root_music_from_snapshots(snapshots.get(),
                                                       look_mask.get(),
                                                       coordinates::array_view(array),
                                                       reference,
                                                       valid_rows.get(),
                                                       model.scalar,
                                                       model.device.get(),
                                                       angles.get(),
                                                       written_count.get(),
                                                       overflow.get(),
                                                       status.get(),
                                                       row_count_status.get(),
                                                       static_cast<std::uint8_t>(ordering),
                                                       static_cast<std::uint8_t>(partial_results),
                                                       convention.c_record(),
                                                       stream,
                                                       error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_root_music_from_snapshots */
  template <class T>
  void estimate_root_music_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_root_music_from_snapshots */
  template <class T>
  void estimate_root_music_from_snapshots(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_root_music_from_snapshots */
  template <class T>
  void estimate_root_music_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_root_music_from_snapshots */
  template <class T>
  void estimate_root_music_from_snapshots(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_root_music_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_esprit_from_eigendecomposition_impl(
        const TensorInput& eigenvalues,
        const TensorInput& eigenvectors,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        const TensorOutput& row_count_status,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        cudaStream_t stream) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_estimate_esprit_from_eigendecomposition");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_esprit_from_eigendecomposition(
            eigenvalues.get(),
            eigenvectors.get(),
            coordinates::array_view(array),
            reference,
            valid_rows.get(),
            model.scalar,
            model.device.get(),
            angles.get(),
            written_count.get(),
            overflow.get(),
            status.get(),
            row_count_status.get(),
            static_cast<std::uint8_t>(ordering),
            static_cast<std::uint8_t>(partial_results),
            convention.c_record(),
            stream,
            error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_esprit_from_covariance_impl(const TensorInput& covariance,
                                              const coordinates::ArrayGeometry& array,
                                              coordinates::Direction reference,
                                              const TensorInput& valid_rows,
                                              const angle_selection_detail::Model& model,
                                              const TensorOutput& angles,
                                              const TensorOutput& written_count,
                                              const TensorOutput& overflow,
                                              const TensorOutput& status,
                                              const TensorOutput& row_count_status,
                                              DirectionOrdering ordering,
                                              PartialAngleResults partial_results,
                                              const coordinates::AngleConvention& convention,
                                              cudaStream_t stream) {
      detail::check_complex_type<T>(covariance.tensor(), "curf_estimate_esprit_from_covariance");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_esprit_from_covariance(covariance.get(),
                                                    coordinates::array_view(array),
                                                    reference,
                                                    valid_rows.get(),
                                                    model.scalar,
                                                    model.device.get(),
                                                    angles.get(),
                                                    written_count.get(),
                                                    overflow.get(),
                                                    status.get(),
                                                    row_count_status.get(),
                                                    static_cast<std::uint8_t>(ordering),
                                                    static_cast<std::uint8_t>(partial_results),
                                                    convention.c_record(),
                                                    stream,
                                                    error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_from_covariance */
  template <class T>
  void estimate_esprit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_from_covariance */
  template <class T>
  void estimate_esprit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_from_covariance */
  template <class T>
  void estimate_esprit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_from_covariance */
  template <class T>
  void estimate_esprit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_esprit_from_snapshots_impl(const TensorInput& snapshots,
                                             const TensorInput& look_mask,
                                             const coordinates::ArrayGeometry& array,
                                             coordinates::Direction reference,
                                             const TensorInput& valid_rows,
                                             const angle_selection_detail::Model& model,
                                             const TensorOutput& angles,
                                             const TensorOutput& written_count,
                                             const TensorOutput& overflow,
                                             const TensorOutput& status,
                                             const TensorOutput& row_count_status,
                                             DirectionOrdering ordering,
                                             PartialAngleResults partial_results,
                                             const coordinates::AngleConvention& convention,
                                             cudaStream_t stream) {
      detail::check_complex_type<T>(snapshots.tensor(), "curf_estimate_esprit_from_snapshots");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_esprit_from_snapshots(snapshots.get(),
                                                   look_mask.get(),
                                                   coordinates::array_view(array),
                                                   reference,
                                                   valid_rows.get(),
                                                   model.scalar,
                                                   model.device.get(),
                                                   angles.get(),
                                                   written_count.get(),
                                                   overflow.get(),
                                                   status.get(),
                                                   row_count_status.get(),
                                                   static_cast<std::uint8_t>(ordering),
                                                   static_cast<std::uint8_t>(partial_results),
                                                   convention.c_record(),
                                                   stream,
                                                   error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_from_snapshots */
  template <class T>
  void estimate_esprit_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_from_snapshots */
  template <class T>
  void estimate_esprit_from_snapshots(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_from_snapshots */
  template <class T>
  void estimate_esprit_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_from_snapshots */
  template <class T>
  void estimate_esprit_from_snapshots(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_esprit_explicit_from_eigendecomposition_impl(
        const TensorInput& eigenvalues,
        const TensorInput& eigenvectors,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        const TensorOutput& row_count_status,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        cudaStream_t stream) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_estimate_esprit_explicit_from_eigendecomposition");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_esprit_explicit_from_eigendecomposition(
            eigenvalues.get(),
            eigenvectors.get(),
            coordinates::array_view(array),
            reference,
            reference_indices.data(),
            reference_indices.size(),
            shifted_indices.data(),
            shifted_indices.size(),
            valid_rows.get(),
            model.scalar,
            model.device.get(),
            angles.get(),
            written_count.get(),
            overflow.get(),
            status.get(),
            row_count_status.get(),
            static_cast<std::uint8_t>(ordering),
            static_cast<std::uint8_t>(partial_results),
            convention.c_record(),
            stream,
            error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_explicit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_explicit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_explicit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_explicit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_explicit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_explicit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_explicit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_explicit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_esprit_explicit_from_covariance_impl(
        const TensorInput& covariance,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        const TensorOutput& row_count_status,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        cudaStream_t stream) {
      detail::check_complex_type<T>(covariance.tensor(),
                                    "curf_estimate_esprit_explicit_from_covariance");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_esprit_explicit_from_covariance(
            covariance.get(),
            coordinates::array_view(array),
            reference,
            reference_indices.data(),
            reference_indices.size(),
            shifted_indices.data(),
            shifted_indices.size(),
            valid_rows.get(),
            model.scalar,
            model.device.get(),
            angles.get(),
            written_count.get(),
            overflow.get(),
            status.get(),
            row_count_status.get(),
            static_cast<std::uint8_t>(ordering),
            static_cast<std::uint8_t>(partial_results),
            convention.c_record(),
            stream,
            error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_explicit_from_covariance */
  template <class T>
  void estimate_esprit_explicit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_explicit_from_covariance */
  template <class T>
  void estimate_esprit_explicit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_explicit_from_covariance */
  template <class T>
  void estimate_esprit_explicit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_explicit_from_covariance */
  template <class T>
  void estimate_esprit_explicit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_esprit_explicit_from_snapshots_impl(
        const TensorInput& snapshots,
        const TensorInput& look_mask,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        const TensorOutput& row_count_status,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        cudaStream_t stream) {
      detail::check_complex_type<T>(snapshots.tensor(),
                                    "curf_estimate_esprit_explicit_from_snapshots");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_esprit_explicit_from_snapshots(
            snapshots.get(),
            look_mask.get(),
            coordinates::array_view(array),
            reference,
            reference_indices.data(),
            reference_indices.size(),
            shifted_indices.data(),
            shifted_indices.size(),
            valid_rows.get(),
            model.scalar,
            model.device.get(),
            angles.get(),
            written_count.get(),
            overflow.get(),
            status.get(),
            row_count_status.get(),
            static_cast<std::uint8_t>(ordering),
            static_cast<std::uint8_t>(partial_results),
            convention.c_record(),
            stream,
            error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_explicit_from_snapshots */
  template <class T>
  void estimate_esprit_explicit_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_explicit_from_snapshots */
  template <class T>
  void estimate_esprit_explicit_from_snapshots(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_explicit_from_snapshots */
  template <class T>
  void estimate_esprit_explicit_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_explicit_from_snapshots */
  template <class T>
  void estimate_esprit_explicit_from_snapshots(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_explicit_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_esprit_dual_explicit_from_eigendecomposition_impl(
        const TensorInput& eigenvalues,
        const TensorInput& eigenvectors,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        std::span<const std::int64_t> second_reference_indices,
        std::span<const std::int64_t> second_shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        const TensorOutput& row_count_status,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        cudaStream_t stream) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_estimate_esprit_dual_explicit_from_eigendecomposition");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_esprit_dual_explicit_from_eigendecomposition(
            eigenvalues.get(),
            eigenvectors.get(),
            coordinates::array_view(array),
            reference,
            reference_indices.data(),
            reference_indices.size(),
            shifted_indices.data(),
            shifted_indices.size(),
            second_reference_indices.data(),
            second_reference_indices.size(),
            second_shifted_indices.data(),
            second_shifted_indices.size(),
            valid_rows.get(),
            model.scalar,
            model.device.get(),
            angles.get(),
            written_count.get(),
            overflow.get(),
            status.get(),
            row_count_status.get(),
            static_cast<std::uint8_t>(ordering),
            static_cast<std::uint8_t>(partial_results),
            convention.c_record(),
            stream,
            error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_dual_explicit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_dual_explicit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_dual_explicit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_dual_explicit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_eigendecomposition */
  template <class T>
  void estimate_esprit_dual_explicit_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_esprit_dual_explicit_from_covariance_impl(
        const TensorInput& covariance,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        std::span<const std::int64_t> second_reference_indices,
        std::span<const std::int64_t> second_shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        const TensorOutput& row_count_status,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        cudaStream_t stream) {
      detail::check_complex_type<T>(covariance.tensor(),
                                    "curf_estimate_esprit_dual_explicit_from_covariance");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_esprit_dual_explicit_from_covariance(
            covariance.get(),
            coordinates::array_view(array),
            reference,
            reference_indices.data(),
            reference_indices.size(),
            shifted_indices.data(),
            shifted_indices.size(),
            second_reference_indices.data(),
            second_reference_indices.size(),
            second_shifted_indices.data(),
            second_shifted_indices.size(),
            valid_rows.get(),
            model.scalar,
            model.device.get(),
            angles.get(),
            written_count.get(),
            overflow.get(),
            status.get(),
            row_count_status.get(),
            static_cast<std::uint8_t>(ordering),
            static_cast<std::uint8_t>(partial_results),
            convention.c_record(),
            stream,
            error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_dual_explicit_from_covariance */
  template <class T>
  void estimate_esprit_dual_explicit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_covariance */
  template <class T>
  void estimate_esprit_dual_explicit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_covariance */
  template <class T>
  void estimate_esprit_dual_explicit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_covariance */
  template <class T>
  void estimate_esprit_dual_explicit_from_covariance(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_covariance_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_esprit_dual_explicit_from_snapshots_impl(
        const TensorInput& snapshots,
        const TensorInput& look_mask,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        std::span<const std::int64_t> second_reference_indices,
        std::span<const std::int64_t> second_shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        const TensorOutput& row_count_status,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        cudaStream_t stream) {
      detail::check_complex_type<T>(snapshots.tensor(),
                                    "curf_estimate_esprit_dual_explicit_from_snapshots");
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_esprit_dual_explicit_from_snapshots(
            snapshots.get(),
            look_mask.get(),
            coordinates::array_view(array),
            reference,
            reference_indices.data(),
            reference_indices.size(),
            shifted_indices.data(),
            shifted_indices.size(),
            second_reference_indices.data(),
            second_reference_indices.size(),
            second_shifted_indices.data(),
            second_shifted_indices.size(),
            valid_rows.get(),
            model.scalar,
            model.device.get(),
            angles.get(),
            written_count.get(),
            overflow.get(),
            status.get(),
            row_count_status.get(),
            static_cast<std::uint8_t>(ordering),
            static_cast<std::uint8_t>(partial_results),
            convention.c_record(),
            stream,
            error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_dual_explicit_from_snapshots */
  template <class T>
  void estimate_esprit_dual_explicit_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_snapshots */
  template <class T>
  void estimate_esprit_dual_explicit_from_snapshots(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      std::int32_t num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_snapshots */
  template <class T>
  void estimate_esprit_dual_explicit_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        ordering,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_snapshots */
  template <class T>
  void estimate_esprit_dual_explicit_from_snapshots(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& num_sources,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_esprit_dual_explicit_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        ordering,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_music_from_eigendecomposition_impl(const TensorInput& eigenvalues,
                                                     const TensorInput& eigenvectors,
                                                     const TensorInput& steering,
                                                     const TensorInput& directions,
                                                     const TensorInput& direction_validity,
                                                     const TensorInput& valid_rows,
                                                     const angle_selection_detail::Model& model,
                                                     const TensorOutput& spectrum,
                                                     const TensorOutput& angles,
                                                     const TensorOutput& written_count,
                                                     const TensorOutput& overflow,
                                                     const TensorOutput& status,
                                                     const TensorOutput& row_count_status,
                                                     double minimum_separation_rad,
                                                     PartialAngleResults partial_results,
                                                     const coordinates::AngleConvention& convention,
                                                     cudaStream_t stream) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_estimate_music_from_eigendecomposition");
      detail::check_complex_type<T>(steering.tensor(),
                                    "curf_estimate_music_from_eigendecomposition");
      detail::check_real_type<T>(directions.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_music_from_eigendecomposition(
            eigenvalues.get(),
            eigenvectors.get(),
            steering.get(),
            directions.get(),
            direction_validity.get(),
            valid_rows.get(),
            model.scalar,
            model.device.get(),
            spectrum.get(),
            angles.get(),
            written_count.get(),
            overflow.get(),
            status.get(),
            row_count_status.get(),
            minimum_separation_rad,
            static_cast<std::uint8_t>(partial_results),
            convention.c_record(),
            stream,
            error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_music_from_eigendecomposition */
  template <class T>
  void estimate_music_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_music_from_eigendecomposition */
  template <class T>
  void estimate_music_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& directions,
      std::int32_t num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_music_from_eigendecomposition */
  template <class T>
  void estimate_music_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_music_from_eigendecomposition */
  template <class T>
  void estimate_music_from_eigendecomposition(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_eigendecomposition_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_music_from_covariance_impl(const TensorInput& covariance,
                                             const TensorInput& steering,
                                             const TensorInput& directions,
                                             const TensorInput& direction_validity,
                                             const TensorInput& valid_rows,
                                             const angle_selection_detail::Model& model,
                                             const TensorOutput& spectrum,
                                             const TensorOutput& angles,
                                             const TensorOutput& written_count,
                                             const TensorOutput& overflow,
                                             const TensorOutput& status,
                                             const TensorOutput& row_count_status,
                                             double minimum_separation_rad,
                                             PartialAngleResults partial_results,
                                             const coordinates::AngleConvention& convention,
                                             cudaStream_t stream) {
      detail::check_complex_type<T>(covariance.tensor(), "curf_estimate_music_from_covariance");
      detail::check_complex_type<T>(steering.tensor(), "curf_estimate_music_from_covariance");
      detail::check_real_type<T>(directions.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_music_from_covariance(covariance.get(),
                                                   steering.get(),
                                                   directions.get(),
                                                   direction_validity.get(),
                                                   valid_rows.get(),
                                                   model.scalar,
                                                   model.device.get(),
                                                   spectrum.get(),
                                                   angles.get(),
                                                   written_count.get(),
                                                   overflow.get(),
                                                   status.get(),
                                                   row_count_status.get(),
                                                   minimum_separation_rad,
                                                   static_cast<std::uint8_t>(partial_results),
                                                   convention.c_record(),
                                                   stream,
                                                   error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_music_from_covariance */
  template <class T>
  void estimate_music_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_music_from_covariance */
  template <class T>
  void estimate_music_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      std::int32_t num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_music_from_covariance */
  template <class T>
  void estimate_music_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_music_from_covariance */
  template <class T>
  void estimate_music_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  namespace subspace_detail {
    template <class T>
    void estimate_music_from_snapshots_impl(const TensorInput& snapshots,
                                            const TensorInput& look_mask,
                                            const TensorInput& steering,
                                            const TensorInput& directions,
                                            const TensorInput& direction_validity,
                                            const TensorInput& valid_rows,
                                            const angle_selection_detail::Model& model,
                                            const TensorOutput& spectrum,
                                            const TensorOutput& angles,
                                            const TensorOutput& written_count,
                                            const TensorOutput& overflow,
                                            const TensorOutput& status,
                                            const TensorOutput& row_count_status,
                                            double minimum_separation_rad,
                                            PartialAngleResults partial_results,
                                            const coordinates::AngleConvention& convention,
                                            cudaStream_t stream) {
      detail::check_complex_type<T>(snapshots.tensor(), "curf_estimate_music_from_snapshots");
      detail::check_complex_type<T>(steering.tensor(), "curf_estimate_music_from_snapshots");
      detail::check_real_type<T>(directions.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_estimate_music_from_snapshots(snapshots.get(),
                                                  look_mask.get(),
                                                  steering.get(),
                                                  directions.get(),
                                                  direction_validity.get(),
                                                  valid_rows.get(),
                                                  model.scalar,
                                                  model.device.get(),
                                                  spectrum.get(),
                                                  angles.get(),
                                                  written_count.get(),
                                                  overflow.get(),
                                                  status.get(),
                                                  row_count_status.get(),
                                                  minimum_separation_rad,
                                                  static_cast<std::uint8_t>(partial_results),
                                                  convention.c_record(),
                                                  stream,
                                                  error);
      });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_music_from_snapshots */
  template <class T>
  void estimate_music_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_music_from_snapshots */
  template <class T>
  void estimate_music_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& directions,
      std::int32_t num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_music_from_snapshots */
  template <class T>
  void estimate_music_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_snapshots_impl<T>(
        snapshots,
        look_mask,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_estimate_music_from_snapshots */
  template <class T>
  void estimate_music_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& num_sources,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    subspace_detail::estimate_music_from_snapshots_impl<T>(
        snapshots,
        nullptr,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        stream);
  }

  /** @see curf_rank_one_residual_from_angles */
  template <class T>
  void rank_one_residual_from_angles(const TensorInput& snapshots,
                                     const TensorInput& baseline_angles,
                                     const TensorInput& look_mask,
                                     const coordinates::ArrayGeometry& array,
                                     const coordinates::AngleConvention& convention,
                                     const TensorInput& valid_rows,
                                     const TensorOutput& residual,
                                     const TensorOutput& status,
                                     const TensorOutput& row_count_status,
                                     cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(snapshots.tensor(), "curf_rank_one_residual_from_angles");
    detail::check_real_type<T>(baseline_angles.tensor());
    detail::check_real_type<T>(residual.tensor());
    coordinates::geometry_detail::call_checked([&](auto* error) {
      return curf_rank_one_residual_from_angles(snapshots.get(),
                                                baseline_angles.get(),
                                                look_mask.get(),
                                                coordinates::array_view(array),
                                                convention.c_record(),
                                                valid_rows.get(),
                                                residual.get(),
                                                status.get(),
                                                row_count_status.get(),
                                                stream,
                                                error);
    });
  }

  /** @see curf_rank_one_residual_from_angles */
  template <class T>
  void rank_one_residual_from_angles(const TensorInput& snapshots,
                                     const TensorInput& baseline_angles,
                                     const coordinates::ArrayGeometry& array,
                                     const coordinates::AngleConvention& convention,
                                     const TensorOutput& residual,
                                     const TensorOutput& status,
                                     cudaStream_t stream = cudaStreamPerThread) {
    rank_one_residual_from_angles<T>(snapshots,
                                     baseline_angles,
                                     nullptr,
                                     array,
                                     convention,
                                     nullptr,
                                     residual,
                                     status,
                                     nullptr,
                                     stream);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_root_music_from_eigendecomposition_requirements_impl(
        const TensorInput& eigenvalues,
        const TensorInput& eigenvectors,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_estimate_root_music_from_eigendecomposition");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_root_music_from_eigendecomposition_requirements(
                eigenvalues.get(),
                eigenvectors.get(),
                coordinates::array_view(array),
                reference,
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_root_music_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_root_music_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_root_music_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_root_music_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_root_music_from_covariance_requirements_impl(
        const TensorInput& covariance,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(covariance.tensor(),
                                    "curf_estimate_root_music_from_covariance");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_root_music_from_covariance_requirements(
                covariance.get(),
                coordinates::array_view(array),
                reference,
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_root_music_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_root_music_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_root_music_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_root_music_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_root_music_from_snapshots_requirements_impl(
        const TensorInput& snapshots,
        const TensorInput& look_mask,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(snapshots.tensor(), "curf_estimate_root_music_from_snapshots");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_root_music_from_snapshots_requirements(
                snapshots.get(),
                look_mask.get(),
                coordinates::array_view(array),
                reference,
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_root_music_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_root_music_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_snapshots_requirements(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_root_music_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_root_music_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_root_music_from_snapshots_requirements(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_root_music_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_esprit_from_eigendecomposition_requirements_impl(
        const TensorInput& eigenvalues,
        const TensorInput& eigenvectors,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_estimate_esprit_from_eigendecomposition");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_esprit_from_eigendecomposition_requirements(
                eigenvalues.get(),
                eigenvectors.get(),
                coordinates::array_view(array),
                reference,
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_esprit_from_covariance_requirements_impl(
        const TensorInput& covariance,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(covariance.tensor(), "curf_estimate_esprit_from_covariance");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_esprit_from_covariance_requirements(
                covariance.get(),
                coordinates::array_view(array),
                reference,
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_esprit_from_snapshots_requirements_impl(
        const TensorInput& snapshots,
        const TensorInput& look_mask,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(snapshots.tensor(), "curf_estimate_esprit_from_snapshots");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_esprit_from_snapshots_requirements(
                snapshots.get(),
                look_mask.get(),
                coordinates::array_view(array),
                reference,
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_esprit_explicit_from_eigendecomposition_requirements_impl(
        const TensorInput& eigenvalues,
        const TensorInput& eigenvectors,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_estimate_esprit_explicit_from_eigendecomposition");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_esprit_explicit_from_eigendecomposition_requirements(
                eigenvalues.get(),
                eigenvectors.get(),
                coordinates::array_view(array),
                reference,
                reference_indices.data(),
                reference_indices.size(),
                shifted_indices.data(),
                shifted_indices.size(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_explicit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_explicit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_explicit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_explicit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_esprit_explicit_from_covariance_requirements_impl(
        const TensorInput& covariance,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(covariance.tensor(),
                                    "curf_estimate_esprit_explicit_from_covariance");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_esprit_explicit_from_covariance_requirements(
                covariance.get(),
                coordinates::array_view(array),
                reference,
                reference_indices.data(),
                reference_indices.size(),
                shifted_indices.data(),
                shifted_indices.size(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_explicit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_explicit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_explicit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_explicit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_esprit_explicit_from_snapshots_requirements_impl(
        const TensorInput& snapshots,
        const TensorInput& look_mask,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(snapshots.tensor(),
                                    "curf_estimate_esprit_explicit_from_snapshots");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_esprit_explicit_from_snapshots_requirements(
                snapshots.get(),
                look_mask.get(),
                coordinates::array_view(array),
                reference,
                reference_indices.data(),
                reference_indices.size(),
                shifted_indices.data(),
                shifted_indices.size(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_explicit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_explicit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_explicit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        reference_indices,
        shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_explicit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_explicit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_explicit_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        reference_indices,
        shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements
    estimate_esprit_dual_explicit_from_eigendecomposition_requirements_impl(
        const TensorInput& eigenvalues,
        const TensorInput& eigenvectors,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        std::span<const std::int64_t> second_reference_indices,
        std::span<const std::int64_t> second_shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_estimate_esprit_dual_explicit_from_eigendecomposition");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_esprit_dual_explicit_from_eigendecomposition_requirements(
                eigenvalues.get(),
                eigenvectors.get(),
                coordinates::array_view(array),
                reference,
                reference_indices.data(),
                reference_indices.size(),
                shifted_indices.data(),
                shifted_indices.size(),
                second_reference_indices.data(),
                second_reference_indices.size(),
                second_shifted_indices.data(),
                second_shifted_indices.size(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_dual_explicit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_eigendecomposition_requirements_impl<
        T>(eigenvalues,
           eigenvectors,
           array,
           reference,
           reference_indices,
           shifted_indices,
           second_reference_indices,
           second_shifted_indices,
           valid_rows,
           angle_selection_detail::model(num_sources),
           angle_capacity,
           ordering,
           partial_results,
           convention);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_eigendecomposition_requirements_impl<
        T>(eigenvalues,
           eigenvectors,
           array,
           reference,
           reference_indices,
           shifted_indices,
           second_reference_indices,
           second_shifted_indices,
           nullptr,
           angle_selection_detail::model(num_sources),
           angle_capacity,
           ordering,
           partial_results,
           convention);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_eigendecomposition_requirements_impl<
        T>(eigenvalues,
           eigenvectors,
           array,
           reference,
           reference_indices,
           shifted_indices,
           second_reference_indices,
           second_shifted_indices,
           valid_rows,
           angle_selection_detail::model(num_sources),
           angle_capacity,
           ordering,
           partial_results,
           convention);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_eigendecomposition_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_eigendecomposition_requirements_impl<
        T>(eigenvalues,
           eigenvectors,
           array,
           reference,
           reference_indices,
           shifted_indices,
           second_reference_indices,
           second_shifted_indices,
           nullptr,
           angle_selection_detail::model(num_sources),
           angle_capacity,
           ordering,
           partial_results,
           convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_esprit_dual_explicit_from_covariance_requirements_impl(
        const TensorInput& covariance,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        std::span<const std::int64_t> second_reference_indices,
        std::span<const std::int64_t> second_shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(covariance.tensor(),
                                    "curf_estimate_esprit_dual_explicit_from_covariance");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_esprit_dual_explicit_from_covariance_requirements(
                covariance.get(),
                coordinates::array_view(array),
                reference,
                reference_indices.data(),
                reference_indices.size(),
                shifted_indices.data(),
                shifted_indices.size(),
                second_reference_indices.data(),
                second_reference_indices.size(),
                second_shifted_indices.data(),
                second_shifted_indices.size(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_dual_explicit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_covariance_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_covariance_requirements(
      const TensorInput& covariance,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_covariance_requirements_impl<T>(
        covariance,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    AngleSelectionRequirements estimate_esprit_dual_explicit_from_snapshots_requirements_impl(
        const TensorInput& snapshots,
        const TensorInput& look_mask,
        const coordinates::ArrayGeometry& array,
        coordinates::Direction reference,
        std::span<const std::int64_t> reference_indices,
        std::span<const std::int64_t> shifted_indices,
        std::span<const std::int64_t> second_reference_indices,
        std::span<const std::int64_t> second_shifted_indices,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        DirectionOrdering ordering,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(snapshots.tensor(),
                                    "curf_estimate_esprit_dual_explicit_from_snapshots");
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_esprit_dual_explicit_from_snapshots_requirements(
                snapshots.get(),
                look_mask.get(),
                coordinates::array_view(array),
                reference,
                reference_indices.data(),
                reference_indices.size(),
                shifted_indices.data(),
                shifted_indices.size(),
                second_reference_indices.data(),
                second_reference_indices.size(),
                second_shifted_indices.data(),
                second_shifted_indices.size(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                static_cast<std::uint8_t>(ordering),
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_esprit_dual_explicit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  /** @see curf_estimate_esprit_dual_explicit_from_snapshots_requirements */
  template <class T>
  AngleSelectionRequirements estimate_esprit_dual_explicit_from_snapshots_requirements(
      const TensorInput& snapshots,
      const coordinates::ArrayGeometry& array,
      coordinates::Direction reference,
      std::span<const std::int64_t> reference_indices,
      std::span<const std::int64_t> shifted_indices,
      std::span<const std::int64_t> second_reference_indices,
      std::span<const std::int64_t> second_shifted_indices,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      DirectionOrdering ordering = DirectionOrdering::native,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_esprit_dual_explicit_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        array,
        reference,
        reference_indices,
        shifted_indices,
        second_reference_indices,
        second_shifted_indices,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        ordering,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    MusicEstimateRequirements estimate_music_from_eigendecomposition_requirements_impl(
        const TensorInput& eigenvalues,
        const TensorInput& eigenvectors,
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool include_spectrum,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_real_type<T>(eigenvalues.tensor());
      detail::check_complex_type<T>(eigenvectors.tensor(),
                                    "curf_estimate_music_from_eigendecomposition");
      detail::check_complex_type<T>(steering.tensor(),
                                    "curf_estimate_music_from_eigendecomposition");
      detail::check_real_type<T>(directions.tensor());
      return subspace_detail::music_requirements(
          [&](auto* result, auto* spectrum_result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_music_from_eigendecomposition_requirements(
                eigenvalues.get(),
                eigenvectors.get(),
                steering.get(),
                directions.get(),
                direction_validity.get(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                minimum_separation_rad,
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                spectrum_result,
                result,
                shapes,
                shape_capacity,
                error);
          },
          include_spectrum);
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_music_from_eigendecomposition_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_estimate_music_from_eigendecomposition_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& directions,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_estimate_music_from_eigendecomposition_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_estimate_music_from_eigendecomposition_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_eigendecomposition_requirements(
      const TensorInput& eigenvalues,
      const TensorInput& eigenvectors,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_eigendecomposition_requirements_impl<T>(
        eigenvalues,
        eigenvectors,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    MusicEstimateRequirements estimate_music_from_covariance_requirements_impl(
        const TensorInput& covariance,
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool include_spectrum,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(covariance.tensor(), "curf_estimate_music_from_covariance");
      detail::check_complex_type<T>(steering.tensor(), "curf_estimate_music_from_covariance");
      detail::check_real_type<T>(directions.tensor());
      return subspace_detail::music_requirements(
          [&](auto* result, auto* spectrum_result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_music_from_covariance_requirements(
                covariance.get(),
                steering.get(),
                directions.get(),
                direction_validity.get(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                minimum_separation_rad,
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                spectrum_result,
                result,
                shapes,
                shape_capacity,
                error);
          },
          include_spectrum);
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_music_from_covariance_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_estimate_music_from_covariance_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_estimate_music_from_covariance_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_estimate_music_from_covariance_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  namespace subspace_detail {
    template <class T>
    MusicEstimateRequirements estimate_music_from_snapshots_requirements_impl(
        const TensorInput& snapshots,
        const TensorInput& look_mask,
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool include_spectrum,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(snapshots.tensor(), "curf_estimate_music_from_snapshots");
      detail::check_complex_type<T>(steering.tensor(), "curf_estimate_music_from_snapshots");
      detail::check_real_type<T>(directions.tensor());
      return subspace_detail::music_requirements(
          [&](auto* result, auto* spectrum_result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_estimate_music_from_snapshots_requirements(
                snapshots.get(),
                look_mask.get(),
                steering.get(),
                directions.get(),
                direction_validity.get(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                minimum_separation_rad,
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                angle_capacity,
                spectrum_result,
                result,
                shapes,
                shape_capacity,
                error);
          },
          include_spectrum);
    }
  }  // namespace subspace_detail

  /** @see curf_estimate_music_from_snapshots_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_estimate_music_from_snapshots_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& directions,
      std::int32_t num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_estimate_music_from_snapshots_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& look_mask,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_snapshots_requirements_impl<T>(
        snapshots,
        look_mask,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_estimate_music_from_snapshots_requirements */
  template <class T>
  MusicEstimateRequirements estimate_music_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& num_sources,
      std::int64_t angle_capacity,
      bool include_spectrum = false,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return subspace_detail::estimate_music_from_snapshots_requirements_impl<T>(
        snapshots,
        nullptr,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(num_sources),
        angle_capacity,
        include_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_rank_one_residual_from_angles_requirements */
  template <class T>
  SubspaceRequirements rank_one_residual_from_angles_requirements(
      const TensorInput& snapshots,
      const TensorInput& baseline_angles,
      const TensorInput& look_mask,
      const coordinates::ArrayGeometry& array,
      const coordinates::AngleConvention& convention,
      const TensorInput& valid_rows) {
    detail::check_complex_type<T>(snapshots.tensor(), "curf_rank_one_residual_from_angles");
    detail::check_real_type<T>(baseline_angles.tensor());
    return subspace_detail::requirements(
        [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
          return curf_rank_one_residual_from_angles_requirements(snapshots.get(),
                                                                 baseline_angles.get(),
                                                                 look_mask.get(),
                                                                 coordinates::array_view(array),
                                                                 convention.c_record(),
                                                                 valid_rows.get(),
                                                                 result,
                                                                 shapes,
                                                                 shape_capacity,
                                                                 error);
        });
  }

  /** @see curf_rank_one_residual_from_angles_requirements */
  template <class T>
  SubspaceRequirements rank_one_residual_from_angles_requirements(
      const TensorInput& snapshots,
      const TensorInput& baseline_angles,
      const coordinates::ArrayGeometry& array,
      const coordinates::AngleConvention& convention) {
    return rank_one_residual_from_angles_requirements<T>(snapshots,
                                                         baseline_angles,
                                                         nullptr,
                                                         array,
                                                         convention,
                                                         nullptr);
  }

}  // namespace curf::signal
#endif
