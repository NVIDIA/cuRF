// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_BEAMFORMING_HPP_
#define CURF_SIGNAL_BEAMFORMING_HPP_

#include <array>
#include <concepts>
#include <optional>
#include <span>
#include <utility>

#include "curf/detail/numeric_precision.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/angle_selection.hpp"
#include "curf/signal/beamforming.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  enum class MvdrStatus : std::uint32_t {
    success = CURF_MVDR_SUCCESS,
    inactive = CURF_MVDR_INACTIVE,
    no_looks = CURF_MVDR_NO_LOOKS,
    invalid_covariance = CURF_MVDR_INVALID_COVARIANCE,
    invalid_direction = CURF_MVDR_INVALID_DIRECTION
  };

  enum class MvdrOutputs : std::uint32_t {
    weights = CURF_MVDR_WEIGHTS,
    spectrum = CURF_MVDR_SPECTRUM,
    weights_and_spectrum = CURF_MVDR_WEIGHTS | CURF_MVDR_SPECTRUM
  };

  struct BartlettRequirements {
    TensorRequirements spectrum;
    std::optional<TensorRequirements> look_counts, row_count_status;
  };

  struct MvdrRequirements {
    std::optional<TensorRequirements> weights, spectrum;
    TensorRequirements direction_status;
    std::optional<TensorRequirements> row_count_status;
  };

  struct BeamformingAngleRequirements {
    AngleSelectionRequirements selection;
    std::optional<TensorRequirements> spectrum, look_counts, direction_status;
  };

  namespace beamforming_detail {
    template <class Call>
    void checked(Call call) {
      check_contract();
      curf_error error = CURF_ERROR_INIT;
      const auto status = call(&error);
      if (status != CURF_SUCCESS) throw Error(status, error);
    }

    template <class Record>
    auto fields(const Record& record) {
      if constexpr (std::is_same_v<Record, curf_processing_requirements>) {
        return std::array{&record.output, &record.validation_status};
      } else if constexpr (std::is_same_v<Record, curf_bartlett_requirements>) {
        return std::array{&record.spectrum, &record.look_counts, &record.row_count_status};
      } else {
        return std::array{&record.weights,
                          &record.spectrum,
                          &record.direction_status,
                          &record.row_count_status};
      }
    }

    template <class Record, class Call>
    auto query(Call call) {
      Record record{};
      const auto fetch = [&](std::int64_t* shape, std::size_t capacity) {
        checked([&](auto* error) { return call(&record, shape, capacity, error); });
      };
      fetch(nullptr, 0);
      std::size_t rank = 0;
      for (const auto* field : fields(record)) rank += field->ndim;
      std::vector<std::int64_t> shape(rank);
      fetch(shape.data(), shape.size());
      std::size_t offset = 0;
      const auto unpack = [&](const curf_tensor_requirements& field) {
        const auto dims = std::span(shape).subspan(offset, field.ndim);
        offset += field.ndim;
        return TensorRequirements{field.dtype,
                                  {dims.begin(), dims.end()},
                                  field.minimum_alignment,
                                  field.storage_bytes};
      };
      const auto optional = [&](const curf_tensor_requirements& field,
                                std::uint32_t flag) -> std::optional<TensorRequirements> {
        if (record.flags & flag) return unpack(field);
        return std::nullopt;
      };
      constexpr auto rows = CURF_REQUIREMENTS_HAS_VALIDATION_STATUS;
      if constexpr (std::is_same_v<Record, curf_processing_requirements>) {
        return ProcessingRequirements{unpack(record.output),
                                      optional(record.validation_status, rows)};
      } else if constexpr (std::is_same_v<Record, curf_bartlett_requirements>) {
        return BartlettRequirements{unpack(record.spectrum),
                                    optional(record.look_counts, CURF_BARTLETT_HAS_LOOK_COUNTS),
                                    optional(record.row_count_status, rows)};
      } else {
        return MvdrRequirements{optional(record.weights, CURF_MVDR_WEIGHTS),
                                optional(record.spectrum, CURF_MVDR_SPECTRUM),
                                unpack(record.direction_status),
                                optional(record.row_count_status, rows)};
      }
    }

    template <class T>
    void check_mvdr_outputs(const DLTensor* weights, const DLTensor* spectrum) {
      if (weights) detail::check_complex_type<T>(*weights);
      if (spectrum) detail::check_real_type<T>(*spectrum);
    }
    template <class Call>
    BeamformingAngleRequirements query_angles(bool spectrum,
                                              bool looks,
                                              bool directions,
                                              Call call) {
      curf_angle_selection_requirements selection{};
      curf_tensor_requirements p{}, k{}, d{};
      const auto fetch = [&](std::span<std::int64_t> shapes) {
        checked([&](auto* error) {
          return call(spectrum ? &p : nullptr,
                      looks ? &k : nullptr,
                      directions ? &d : nullptr,
                      &selection,
                      shapes.data(),
                      shapes.size(),
                      error);
        });
      };
      fetch({});
      std::vector<std::int64_t> shape(angle_selection_detail::shape_size(selection) + p.ndim +
                                      k.ndim + d.ndim);
      fetch(shape);
      std::span<const std::int64_t> remaining(shape);
      BeamformingAngleRequirements result{angle_selection_detail::unpack(selection, remaining),
                                          {},
                                          {},
                                          {}};
      if (spectrum) result.spectrum = angle_selection_detail::take(p, remaining);
      if (looks) result.look_counts = angle_selection_detail::take(k, remaining);
      if (directions) result.direction_status = angle_selection_detail::take(d, remaining);
      return result;
    }
  }  // namespace beamforming_detail

  /** @brief Apply caller-supplied unconjugated weights as w^H x. @see curf_beamform */
  template <class T>
  void beamform(const TensorInput& samples,
                const TensorInput& weights,
                const TensorInput& valid_rows,
                const TensorOutput& output,
                const TensorOutput& row_count_status,
                int channel_axis,
                cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(samples.tensor());
    detail::check_complex_type<T>(weights.tensor());
    detail::check_complex_type<T>(output.tensor());
    beamforming_detail::checked([&](auto* error) {
      return curf_beamform(&samples.tensor(),
                           &weights.tensor(),
                           valid_rows.get(),
                           &output.tensor(),
                           row_count_status.get(),
                           channel_axis,
                           stream,
                           error);
    });
  }

  /** @brief Size the requested outputs using host metadata. @see curf_beamform_requirements */
  template <class T>
  ProcessingRequirements beamform_requirements(const TensorInput& samples,
                                               const TensorInput& weights,
                                               const TensorInput& valid_rows,
                                               int channel_axis) {
    detail::check_complex_type<T>(samples.tensor());
    detail::check_complex_type<T>(weights.tensor());
    return beamforming_detail::query<curf_processing_requirements>(
        [&](auto* req, auto* shape, auto capacity, auto* error) {
          return curf_beamform_requirements(&samples.tensor(),
                                            &weights.tensor(),
                                            valid_rows.get(),
                                            channel_axis,
                                            req,
                                            shape,
                                            capacity,
                                            error);
        });
  }

  /** @brief Compute mean valid-look Bartlett power. @see curf_bartlett_spectrum_from_snapshots
   */
  template <class T>
  void bartlett_spectrum_from_snapshots(const TensorInput& snapshots,
                                        const TensorInput& steering,
                                        const TensorInput& mask,
                                        const TensorInput& direction_validity,
                                        const TensorInput& valid_rows,
                                        const TensorOutput& spectrum,
                                        const TensorOutput& look_counts,
                                        const TensorOutput& row_count_status,
                                        cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(snapshots.tensor());
    detail::check_complex_type<T>(steering.tensor());
    detail::check_real_type<T>(spectrum.tensor());
    beamforming_detail::checked([&](auto* error) {
      return curf_bartlett_spectrum_from_snapshots(&snapshots.tensor(),
                                                   &steering.tensor(),
                                                   mask.get(),
                                                   direction_validity.get(),
                                                   valid_rows.get(),
                                                   &spectrum.tensor(),
                                                   look_counts.get(),
                                                   row_count_status.get(),
                                                   stream,
                                                   error);
    });
  }

  /** @brief Size the requested outputs using host metadata. @see
   * curf_bartlett_spectrum_from_snapshots_requirements */
  template <class T>
  BartlettRequirements bartlett_spectrum_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      bool report_look_counts) {
    detail::check_complex_type<T>(snapshots.tensor());
    detail::check_complex_type<T>(steering.tensor());
    return beamforming_detail::query<curf_bartlett_requirements>(
        [&](auto* req, auto* shape, auto capacity, auto* error) {
          return curf_bartlett_spectrum_from_snapshots_requirements(&snapshots.tensor(),
                                                                    &steering.tensor(),
                                                                    mask.get(),
                                                                    direction_validity.get(),
                                                                    valid_rows.get(),
                                                                    report_look_counts,
                                                                    req,
                                                                    shape,
                                                                    capacity,
                                                                    error);
        });
  }

  /** @brief Compute Bartlett power from a supplied covariance. @see
   * curf_bartlett_spectrum_from_covariance */
  template <class T>
  void bartlett_spectrum_from_covariance(const TensorInput& covariance,
                                         const TensorInput& steering,
                                         const TensorInput& direction_validity,
                                         const TensorInput& valid_rows,
                                         const TensorOutput& spectrum,
                                         const TensorOutput& row_count_status,
                                         cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(covariance.tensor());
    detail::check_complex_type<T>(steering.tensor());
    detail::check_real_type<T>(spectrum.tensor());
    beamforming_detail::checked([&](auto* error) {
      return curf_bartlett_spectrum_from_covariance(&covariance.tensor(),
                                                    &steering.tensor(),
                                                    direction_validity.get(),
                                                    valid_rows.get(),
                                                    &spectrum.tensor(),
                                                    row_count_status.get(),
                                                    stream,
                                                    error);
    });
  }

  /** @brief Size the requested outputs using host metadata. @see
   * curf_bartlett_spectrum_from_covariance_requirements */
  template <class T>
  ProcessingRequirements bartlett_spectrum_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows) {
    detail::check_complex_type<T>(covariance.tensor());
    detail::check_complex_type<T>(steering.tensor());
    return beamforming_detail::query<curf_processing_requirements>(
        [&](auto* req, auto* shape, auto capacity, auto* error) {
          return curf_bartlett_spectrum_from_covariance_requirements(&covariance.tensor(),
                                                                     &steering.tensor(),
                                                                     direction_validity.get(),
                                                                     valid_rows.get(),
                                                                     req,
                                                                     shape,
                                                                     capacity,
                                                                     error);
        });
  }

  /** @brief Compute the selected MVDR outputs using one factorization and a shared solve. @see
   * curf_mvdr_from_covariance */
  template <class T>
  void mvdr_from_covariance(const TensorInput& covariance,
                            const TensorInput& steering,
                            const TensorInput& direction_validity,
                            const TensorInput& valid_rows,
                            const TensorOutput& weights,
                            const TensorOutput& spectrum,
                            const TensorOutput& direction_status,
                            const TensorOutput& row_count_status,
                            cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(covariance.tensor());
    detail::check_complex_type<T>(steering.tensor());
    beamforming_detail::check_mvdr_outputs<T>(weights.get(), spectrum.get());
    beamforming_detail::checked([&](auto* error) {
      return curf_mvdr_from_covariance(&covariance.tensor(),
                                       &steering.tensor(),
                                       direction_validity.get(),
                                       valid_rows.get(),
                                       weights.get(),
                                       spectrum.get(),
                                       &direction_status.tensor(),
                                       row_count_status.get(),
                                       stream,
                                       error);
    });
  }

  /** @brief Size the requested outputs using host metadata. @see
   * curf_mvdr_from_covariance_requirements */
  template <class T>
  MvdrRequirements mvdr_from_covariance_requirements(const TensorInput& covariance,
                                                     const TensorInput& steering,
                                                     const TensorInput& direction_validity,
                                                     const TensorInput& valid_rows,
                                                     MvdrOutputs outputs) {
    detail::check_complex_type<T>(covariance.tensor());
    detail::check_complex_type<T>(steering.tensor());
    return beamforming_detail::query<curf_mvdr_requirements>(
        [&](auto* req, auto* shape, auto capacity, auto* error) {
          return curf_mvdr_from_covariance_requirements(&covariance.tensor(),
                                                        &steering.tensor(),
                                                        direction_validity.get(),
                                                        valid_rows.get(),
                                                        static_cast<std::uint32_t>(outputs),
                                                        req,
                                                        shape,
                                                        capacity,
                                                        error);
        });
  }

  /** @brief Form sample covariance and compute the selected MVDR outputs. @see
   * curf_mvdr_from_snapshots */
  template <class T>
  void mvdr_from_snapshots(const TensorInput& snapshots,
                           const TensorInput& steering,
                           const TensorInput& mask,
                           const TensorInput& direction_validity,
                           const TensorInput& valid_rows,
                           const TensorOutput& weights,
                           const TensorOutput& spectrum,
                           const TensorOutput& direction_status,
                           const TensorOutput& row_count_status,
                           cudaStream_t stream = cudaStreamPerThread) {
    detail::check_complex_type<T>(snapshots.tensor());
    detail::check_complex_type<T>(steering.tensor());
    beamforming_detail::check_mvdr_outputs<T>(weights.get(), spectrum.get());
    beamforming_detail::checked([&](auto* error) {
      return curf_mvdr_from_snapshots(&snapshots.tensor(),
                                      &steering.tensor(),
                                      mask.get(),
                                      direction_validity.get(),
                                      valid_rows.get(),
                                      weights.get(),
                                      spectrum.get(),
                                      &direction_status.tensor(),
                                      row_count_status.get(),
                                      stream,
                                      error);
    });
  }

  /** @brief Size the requested outputs using host metadata. @see
   * curf_mvdr_from_snapshots_requirements */
  template <class T>
  MvdrRequirements mvdr_from_snapshots_requirements(const TensorInput& snapshots,
                                                    const TensorInput& steering,
                                                    const TensorInput& mask,
                                                    const TensorInput& direction_validity,
                                                    const TensorInput& valid_rows,
                                                    MvdrOutputs outputs) {
    detail::check_complex_type<T>(snapshots.tensor());
    detail::check_complex_type<T>(steering.tensor());
    return beamforming_detail::query<curf_mvdr_requirements>(
        [&](auto* req, auto* shape, auto capacity, auto* error) {
          return curf_mvdr_from_snapshots_requirements(&snapshots.tensor(),
                                                       &steering.tensor(),
                                                       mask.get(),
                                                       direction_validity.get(),
                                                       valid_rows.get(),
                                                       static_cast<std::uint32_t>(outputs),
                                                       req,
                                                       shape,
                                                       capacity,
                                                       error);
        });
  }

  /** @brief Uncounted complex contraction. */
  template <class T>
  void beamform(const TensorInput& samples,
                const TensorInput& weights,
                const TensorOutput& output,
                int channel_axis,
                cudaStream_t stream = cudaStreamPerThread) {
    beamform<T>(samples, weights, nullptr, output, nullptr, channel_axis, stream);
  }

  /** @brief Query just the replacement sample tensor. */
  template <class T>
  TensorRequirements beamform_requirements(const TensorInput& samples,
                                           const TensorInput& weights,
                                           int channel_axis) {
    return beamform_requirements<T>(samples, weights, nullptr, channel_axis).output;
  }

  /** @brief Unmasked, uncounted Bartlett from snapshots. */
  template <class T>
  void bartlett_spectrum_from_snapshots(const TensorInput& snapshots,
                                        const TensorInput& steering,
                                        const TensorOutput& spectrum,
                                        cudaStream_t stream = cudaStreamPerThread) {
    bartlett_spectrum_from_snapshots<T>(snapshots,
                                        steering,
                                        nullptr,
                                        nullptr,
                                        nullptr,
                                        spectrum,
                                        nullptr,
                                        nullptr,
                                        stream);
  }

  /** @brief Masked Bartlett from snapshots with usable-look counts. */
  template <class T>
  void bartlett_spectrum_from_snapshots(const TensorInput& snapshots,
                                        const TensorInput& steering,
                                        const TensorInput& mask,
                                        const TensorOutput& spectrum,
                                        const TensorOutput& look_counts,
                                        cudaStream_t stream = cudaStreamPerThread) {
    bartlett_spectrum_from_snapshots<T>(snapshots,
                                        steering,
                                        mask,
                                        nullptr,
                                        nullptr,
                                        spectrum,
                                        look_counts,
                                        nullptr,
                                        stream);
  }

  /** @brief Uncounted Bartlett from covariance. */
  template <class T>
  void bartlett_spectrum_from_covariance(const TensorInput& covariance,
                                         const TensorInput& steering,
                                         const TensorOutput& spectrum,
                                         cudaStream_t stream = cudaStreamPerThread) {
    bartlett_spectrum_from_covariance<T>(covariance,
                                         steering,
                                         nullptr,
                                         nullptr,
                                         spectrum,
                                         nullptr,
                                         stream);
  }

  /** @brief Compute weights from covariance. */
  template <class T>
  void mvdr_weights_from_covariance(const TensorInput& covariance,
                                    const TensorInput& steering,
                                    const TensorOutput& weights,
                                    const TensorOutput& direction_status,
                                    cudaStream_t stream = cudaStreamPerThread) {
    mvdr_from_covariance<T>(covariance,
                            steering,
                            nullptr,
                            nullptr,
                            weights,
                            nullptr,
                            direction_status,
                            nullptr,
                            stream);
  }

  /** @brief Compute spectrum from covariance. */
  template <class T>
  void mvdr_spectrum_from_covariance(const TensorInput& covariance,
                                     const TensorInput& steering,
                                     const TensorOutput& spectrum,
                                     const TensorOutput& direction_status,
                                     cudaStream_t stream = cudaStreamPerThread) {
    mvdr_from_covariance<T>(covariance,
                            steering,
                            nullptr,
                            nullptr,
                            nullptr,
                            spectrum,
                            direction_status,
                            nullptr,
                            stream);
  }

  /** @brief Compute weights and spectrum from covariance. */
  template <class T>
  void mvdr_weights_and_spectrum_from_covariance(const TensorInput& covariance,
                                                 const TensorInput& steering,
                                                 const TensorOutput& weights,
                                                 const TensorOutput& spectrum,
                                                 const TensorOutput& direction_status,
                                                 cudaStream_t stream = cudaStreamPerThread) {
    mvdr_from_covariance<T>(covariance,
                            steering,
                            nullptr,
                            nullptr,
                            weights,
                            spectrum,
                            direction_status,
                            nullptr,
                            stream);
  }

  /** @brief Compute selected MVDR outputs from masked, uncounted snapshots. */
  template <class T>
  void mvdr_from_snapshots(const TensorInput& snapshots,
                           const TensorInput& steering,
                           const TensorInput& mask,
                           const TensorOutput& weights,
                           const TensorOutput& spectrum,
                           const TensorOutput& direction_status,
                           cudaStream_t stream = cudaStreamPerThread) {
    mvdr_from_snapshots<T>(snapshots,
                           steering,
                           mask,
                           nullptr,
                           nullptr,
                           weights,
                           spectrum,
                           direction_status,
                           nullptr,
                           stream);
  }

  /** @brief Compute weights from snapshots. */
  template <class T>
  void mvdr_weights_from_snapshots(const TensorInput& snapshots,
                                   const TensorInput& steering,
                                   const TensorOutput& weights,
                                   const TensorOutput& direction_status,
                                   cudaStream_t stream = cudaStreamPerThread) {
    mvdr_from_snapshots<T>(snapshots,
                           steering,
                           nullptr,
                           nullptr,
                           nullptr,
                           weights,
                           nullptr,
                           direction_status,
                           nullptr,
                           stream);
  }

  /** @brief Compute spectrum from snapshots. */
  template <class T>
  void mvdr_spectrum_from_snapshots(const TensorInput& snapshots,
                                    const TensorInput& steering,
                                    const TensorOutput& spectrum,
                                    const TensorOutput& direction_status,
                                    cudaStream_t stream = cudaStreamPerThread) {
    mvdr_from_snapshots<T>(snapshots,
                           steering,
                           nullptr,
                           nullptr,
                           nullptr,
                           nullptr,
                           spectrum,
                           direction_status,
                           nullptr,
                           stream);
  }

  /** @brief Compute weights and spectrum from snapshots. */
  template <class T>
  void mvdr_weights_and_spectrum_from_snapshots(const TensorInput& snapshots,
                                                const TensorInput& steering,
                                                const TensorOutput& weights,
                                                const TensorOutput& spectrum,
                                                const TensorOutput& direction_status,
                                                cudaStream_t stream = cudaStreamPerThread) {
    mvdr_from_snapshots<T>(snapshots,
                           steering,
                           nullptr,
                           nullptr,
                           nullptr,
                           weights,
                           spectrum,
                           direction_status,
                           nullptr,
                           stream);
  }

  namespace beamforming_detail {
    template <class T>
    void estimate_bartlett_from_snapshots_impl(const TensorInput& snapshots,
                                               const TensorInput& steering,
                                               const TensorInput& mask,
                                               const TensorInput& directions,
                                               const TensorInput& direction_validity,
                                               const TensorInput& valid_rows,
                                               const angle_selection_detail::Model& model,
                                               const TensorOutput& spectrum,
                                               const TensorOutput& look_counts,
                                               const TensorOutput& angles,
                                               const TensorOutput& written_count,
                                               const TensorOutput& overflow,
                                               const TensorOutput& status,
                                               const TensorOutput& row_count_status,
                                               double minimum_separation_rad,
                                               PartialAngleResults partial_results,
                                               const coordinates::AngleConvention& convention,
                                               cudaStream_t stream) {
      detail::check_complex_type<T>(snapshots.tensor());
      detail::check_complex_type<T>(steering.tensor());
      detail::check_real_type<T>(directions.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_estimate_bartlett_from_snapshots(snapshots.get(),
                                                     steering.get(),
                                                     mask.get(),
                                                     directions.get(),
                                                     direction_validity.get(),
                                                     valid_rows.get(),
                                                     model.scalar,
                                                     model.device.get(),
                                                     spectrum.get(),
                                                     look_counts.get(),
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

    template <class T>
    BeamformingAngleRequirements estimate_bartlett_from_snapshots_requirements_impl(
        const TensorInput& snapshots,
        const TensorInput& steering,
        const TensorInput& mask,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool report_spectrum,
        bool report_look_counts,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(snapshots.tensor());
      detail::check_complex_type<T>(steering.tensor());
      detail::check_real_type<T>(directions.tensor());
      return beamforming_detail::query_angles(
          report_spectrum,
          report_look_counts,
          false,
          [&](auto* spectrum_result,
              auto* look_counts_result,
              auto* direction_status_result,
              auto* result,
              auto* shapes,
              auto shape_capacity,
              auto* error) {
            (void)direction_status_result;
            return curf_estimate_bartlett_from_snapshots_requirements(
                snapshots.get(),
                steering.get(),
                mask.get(),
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
                look_counts_result,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }

    template <class T>
    void estimate_bartlett_grid_from_snapshots_impl(const TensorInput& snapshots,
                                                    const TensorInput& steering,
                                                    const TensorInput& mask,
                                                    std::span<const double> azimuth,
                                                    std::span<const double> elevation,
                                                    const TensorInput& direction_validity,
                                                    const TensorInput& valid_rows,
                                                    const angle_selection_detail::Model& model,
                                                    const TensorOutput& spectrum,
                                                    const TensorOutput& look_counts,
                                                    const TensorOutput& angles,
                                                    const TensorOutput& written_count,
                                                    const TensorOutput& overflow,
                                                    const TensorOutput& status,
                                                    const TensorOutput& row_count_status,
                                                    double minimum_separation_rad,
                                                    PartialAngleResults partial_results,
                                                    const coordinates::AngleConvention& convention,
                                                    bool refine,
                                                    cudaStream_t stream) {
      detail::check_complex_type<T>(snapshots.tensor());
      detail::check_complex_type<T>(steering.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_estimate_bartlett_grid_from_snapshots(
            snapshots.get(),
            steering.get(),
            mask.get(),
            azimuth.data(),
            azimuth.size(),
            elevation.data(),
            elevation.size(),
            direction_validity.get(),
            valid_rows.get(),
            model.scalar,
            model.device.get(),
            spectrum.get(),
            look_counts.get(),
            angles.get(),
            written_count.get(),
            overflow.get(),
            status.get(),
            row_count_status.get(),
            minimum_separation_rad,
            static_cast<std::uint8_t>(partial_results),
            convention.c_record(),
            static_cast<std::uint8_t>(refine),
            stream,
            error);
      });
    }

    template <class T>
    BeamformingAngleRequirements estimate_bartlett_grid_from_snapshots_requirements_impl(
        const TensorInput& snapshots,
        const TensorInput& steering,
        const TensorInput& mask,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool report_spectrum,
        bool report_look_counts,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        bool refine) {
      detail::check_complex_type<T>(snapshots.tensor());
      detail::check_complex_type<T>(steering.tensor());
      return beamforming_detail::query_angles(
          report_spectrum,
          report_look_counts,
          false,
          [&](auto* spectrum_result,
              auto* look_counts_result,
              auto* direction_status_result,
              auto* result,
              auto* shapes,
              auto shape_capacity,
              auto* error) {
            (void)direction_status_result;
            return curf_estimate_bartlett_grid_from_snapshots_requirements(
                snapshots.get(),
                steering.get(),
                mask.get(),
                azimuth.data(),
                azimuth.size(),
                elevation.data(),
                elevation.size(),
                direction_validity.get(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                minimum_separation_rad,
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                static_cast<std::uint8_t>(refine),
                angle_capacity,
                spectrum_result,
                look_counts_result,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }

    template <class T>
    void estimate_bartlett_from_covariance_impl(const TensorInput& covariance,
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
      detail::check_complex_type<T>(covariance.tensor());
      detail::check_complex_type<T>(steering.tensor());
      detail::check_real_type<T>(directions.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_estimate_bartlett_from_covariance(covariance.get(),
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

    template <class T>
    BeamformingAngleRequirements estimate_bartlett_from_covariance_requirements_impl(
        const TensorInput& covariance,
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool report_spectrum,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(covariance.tensor());
      detail::check_complex_type<T>(steering.tensor());
      detail::check_real_type<T>(directions.tensor());
      return beamforming_detail::query_angles(
          report_spectrum,
          false,
          false,
          [&](auto* spectrum_result,
              auto* look_counts_result,
              auto* direction_status_result,
              auto* result,
              auto* shapes,
              auto shape_capacity,
              auto* error) {
            (void)look_counts_result;
            (void)direction_status_result;
            return curf_estimate_bartlett_from_covariance_requirements(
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
          });
    }

    template <class T>
    void estimate_bartlett_grid_from_covariance_impl(const TensorInput& covariance,
                                                     const TensorInput& steering,
                                                     std::span<const double> azimuth,
                                                     std::span<const double> elevation,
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
                                                     bool refine,
                                                     cudaStream_t stream) {
      detail::check_complex_type<T>(covariance.tensor());
      detail::check_complex_type<T>(steering.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_estimate_bartlett_grid_from_covariance(
            covariance.get(),
            steering.get(),
            azimuth.data(),
            azimuth.size(),
            elevation.data(),
            elevation.size(),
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
            static_cast<std::uint8_t>(refine),
            stream,
            error);
      });
    }

    template <class T>
    BeamformingAngleRequirements estimate_bartlett_grid_from_covariance_requirements_impl(
        const TensorInput& covariance,
        const TensorInput& steering,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool report_spectrum,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        bool refine) {
      detail::check_complex_type<T>(covariance.tensor());
      detail::check_complex_type<T>(steering.tensor());
      return beamforming_detail::query_angles(
          report_spectrum,
          false,
          false,
          [&](auto* spectrum_result,
              auto* look_counts_result,
              auto* direction_status_result,
              auto* result,
              auto* shapes,
              auto shape_capacity,
              auto* error) {
            (void)look_counts_result;
            (void)direction_status_result;
            return curf_estimate_bartlett_grid_from_covariance_requirements(
                covariance.get(),
                steering.get(),
                azimuth.data(),
                azimuth.size(),
                elevation.data(),
                elevation.size(),
                direction_validity.get(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                minimum_separation_rad,
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                static_cast<std::uint8_t>(refine),
                angle_capacity,
                spectrum_result,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }

    template <class T>
    void estimate_mvdr_from_snapshots_impl(const TensorInput& snapshots,
                                           const TensorInput& steering,
                                           const TensorInput& mask,
                                           const TensorInput& directions,
                                           const TensorInput& direction_validity,
                                           const TensorInput& valid_rows,
                                           const angle_selection_detail::Model& model,
                                           const TensorOutput& spectrum,
                                           const TensorOutput& direction_status,
                                           const TensorOutput& angles,
                                           const TensorOutput& written_count,
                                           const TensorOutput& overflow,
                                           const TensorOutput& status,
                                           const TensorOutput& row_count_status,
                                           double minimum_separation_rad,
                                           PartialAngleResults partial_results,
                                           const coordinates::AngleConvention& convention,
                                           cudaStream_t stream) {
      detail::check_complex_type<T>(snapshots.tensor());
      detail::check_complex_type<T>(steering.tensor());
      detail::check_real_type<T>(directions.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_estimate_mvdr_from_snapshots(snapshots.get(),
                                                 steering.get(),
                                                 mask.get(),
                                                 directions.get(),
                                                 direction_validity.get(),
                                                 valid_rows.get(),
                                                 model.scalar,
                                                 model.device.get(),
                                                 spectrum.get(),
                                                 direction_status.get(),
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

    template <class T>
    BeamformingAngleRequirements estimate_mvdr_from_snapshots_requirements_impl(
        const TensorInput& snapshots,
        const TensorInput& steering,
        const TensorInput& mask,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool report_spectrum,
        bool report_direction_status,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(snapshots.tensor());
      detail::check_complex_type<T>(steering.tensor());
      detail::check_real_type<T>(directions.tensor());
      return beamforming_detail::query_angles(
          report_spectrum,
          false,
          report_direction_status,
          [&](auto* spectrum_result,
              auto* look_counts_result,
              auto* direction_status_result,
              auto* result,
              auto* shapes,
              auto shape_capacity,
              auto* error) {
            (void)look_counts_result;
            return curf_estimate_mvdr_from_snapshots_requirements(
                snapshots.get(),
                steering.get(),
                mask.get(),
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
                direction_status_result,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }

    template <class T>
    void estimate_mvdr_grid_from_snapshots_impl(const TensorInput& snapshots,
                                                const TensorInput& steering,
                                                const TensorInput& mask,
                                                std::span<const double> azimuth,
                                                std::span<const double> elevation,
                                                const TensorInput& direction_validity,
                                                const TensorInput& valid_rows,
                                                const angle_selection_detail::Model& model,
                                                const TensorOutput& spectrum,
                                                const TensorOutput& direction_status,
                                                const TensorOutput& angles,
                                                const TensorOutput& written_count,
                                                const TensorOutput& overflow,
                                                const TensorOutput& status,
                                                const TensorOutput& row_count_status,
                                                double minimum_separation_rad,
                                                PartialAngleResults partial_results,
                                                const coordinates::AngleConvention& convention,
                                                bool refine,
                                                cudaStream_t stream) {
      detail::check_complex_type<T>(snapshots.tensor());
      detail::check_complex_type<T>(steering.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_estimate_mvdr_grid_from_snapshots(snapshots.get(),
                                                      steering.get(),
                                                      mask.get(),
                                                      azimuth.data(),
                                                      azimuth.size(),
                                                      elevation.data(),
                                                      elevation.size(),
                                                      direction_validity.get(),
                                                      valid_rows.get(),
                                                      model.scalar,
                                                      model.device.get(),
                                                      spectrum.get(),
                                                      direction_status.get(),
                                                      angles.get(),
                                                      written_count.get(),
                                                      overflow.get(),
                                                      status.get(),
                                                      row_count_status.get(),
                                                      minimum_separation_rad,
                                                      static_cast<std::uint8_t>(partial_results),
                                                      convention.c_record(),
                                                      static_cast<std::uint8_t>(refine),
                                                      stream,
                                                      error);
      });
    }

    template <class T>
    BeamformingAngleRequirements estimate_mvdr_grid_from_snapshots_requirements_impl(
        const TensorInput& snapshots,
        const TensorInput& steering,
        const TensorInput& mask,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool report_spectrum,
        bool report_direction_status,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        bool refine) {
      detail::check_complex_type<T>(snapshots.tensor());
      detail::check_complex_type<T>(steering.tensor());
      return beamforming_detail::query_angles(
          report_spectrum,
          false,
          report_direction_status,
          [&](auto* spectrum_result,
              auto* look_counts_result,
              auto* direction_status_result,
              auto* result,
              auto* shapes,
              auto shape_capacity,
              auto* error) {
            (void)look_counts_result;
            return curf_estimate_mvdr_grid_from_snapshots_requirements(
                snapshots.get(),
                steering.get(),
                mask.get(),
                azimuth.data(),
                azimuth.size(),
                elevation.data(),
                elevation.size(),
                direction_validity.get(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                minimum_separation_rad,
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                static_cast<std::uint8_t>(refine),
                angle_capacity,
                spectrum_result,
                direction_status_result,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }

    template <class T>
    void estimate_mvdr_from_covariance_impl(const TensorInput& covariance,
                                            const TensorInput& steering,
                                            const TensorInput& directions,
                                            const TensorInput& direction_validity,
                                            const TensorInput& valid_rows,
                                            const angle_selection_detail::Model& model,
                                            const TensorOutput& spectrum,
                                            const TensorOutput& direction_status,
                                            const TensorOutput& angles,
                                            const TensorOutput& written_count,
                                            const TensorOutput& overflow,
                                            const TensorOutput& status,
                                            const TensorOutput& row_count_status,
                                            double minimum_separation_rad,
                                            PartialAngleResults partial_results,
                                            const coordinates::AngleConvention& convention,
                                            cudaStream_t stream) {
      detail::check_complex_type<T>(covariance.tensor());
      detail::check_complex_type<T>(steering.tensor());
      detail::check_real_type<T>(directions.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_estimate_mvdr_from_covariance(covariance.get(),
                                                  steering.get(),
                                                  directions.get(),
                                                  direction_validity.get(),
                                                  valid_rows.get(),
                                                  model.scalar,
                                                  model.device.get(),
                                                  spectrum.get(),
                                                  direction_status.get(),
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

    template <class T>
    BeamformingAngleRequirements estimate_mvdr_from_covariance_requirements_impl(
        const TensorInput& covariance,
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool report_spectrum,
        bool report_direction_status,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(covariance.tensor());
      detail::check_complex_type<T>(steering.tensor());
      detail::check_real_type<T>(directions.tensor());
      return beamforming_detail::query_angles(
          report_spectrum,
          false,
          report_direction_status,
          [&](auto* spectrum_result,
              auto* look_counts_result,
              auto* direction_status_result,
              auto* result,
              auto* shapes,
              auto shape_capacity,
              auto* error) {
            (void)look_counts_result;
            return curf_estimate_mvdr_from_covariance_requirements(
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
                direction_status_result,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }

    template <class T>
    void estimate_mvdr_grid_from_covariance_impl(const TensorInput& covariance,
                                                 const TensorInput& steering,
                                                 std::span<const double> azimuth,
                                                 std::span<const double> elevation,
                                                 const TensorInput& direction_validity,
                                                 const TensorInput& valid_rows,
                                                 const angle_selection_detail::Model& model,
                                                 const TensorOutput& spectrum,
                                                 const TensorOutput& direction_status,
                                                 const TensorOutput& angles,
                                                 const TensorOutput& written_count,
                                                 const TensorOutput& overflow,
                                                 const TensorOutput& status,
                                                 const TensorOutput& row_count_status,
                                                 double minimum_separation_rad,
                                                 PartialAngleResults partial_results,
                                                 const coordinates::AngleConvention& convention,
                                                 bool refine,
                                                 cudaStream_t stream) {
      detail::check_complex_type<T>(covariance.tensor());
      detail::check_complex_type<T>(steering.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_estimate_mvdr_grid_from_covariance(covariance.get(),
                                                       steering.get(),
                                                       azimuth.data(),
                                                       azimuth.size(),
                                                       elevation.data(),
                                                       elevation.size(),
                                                       direction_validity.get(),
                                                       valid_rows.get(),
                                                       model.scalar,
                                                       model.device.get(),
                                                       spectrum.get(),
                                                       direction_status.get(),
                                                       angles.get(),
                                                       written_count.get(),
                                                       overflow.get(),
                                                       status.get(),
                                                       row_count_status.get(),
                                                       minimum_separation_rad,
                                                       static_cast<std::uint8_t>(partial_results),
                                                       convention.c_record(),
                                                       static_cast<std::uint8_t>(refine),
                                                       stream,
                                                       error);
      });
    }

    template <class T>
    BeamformingAngleRequirements estimate_mvdr_grid_from_covariance_requirements_impl(
        const TensorInput& covariance,
        const TensorInput& steering,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool report_spectrum,
        bool report_direction_status,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        bool refine) {
      detail::check_complex_type<T>(covariance.tensor());
      detail::check_complex_type<T>(steering.tensor());
      return beamforming_detail::query_angles(
          report_spectrum,
          false,
          report_direction_status,
          [&](auto* spectrum_result,
              auto* look_counts_result,
              auto* direction_status_result,
              auto* result,
              auto* shapes,
              auto shape_capacity,
              auto* error) {
            (void)look_counts_result;
            return curf_estimate_mvdr_grid_from_covariance_requirements(
                covariance.get(),
                steering.get(),
                azimuth.data(),
                azimuth.size(),
                elevation.data(),
                elevation.size(),
                direction_validity.get(),
                valid_rows.get(),
                model.scalar,
                model.device.get(),
                minimum_separation_rad,
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                static_cast<std::uint8_t>(refine),
                angle_capacity,
                spectrum_result,
                direction_status_result,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }

    template <class T>
    void prepared_estimate_angles_impl(curf_prepared_mvdr* handle,
                                       const TensorInput& steering,
                                       const TensorInput& directions,
                                       const TensorInput& direction_validity,
                                       const angle_selection_detail::Model& model,
                                       const TensorOutput& spectrum,
                                       const TensorOutput& direction_status,
                                       const TensorOutput& angles,
                                       const TensorOutput& written_count,
                                       const TensorOutput& overflow,
                                       const TensorOutput& status,
                                       double minimum_separation_rad,
                                       PartialAngleResults partial_results,
                                       const coordinates::AngleConvention& convention,
                                       cudaStream_t stream) {
      detail::check_complex_type<T>(steering.tensor());
      detail::check_real_type<T>(directions.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_estimate_mvdr_prepared(handle,
                                           steering.get(),
                                           directions.get(),
                                           direction_validity.get(),
                                           model.scalar,
                                           model.device.get(),
                                           spectrum.get(),
                                           direction_status.get(),
                                           angles.get(),
                                           written_count.get(),
                                           overflow.get(),
                                           status.get(),
                                           minimum_separation_rad,
                                           static_cast<std::uint8_t>(partial_results),
                                           convention.c_record(),
                                           stream,
                                           error);
      });
    }

    template <class T>
    BeamformingAngleRequirements prepared_angle_requirements_impl(
        const curf_prepared_mvdr* handle,
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool report_spectrum,
        bool report_direction_status,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_complex_type<T>(steering.tensor());
      detail::check_real_type<T>(directions.tensor());
      return beamforming_detail::query_angles(report_spectrum,
                                              false,
                                              report_direction_status,
                                              [&](auto* spectrum_result,
                                                  auto* look_counts_result,
                                                  auto* direction_status_result,
                                                  auto* result,
                                                  auto* shapes,
                                                  auto shape_capacity,
                                                  auto* error) {
                                                (void)look_counts_result;
                                                return curf_estimate_mvdr_prepared_requirements(
                                                    handle,
                                                    steering.get(),
                                                    directions.get(),
                                                    direction_validity.get(),
                                                    model.scalar,
                                                    model.device.get(),
                                                    minimum_separation_rad,
                                                    static_cast<std::uint8_t>(partial_results),
                                                    convention.c_record(),
                                                    angle_capacity,
                                                    spectrum_result,
                                                    direction_status_result,
                                                    result,
                                                    shapes,
                                                    shape_capacity,
                                                    error);
                                              });
    }

    template <class T>
    void prepared_estimate_grid_angles_impl(curf_prepared_mvdr* handle,
                                            const TensorInput& steering,
                                            std::span<const double> azimuth,
                                            std::span<const double> elevation,
                                            const TensorInput& direction_validity,
                                            const angle_selection_detail::Model& model,
                                            const TensorOutput& spectrum,
                                            const TensorOutput& direction_status,
                                            const TensorOutput& angles,
                                            const TensorOutput& written_count,
                                            const TensorOutput& overflow,
                                            const TensorOutput& status,
                                            double minimum_separation_rad,
                                            PartialAngleResults partial_results,
                                            const coordinates::AngleConvention& convention,
                                            bool refine,
                                            cudaStream_t stream) {
      detail::check_complex_type<T>(steering.tensor());
      if (spectrum.get()) detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_estimate_mvdr_grid_prepared(handle,
                                                steering.get(),
                                                azimuth.data(),
                                                azimuth.size(),
                                                elevation.data(),
                                                elevation.size(),
                                                direction_validity.get(),
                                                model.scalar,
                                                model.device.get(),
                                                spectrum.get(),
                                                direction_status.get(),
                                                angles.get(),
                                                written_count.get(),
                                                overflow.get(),
                                                status.get(),
                                                minimum_separation_rad,
                                                static_cast<std::uint8_t>(partial_results),
                                                convention.c_record(),
                                                static_cast<std::uint8_t>(refine),
                                                stream,
                                                error);
      });
    }

    template <class T>
    BeamformingAngleRequirements prepared_grid_angle_requirements_impl(
        const curf_prepared_mvdr* handle,
        const TensorInput& steering,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& direction_validity,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        bool report_spectrum,
        bool report_direction_status,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        bool refine) {
      detail::check_complex_type<T>(steering.tensor());
      return beamforming_detail::query_angles(
          report_spectrum,
          false,
          report_direction_status,
          [&](auto* spectrum_result,
              auto* look_counts_result,
              auto* direction_status_result,
              auto* result,
              auto* shapes,
              auto shape_capacity,
              auto* error) {
            (void)look_counts_result;
            return curf_estimate_mvdr_grid_prepared_requirements(
                handle,
                steering.get(),
                azimuth.data(),
                azimuth.size(),
                elevation.data(),
                elevation.size(),
                direction_validity.get(),
                model.scalar,
                model.device.get(),
                minimum_separation_rad,
                static_cast<std::uint8_t>(partial_results),
                convention.c_record(),
                static_cast<std::uint8_t>(refine),
                angle_capacity,
                spectrum_result,
                direction_status_result,
                result,
                shapes,
                shape_capacity,
                error);
          });
    }
  }  // namespace beamforming_detail

  template <class T>
  void estimate_bartlett_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      const TensorOutput& spectrum,
      const TensorOutput& look_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_from_snapshots_impl<T>(
        snapshots,
        steering,
        mask,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        spectrum,
        look_counts,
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

  template <class T>
  void estimate_bartlett_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      const TensorOutput& spectrum,
      const TensorOutput& look_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_from_snapshots_impl<T>(
        snapshots,
        steering,
        mask,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        spectrum,
        look_counts,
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

  template <class T>
  void estimate_bartlett_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& directions,
      std::int32_t requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_from_snapshots_impl<T>(
        snapshots,
        steering,
        nullptr,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        nullptr,
        nullptr,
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

  template <class T>
  void estimate_bartlett_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& requested_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_from_snapshots_impl<T>(
        snapshots,
        steering,
        nullptr,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_counts),
        nullptr,
        nullptr,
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

  template <class T>
  BeamformingAngleRequirements estimate_bartlett_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      bool report_spectrum,
      bool report_look_counts,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return beamforming_detail::estimate_bartlett_from_snapshots_requirements_impl<T>(
        snapshots,
        steering,
        mask,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        report_spectrum,
        report_look_counts,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  template <class T>
  BeamformingAngleRequirements estimate_bartlett_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      std::int64_t angle_capacity,
      bool report_spectrum,
      bool report_look_counts,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return beamforming_detail::estimate_bartlett_from_snapshots_requirements_impl<T>(
        snapshots,
        steering,
        mask,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        angle_capacity,
        report_spectrum,
        report_look_counts,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  template <class T>
  void estimate_bartlett_grid_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      const TensorOutput& spectrum,
      const TensorOutput& look_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_grid_from_snapshots_impl<T>(
        snapshots,
        steering,
        mask,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        spectrum,
        look_counts,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_bartlett_grid_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      const TensorOutput& spectrum,
      const TensorOutput& look_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_grid_from_snapshots_impl<T>(
        snapshots,
        steering,
        mask,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        spectrum,
        look_counts,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_bartlett_grid_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      std::int32_t requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_grid_from_snapshots_impl<T>(
        snapshots,
        steering,
        nullptr,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        nullptr,
        nullptr,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_bartlett_grid_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& requested_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_grid_from_snapshots_impl<T>(
        snapshots,
        steering,
        nullptr,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_counts),
        nullptr,
        nullptr,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  BeamformingAngleRequirements estimate_bartlett_grid_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      bool report_spectrum,
      bool report_look_counts,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return beamforming_detail::estimate_bartlett_grid_from_snapshots_requirements_impl<T>(
        snapshots,
        steering,
        mask,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        report_spectrum,
        report_look_counts,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  template <class T>
  BeamformingAngleRequirements estimate_bartlett_grid_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      std::int64_t angle_capacity,
      bool report_spectrum,
      bool report_look_counts,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return beamforming_detail::estimate_bartlett_grid_from_snapshots_requirements_impl<T>(
        snapshots,
        steering,
        mask,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        angle_capacity,
        report_spectrum,
        report_look_counts,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  template <class T>
  void estimate_bartlett_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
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
    beamforming_detail::estimate_bartlett_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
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

  template <class T>
  void estimate_bartlett_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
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
    beamforming_detail::estimate_bartlett_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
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

  template <class T>
  void estimate_bartlett_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      std::int32_t requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        nullptr,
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

  template <class T>
  void estimate_bartlett_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& requested_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_counts),
        nullptr,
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

  template <class T>
  BeamformingAngleRequirements estimate_bartlett_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      bool report_spectrum,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return beamforming_detail::estimate_bartlett_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        report_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  template <class T>
  BeamformingAngleRequirements estimate_bartlett_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      std::int64_t angle_capacity,
      bool report_spectrum,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return beamforming_detail::estimate_bartlett_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        angle_capacity,
        report_spectrum,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  template <class T>
  void estimate_bartlett_grid_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_grid_from_covariance_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_bartlett_grid_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      const TensorOutput& spectrum,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_grid_from_covariance_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        spectrum,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_bartlett_grid_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      std::int32_t requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_grid_from_covariance_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        nullptr,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_bartlett_grid_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& requested_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_bartlett_grid_from_covariance_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_counts),
        nullptr,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  BeamformingAngleRequirements estimate_bartlett_grid_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      bool report_spectrum,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return beamforming_detail::estimate_bartlett_grid_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        report_spectrum,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  template <class T>
  BeamformingAngleRequirements estimate_bartlett_grid_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      std::int64_t angle_capacity,
      bool report_spectrum,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return beamforming_detail::estimate_bartlett_grid_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        angle_capacity,
        report_spectrum,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  template <class T>
  void estimate_mvdr_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      const TensorOutput& spectrum,
      const TensorOutput& direction_status,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_from_snapshots_impl<T>(
        snapshots,
        steering,
        mask,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        spectrum,
        direction_status,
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

  template <class T>
  void estimate_mvdr_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      const TensorOutput& spectrum,
      const TensorOutput& direction_status,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_from_snapshots_impl<T>(
        snapshots,
        steering,
        mask,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        spectrum,
        direction_status,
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

  template <class T>
  void estimate_mvdr_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& directions,
      std::int32_t requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_from_snapshots_impl<T>(
        snapshots,
        steering,
        nullptr,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        nullptr,
        nullptr,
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

  template <class T>
  void estimate_mvdr_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& requested_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_from_snapshots_impl<T>(
        snapshots,
        steering,
        nullptr,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_counts),
        nullptr,
        nullptr,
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

  template <class T>
  BeamformingAngleRequirements estimate_mvdr_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      bool report_spectrum,
      std::same_as<bool> auto report_direction_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return beamforming_detail::estimate_mvdr_from_snapshots_requirements_impl<T>(
        snapshots,
        steering,
        mask,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        report_spectrum,
        report_direction_status,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  template <class T>
  BeamformingAngleRequirements estimate_mvdr_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      std::int64_t angle_capacity,
      bool report_spectrum,
      std::same_as<bool> auto report_direction_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return beamforming_detail::estimate_mvdr_from_snapshots_requirements_impl<T>(
        snapshots,
        steering,
        mask,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        angle_capacity,
        report_spectrum,
        report_direction_status,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  template <class T>
  void estimate_mvdr_grid_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      const TensorOutput& spectrum,
      const TensorOutput& direction_status,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_grid_from_snapshots_impl<T>(
        snapshots,
        steering,
        mask,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        spectrum,
        direction_status,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_mvdr_grid_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      const TensorOutput& spectrum,
      const TensorOutput& direction_status,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_grid_from_snapshots_impl<T>(
        snapshots,
        steering,
        mask,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        spectrum,
        direction_status,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_mvdr_grid_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      std::int32_t requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_grid_from_snapshots_impl<T>(
        snapshots,
        steering,
        nullptr,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        nullptr,
        nullptr,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_mvdr_grid_from_snapshots(
      const TensorInput& snapshots,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& requested_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_grid_from_snapshots_impl<T>(
        snapshots,
        steering,
        nullptr,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_counts),
        nullptr,
        nullptr,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  BeamformingAngleRequirements estimate_mvdr_grid_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      bool report_spectrum,
      std::same_as<bool> auto report_direction_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return beamforming_detail::estimate_mvdr_grid_from_snapshots_requirements_impl<T>(
        snapshots,
        steering,
        mask,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        report_spectrum,
        report_direction_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  template <class T>
  BeamformingAngleRequirements estimate_mvdr_grid_from_snapshots_requirements(
      const TensorInput& snapshots,
      const TensorInput& steering,
      const TensorInput& mask,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      std::int64_t angle_capacity,
      bool report_spectrum,
      std::same_as<bool> auto report_direction_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return beamforming_detail::estimate_mvdr_grid_from_snapshots_requirements_impl<T>(
        snapshots,
        steering,
        mask,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        angle_capacity,
        report_spectrum,
        report_direction_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  template <class T>
  void estimate_mvdr_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      const TensorOutput& spectrum,
      const TensorOutput& direction_status,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        spectrum,
        direction_status,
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

  template <class T>
  void estimate_mvdr_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      const TensorOutput& spectrum,
      const TensorOutput& direction_status,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        spectrum,
        direction_status,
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

  template <class T>
  void estimate_mvdr_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      std::int32_t requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        nullptr,
        nullptr,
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

  template <class T>
  void estimate_mvdr_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& requested_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_from_covariance_impl<T>(
        covariance,
        steering,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_counts),
        nullptr,
        nullptr,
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

  template <class T>
  BeamformingAngleRequirements estimate_mvdr_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      bool report_spectrum,
      std::same_as<bool> auto report_direction_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return beamforming_detail::estimate_mvdr_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        report_spectrum,
        report_direction_status,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  template <class T>
  BeamformingAngleRequirements estimate_mvdr_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      std::int64_t angle_capacity,
      bool report_spectrum,
      std::same_as<bool> auto report_direction_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return beamforming_detail::estimate_mvdr_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        angle_capacity,
        report_spectrum,
        report_direction_status,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  template <class T>
  void estimate_mvdr_grid_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      const TensorOutput& spectrum,
      const TensorOutput& direction_status,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_grid_from_covariance_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        spectrum,
        direction_status,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_mvdr_grid_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      const TensorOutput& spectrum,
      const TensorOutput& direction_status,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_grid_from_covariance_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        spectrum,
        direction_status,
        angles,
        written_count,
        overflow,
        status,
        row_count_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_mvdr_grid_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      std::int32_t requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_grid_from_covariance_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        nullptr,
        nullptr,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  void estimate_mvdr_grid_from_covariance(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& requested_counts,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    beamforming_detail::estimate_mvdr_grid_from_covariance_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_counts),
        nullptr,
        nullptr,
        angles,
        written_count,
        overflow,
        status,
        nullptr,
        minimum_separation_rad,
        partial_results,
        convention,
        refine,
        stream);
  }

  template <class T>
  BeamformingAngleRequirements estimate_mvdr_grid_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      bool report_spectrum,
      std::same_as<bool> auto report_direction_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return beamforming_detail::estimate_mvdr_grid_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        report_spectrum,
        report_direction_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  template <class T>
  BeamformingAngleRequirements estimate_mvdr_grid_from_covariance_requirements(
      const TensorInput& covariance,
      const TensorInput& steering,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_counts,
      std::int64_t angle_capacity,
      bool report_spectrum,
      std::same_as<bool> auto report_direction_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return beamforming_detail::estimate_mvdr_grid_from_covariance_requirements_impl<T>(
        covariance,
        steering,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_counts),
        angle_capacity,
        report_spectrum,
        report_direction_status,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  /** @brief Move-only owner of a prepared MVDR covariance factorization.
   * Close explicitly in the owning context to observe retirement errors.
   */
  template <class T>
  class PreparedMvdr {
   public:
    explicit PreparedMvdr(const TensorInput& covariance,
                          cudaStream_t stream = cudaStreamPerThread) {
      detail::check_complex_type<T>(covariance.tensor());
      beamforming_detail::checked([&](auto* error) {
        return curf_prepared_mvdr_create(&covariance.tensor(), &handle_, stream, error);
      });
    }

    PreparedMvdr(const PreparedMvdr&) = delete;
    PreparedMvdr& operator=(const PreparedMvdr&) = delete;
    PreparedMvdr(PreparedMvdr&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
    PreparedMvdr& operator=(PreparedMvdr&& other) {
      if (this != &other) {
        close();
        handle_ = std::exchange(other.handle_, nullptr);
      }
      return *this;
    }
    ~PreparedMvdr() { (void)curf_prepared_mvdr_destroy(handle_, nullptr); }

    /** @brief Wait for in-flight work and release the retained factors. */
    void close() {
      beamforming_detail::checked(
          [&](auto* error) { return curf_prepared_mvdr_destroy(handle_, error); });
      handle_ = nullptr;
    }

    /** @brief Evaluate weights and/or spectrum against the retained factors. */
    void evaluate(const TensorInput& steering,
                  const TensorInput& direction_validity,
                  const TensorOutput& weights,
                  const TensorOutput& spectrum,
                  const TensorOutput& direction_status,
                  cudaStream_t stream = cudaStreamPerThread) const {
      detail::check_complex_type<T>(steering.tensor());
      beamforming_detail::check_mvdr_outputs<T>(weights.get(), spectrum.get());
      beamforming_detail::checked([&](auto* error) {
        return curf_mvdr_prepared(handle_,
                                  &steering.tensor(),
                                  direction_validity.get(),
                                  weights.get(),
                                  spectrum.get(),
                                  &direction_status.tensor(),
                                  stream,
                                  error);
      });
    }

    void weights(const TensorInput& steering,
                 const TensorOutput& result,
                 const TensorOutput& status,
                 cudaStream_t stream = cudaStreamPerThread) const {
      evaluate(steering, nullptr, result, nullptr, status, stream);
    }

    void spectrum(const TensorInput& steering,
                  const TensorOutput& result,
                  const TensorOutput& status,
                  cudaStream_t stream = cudaStreamPerThread) const {
      evaluate(steering, nullptr, nullptr, result, status, stream);
    }

    void weights_and_spectrum(const TensorInput& steering,
                              const TensorOutput& weights,
                              const TensorOutput& spectrum,
                              const TensorOutput& status,
                              cudaStream_t stream = cudaStreamPerThread) const {
      evaluate(steering, nullptr, weights, spectrum, status, stream);
    }

    /** @brief Query output storage from the stored covariance shape. */
    MvdrRequirements requirements(const TensorInput& steering,
                                  const TensorInput& direction_validity,
                                  MvdrOutputs outputs) const {
      detail::check_complex_type<T>(steering.tensor());
      return beamforming_detail::query<curf_mvdr_requirements>(
          [&](auto* req, auto* shape, auto capacity, auto* error) {
            return curf_mvdr_prepared_requirements(handle_,
                                                   &steering.tensor(),
                                                   direction_validity.get(),
                                                   static_cast<std::uint32_t>(outputs),
                                                   req,
                                                   shape,
                                                   capacity,
                                                   error);
          });
    }

    MvdrRequirements requirements(const TensorInput& steering, MvdrOutputs outputs) const {
      return requirements(steering, nullptr, outputs);
    }

    void estimate_angles(
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        std::int32_t requested_count,
        const TensorOutput& spectrum,
        const TensorOutput& direction_status,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight,
        cudaStream_t stream = cudaStreamPerThread) const {
      beamforming_detail::prepared_estimate_angles_impl<T>(
          handle_,
          steering,
          directions,
          direction_validity,
          angle_selection_detail::model(requested_count),
          spectrum,
          direction_status,
          angles,
          written_count,
          overflow,
          status,
          minimum_separation_rad,
          partial_results,
          convention,
          stream);
    }

    void estimate_angles(
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const TensorInput& requested_counts,
        const TensorOutput& spectrum,
        const TensorOutput& direction_status,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight,
        cudaStream_t stream = cudaStreamPerThread) const {
      beamforming_detail::prepared_estimate_angles_impl<T>(
          handle_,
          steering,
          directions,
          direction_validity,
          angle_selection_detail::model(requested_counts),
          spectrum,
          direction_status,
          angles,
          written_count,
          overflow,
          status,
          minimum_separation_rad,
          partial_results,
          convention,
          stream);
    }

    void estimate_angles(
        const TensorInput& steering,
        const TensorInput& directions,
        std::int32_t requested_count,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight,
        cudaStream_t stream = cudaStreamPerThread) const {
      beamforming_detail::prepared_estimate_angles_impl<T>(
          handle_,
          steering,
          directions,
          nullptr,
          angle_selection_detail::model(requested_count),
          nullptr,
          nullptr,
          angles,
          written_count,
          overflow,
          status,
          minimum_separation_rad,
          partial_results,
          convention,
          stream);
    }

    void estimate_angles(
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& requested_counts,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight,
        cudaStream_t stream = cudaStreamPerThread) const {
      beamforming_detail::prepared_estimate_angles_impl<T>(
          handle_,
          steering,
          directions,
          nullptr,
          angle_selection_detail::model(requested_counts),
          nullptr,
          nullptr,
          angles,
          written_count,
          overflow,
          status,
          minimum_separation_rad,
          partial_results,
          convention,
          stream);
    }

    BeamformingAngleRequirements angle_requirements(
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        std::int32_t requested_count,
        std::int64_t angle_capacity,
        bool report_spectrum,
        std::same_as<bool> auto report_direction_status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight) const {
      return beamforming_detail::prepared_angle_requirements_impl<T>(
          handle_,
          steering,
          directions,
          direction_validity,
          angle_selection_detail::model(requested_count),
          angle_capacity,
          report_spectrum,
          report_direction_status,
          minimum_separation_rad,
          partial_results,
          convention);
    }

    BeamformingAngleRequirements angle_requirements(
        const TensorInput& steering,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const TensorInput& requested_counts,
        std::int64_t angle_capacity,
        bool report_spectrum,
        std::same_as<bool> auto report_direction_status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight) const {
      return beamforming_detail::prepared_angle_requirements_impl<T>(
          handle_,
          steering,
          directions,
          direction_validity,
          angle_selection_detail::model(requested_counts),
          angle_capacity,
          report_spectrum,
          report_direction_status,
          minimum_separation_rad,
          partial_results,
          convention);
    }

    void estimate_grid_angles(
        const TensorInput& steering,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& direction_validity,
        std::int32_t requested_count,
        const TensorOutput& spectrum,
        const TensorOutput& direction_status,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight,
        bool refine = false,
        cudaStream_t stream = cudaStreamPerThread) const {
      beamforming_detail::prepared_estimate_grid_angles_impl<T>(
          handle_,
          steering,
          azimuth,
          elevation,
          direction_validity,
          angle_selection_detail::model(requested_count),
          spectrum,
          direction_status,
          angles,
          written_count,
          overflow,
          status,
          minimum_separation_rad,
          partial_results,
          convention,
          refine,
          stream);
    }

    void estimate_grid_angles(
        const TensorInput& steering,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& direction_validity,
        const TensorInput& requested_counts,
        const TensorOutput& spectrum,
        const TensorOutput& direction_status,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight,
        bool refine = false,
        cudaStream_t stream = cudaStreamPerThread) const {
      beamforming_detail::prepared_estimate_grid_angles_impl<T>(
          handle_,
          steering,
          azimuth,
          elevation,
          direction_validity,
          angle_selection_detail::model(requested_counts),
          spectrum,
          direction_status,
          angles,
          written_count,
          overflow,
          status,
          minimum_separation_rad,
          partial_results,
          convention,
          refine,
          stream);
    }

    void estimate_grid_angles(
        const TensorInput& steering,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        std::int32_t requested_count,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight,
        bool refine = false,
        cudaStream_t stream = cudaStreamPerThread) const {
      beamforming_detail::prepared_estimate_grid_angles_impl<T>(
          handle_,
          steering,
          azimuth,
          elevation,
          nullptr,
          angle_selection_detail::model(requested_count),
          nullptr,
          nullptr,
          angles,
          written_count,
          overflow,
          status,
          minimum_separation_rad,
          partial_results,
          convention,
          refine,
          stream);
    }

    void estimate_grid_angles(
        const TensorInput& steering,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& requested_counts,
        const TensorOutput& angles,
        const TensorOutput& written_count,
        const TensorOutput& overflow,
        const TensorOutput& status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight,
        bool refine = false,
        cudaStream_t stream = cudaStreamPerThread) const {
      beamforming_detail::prepared_estimate_grid_angles_impl<T>(
          handle_,
          steering,
          azimuth,
          elevation,
          nullptr,
          angle_selection_detail::model(requested_counts),
          nullptr,
          nullptr,
          angles,
          written_count,
          overflow,
          status,
          minimum_separation_rad,
          partial_results,
          convention,
          refine,
          stream);
    }

    BeamformingAngleRequirements grid_angle_requirements(
        const TensorInput& steering,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& direction_validity,
        std::int32_t requested_count,
        std::int64_t angle_capacity,
        bool report_spectrum,
        std::same_as<bool> auto report_direction_status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight,
        bool refine = false) const {
      return beamforming_detail::prepared_grid_angle_requirements_impl<T>(
          handle_,
          steering,
          azimuth,
          elevation,
          direction_validity,
          angle_selection_detail::model(requested_count),
          angle_capacity,
          report_spectrum,
          report_direction_status,
          minimum_separation_rad,
          partial_results,
          convention,
          refine);
    }

    BeamformingAngleRequirements grid_angle_requirements(
        const TensorInput& steering,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& direction_validity,
        const TensorInput& requested_counts,
        std::int64_t angle_capacity,
        bool report_spectrum,
        std::same_as<bool> auto report_direction_status,
        double minimum_separation_rad = 0,
        PartialAngleResults partial_results = PartialAngleResults::require_complete,
        const coordinates::AngleConvention& convention = coordinates::radar_boresight,
        bool refine = false) const {
      return beamforming_detail::prepared_grid_angle_requirements_impl<T>(
          handle_,
          steering,
          azimuth,
          elevation,
          direction_validity,
          angle_selection_detail::model(requested_counts),
          angle_capacity,
          report_spectrum,
          report_direction_status,
          minimum_separation_rad,
          partial_results,
          convention,
          refine);
    }

   private:
    curf_prepared_mvdr* handle_ = nullptr;
  };

}  // namespace curf::signal
#endif
