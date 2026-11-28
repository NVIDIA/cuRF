// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_ANGLE_SELECTION_HPP_
#define CURF_SIGNAL_ANGLE_SELECTION_HPP_

#include <optional>
#include <span>

#include "curf/coordinates/array_geometry.hpp"
#include "curf/detail/numeric_precision.hpp"
#include "curf/requirements.hpp"
#include "curf/signal/angle_selection.h"
#include "curf/tensor_argument.hpp"

namespace curf::signal {
  /** @brief Order a gridless estimate by its native criterion or conventional response power. */
  enum class DirectionOrdering : std::uint8_t {
    native = CURF_ANGLE_SELECTION_NATIVE,
    bartlett_power = CURF_ANGLE_SELECTION_BARTLETT_POWER
  };

  /** @brief Select how much of an over-capacity direction result callers can consume. */
  enum class PartialAngleResults : std::uint8_t {
    require_complete = CURF_ANGLE_SELECTION_REQUIRE_COMPLETE,
    top_results = CURF_ANGLE_SELECTION_TOP_RESULTS
  };

  /** @brief Compact host allocation metadata for bounded angle results. */
  struct AngleSelectionRequirements {
    TensorRequirements angles, written_count, overflow, status;
    std::optional<TensorRequirements> row_count_status;
  };

  namespace angle_selection_detail {
    struct Model {
      std::int32_t scalar;
      TensorInput device;
    };

    inline Model model(std::int32_t scalar) { return {scalar, nullptr}; }
    inline Model model(const TensorInput& counts) {
      (void)counts.tensor();
      return {0, counts};
    }

    inline TensorRequirements take(const curf_tensor_requirements& role,
                                   std::span<const std::int64_t>& remaining) {
      const auto extents = remaining.first(role.ndim);
      remaining = remaining.subspan(role.ndim);
      return {role.dtype,
              {extents.begin(), extents.end()},
              role.minimum_alignment,
              role.storage_bytes};
    }

    inline AngleSelectionRequirements unpack(const curf_angle_selection_requirements& record,
                                             std::span<const std::int64_t>& remaining) {
      AngleSelectionRequirements result{take(record.angles, remaining),
                                        take(record.written_count, remaining),
                                        take(record.overflow, remaining),
                                        take(record.status, remaining),
                                        {}};
      if (record.flags & CURF_REQUIREMENTS_HAS_VALIDATION_STATUS)
        result.row_count_status = take(record.row_count_status, remaining);
      return result;
    }

    inline std::size_t shape_size(const curf_angle_selection_requirements& record) {
      return record.angles.ndim + record.written_count.ndim + record.overflow.ndim +
             record.status.ndim + record.row_count_status.ndim;
    }

    template <class Call>
    AngleSelectionRequirements requirements(Call&& call) {
      curf_angle_selection_requirements record{};
      const auto query = [&](std::span<std::int64_t> extents) {
        coordinates::geometry_detail::call_checked(
            [&](auto* error) { return call(&record, extents.data(), extents.size(), error); });
      };
      query({});
      std::vector<std::int64_t> shape(shape_size(record));
      query(shape);
      std::span<const std::int64_t> remaining(shape);
      return unpack(record, remaining);
    }

  }  // namespace angle_selection_detail

  namespace angle_selection_detail {
    template <class T>
    void select_list_angles_impl(const TensorInput& spectrum,
                                 const TensorInput& directions,
                                 const TensorInput& direction_validity,
                                 const TensorInput& valid_rows,
                                 const angle_selection_detail::Model& model,
                                 const TensorOutput& angles,
                                 const TensorOutput& written_count,
                                 const TensorOutput& overflow,
                                 const TensorOutput& status,
                                 const TensorOutput& row_count_status,
                                 double minimum_separation_rad,
                                 PartialAngleResults partial_results,
                                 const coordinates::AngleConvention& convention,
                                 cudaStream_t stream) {
      detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(directions.tensor());
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_select_list_angles(spectrum.get(),
                                       directions.get(),
                                       direction_validity.get(),
                                       valid_rows.get(),
                                       model.scalar,
                                       model.device.get(),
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
  }  // namespace angle_selection_detail

  /** @see curf_select_list_angles */
  template <class T>
  void select_list_angles(
      const TensorInput& spectrum,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    angle_selection_detail::select_list_angles_impl<T>(
        spectrum,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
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

  /** @see curf_select_list_angles */
  template <class T>
  void select_list_angles(
      const TensorInput& spectrum,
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
    angle_selection_detail::select_list_angles_impl<T>(
        spectrum,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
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

  /** @see curf_select_list_angles */
  template <class T>
  void select_list_angles(
      const TensorInput& spectrum,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      const TensorOutput& row_count_status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    angle_selection_detail::select_list_angles_impl<T>(
        spectrum,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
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

  /** @see curf_select_list_angles */
  template <class T>
  void select_list_angles(
      const TensorInput& spectrum,
      const TensorInput& directions,
      const TensorInput& requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      cudaStream_t stream = cudaStreamPerThread) {
    angle_selection_detail::select_list_angles_impl<T>(
        spectrum,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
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

  namespace angle_selection_detail {
    template <class T>
    void select_grid_angles_impl(const TensorInput& spectrum,
                                 std::span<const double> azimuth,
                                 std::span<const double> elevation,
                                 const TensorInput& direction_validity,
                                 const TensorInput& valid_rows,
                                 const angle_selection_detail::Model& model,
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
      detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(angles.tensor());
      coordinates::geometry_detail::call_checked([&](auto* error) {
        return curf_select_grid_angles(spectrum.get(),
                                       azimuth.data(),
                                       azimuth.size(),
                                       elevation.data(),
                                       elevation.size(),
                                       direction_validity.get(),
                                       valid_rows.get(),
                                       model.scalar,
                                       model.device.get(),
                                       angles.get(),
                                       written_count.get(),
                                       overflow.get(),
                                       status.get(),
                                       row_count_status.get(),
                                       minimum_separation_rad,
                                       static_cast<std::uint8_t>(partial_results),
                                       convention.c_record(),
                                       refine,
                                       stream,
                                       error);
      });
    }
  }  // namespace angle_selection_detail

  /** @see curf_select_grid_angles */
  template <class T>
  void select_grid_angles(
      const TensorInput& spectrum,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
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
    angle_selection_detail::select_grid_angles_impl<T>(
        spectrum,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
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

  /** @see curf_select_grid_angles */
  template <class T>
  void select_grid_angles(
      const TensorInput& spectrum,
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
    angle_selection_detail::select_grid_angles_impl<T>(
        spectrum,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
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

  /** @see curf_select_grid_angles */
  template <class T>
  void select_grid_angles(
      const TensorInput& spectrum,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_count,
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
    angle_selection_detail::select_grid_angles_impl<T>(
        spectrum,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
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

  /** @see curf_select_grid_angles */
  template <class T>
  void select_grid_angles(
      const TensorInput& spectrum,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& requested_count,
      const TensorOutput& angles,
      const TensorOutput& written_count,
      const TensorOutput& overflow,
      const TensorOutput& status,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false,
      cudaStream_t stream = cudaStreamPerThread) {
    angle_selection_detail::select_grid_angles_impl<T>(
        spectrum,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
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

  namespace angle_selection_detail {
    template <class T>
    AngleSelectionRequirements select_list_angles_requirements_impl(
        const TensorInput& spectrum,
        const TensorInput& directions,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention) {
      detail::check_real_type<T>(spectrum.tensor());
      detail::check_real_type<T>(directions.tensor());
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_select_list_angles_requirements(spectrum.get(),
                                                        directions.get(),
                                                        direction_validity.get(),
                                                        valid_rows.get(),
                                                        model.scalar,
                                                        model.device.get(),
                                                        minimum_separation_rad,
                                                        static_cast<std::uint8_t>(partial_results),
                                                        convention.c_record(),
                                                        angle_capacity,
                                                        result,
                                                        shapes,
                                                        shape_capacity,
                                                        error);
          });
    }
  }  // namespace angle_selection_detail

  /** @see curf_select_list_angles_requirements */
  template <class T>
  AngleSelectionRequirements select_list_angles_requirements(
      const TensorInput& spectrum,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return angle_selection_detail::select_list_angles_requirements_impl<T>(
        spectrum,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_select_list_angles_requirements */
  template <class T>
  AngleSelectionRequirements select_list_angles_requirements(
      const TensorInput& spectrum,
      const TensorInput& directions,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return angle_selection_detail::select_list_angles_requirements_impl<T>(
        spectrum,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_select_list_angles_requirements */
  template <class T>
  AngleSelectionRequirements select_list_angles_requirements(
      const TensorInput& spectrum,
      const TensorInput& directions,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_count,
      std::int64_t angle_capacity,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return angle_selection_detail::select_list_angles_requirements_impl<T>(
        spectrum,
        directions,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  /** @see curf_select_list_angles_requirements */
  template <class T>
  AngleSelectionRequirements select_list_angles_requirements(
      const TensorInput& spectrum,
      const TensorInput& directions,
      const TensorInput& requested_count,
      std::int64_t angle_capacity,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight) {
    return angle_selection_detail::select_list_angles_requirements_impl<T>(
        spectrum,
        directions,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        minimum_separation_rad,
        partial_results,
        convention);
  }

  namespace angle_selection_detail {
    template <class T>
    AngleSelectionRequirements select_grid_angles_requirements_impl(
        const TensorInput& spectrum,
        std::span<const double> azimuth,
        std::span<const double> elevation,
        const TensorInput& direction_validity,
        const TensorInput& valid_rows,
        const angle_selection_detail::Model& model,
        std::int64_t angle_capacity,
        double minimum_separation_rad,
        PartialAngleResults partial_results,
        const coordinates::AngleConvention& convention,
        bool refine) {
      detail::check_real_type<T>(spectrum.tensor());
      return angle_selection_detail::requirements(
          [&](auto* result, auto* shapes, auto shape_capacity, auto* error) {
            return curf_select_grid_angles_requirements(spectrum.get(),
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
                                                        refine,
                                                        angle_capacity,
                                                        result,
                                                        shapes,
                                                        shape_capacity,
                                                        error);
          });
    }
  }  // namespace angle_selection_detail

  /** @see curf_select_grid_angles_requirements */
  template <class T>
  AngleSelectionRequirements select_grid_angles_requirements(
      const TensorInput& spectrum,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return angle_selection_detail::select_grid_angles_requirements_impl<T>(
        spectrum,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  /** @see curf_select_grid_angles_requirements */
  template <class T>
  AngleSelectionRequirements select_grid_angles_requirements(
      const TensorInput& spectrum,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      std::int32_t requested_count,
      std::int64_t angle_capacity,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return angle_selection_detail::select_grid_angles_requirements_impl<T>(
        spectrum,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  /** @see curf_select_grid_angles_requirements */
  template <class T>
  AngleSelectionRequirements select_grid_angles_requirements(
      const TensorInput& spectrum,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& direction_validity,
      const TensorInput& valid_rows,
      const TensorInput& requested_count,
      std::int64_t angle_capacity,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return angle_selection_detail::select_grid_angles_requirements_impl<T>(
        spectrum,
        azimuth,
        elevation,
        direction_validity,
        valid_rows,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

  /** @see curf_select_grid_angles_requirements */
  template <class T>
  AngleSelectionRequirements select_grid_angles_requirements(
      const TensorInput& spectrum,
      std::span<const double> azimuth,
      std::span<const double> elevation,
      const TensorInput& requested_count,
      std::int64_t angle_capacity,
      double minimum_separation_rad = 0,
      PartialAngleResults partial_results = PartialAngleResults::require_complete,
      const coordinates::AngleConvention& convention = coordinates::radar_boresight,
      bool refine = false) {
    return angle_selection_detail::select_grid_angles_requirements_impl<T>(
        spectrum,
        azimuth,
        elevation,
        nullptr,
        nullptr,
        angle_selection_detail::model(requested_count),
        angle_capacity,
        minimum_separation_rad,
        partial_results,
        convention,
        refine);
  }

}  // namespace curf::signal

#endif  // CURF_SIGNAL_ANGLE_SELECTION_HPP_
