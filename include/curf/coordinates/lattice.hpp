// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked header-only GPU lattice expansion and allocation guidance.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_LATTICE_HPP_
#define CURF_INCLUDE_CURF_COORDINATES_LATTICE_HPP_

#include <array>
#include <cstdint>
#include <type_traits>

#include "curf/abi.hpp"
#include "curf/coordinates/image_grid.hpp"
#include "curf/coordinates/lattice.h"
#include "curf/coordinates/polar.hpp"
#include "curf/detail/numeric_precision.hpp"
#include "curf/error.hpp"
#include "curf/requirements.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::coordinates {
  /** @brief Expand a regular grid into caller real TGeom[H,W,3]; TGeom is float or double. */
  template <typename TGeom>
  void generate_sample_points(const ImageGrid& grid,
                              const TensorOutput& output,
                              cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& output_tensor = output.tensor();
    curf::detail::check_real_type<TGeom>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_generate_grid_points(&grid.c_record(), &output_tensor, stream, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Expand explicit polar geometry into real TGeom[H,W,3] without inferring pulse sampling.
   */
  template <typename TGeom>
  void generate_sample_points(const PolarAuxiliaryGrid& grid,
                              const TensorOutput& output,
                              cudaStream_t stream = cudaStreamPerThread) {
    check_contract();
    const auto& output_tensor = output.tensor();
    curf::detail::check_real_type<TGeom>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    const auto status =
        curf_generate_polar_points(&grid.c_record(), &output_tensor, stream, &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }

  /** @brief Own compact TGeom[rows,columns,3] storage metadata; no CUDA or payload access occurs.
   */
  template <typename TGeom>
  TensorRequirements sample_points_requirements(std::int64_t rows, std::int64_t columns) {
    static_assert(std::is_same_v<TGeom, float> || std::is_same_v<TGeom, double>);
    check_contract();
    curf_tensor_requirements result{};
    std::array<std::int64_t, 3> shape{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_sample_points_requirements(&result,
                                                        shape.data(),
                                                        shape.size(),
                                                        rows,
                                                        columns,
                                                        sizeof(TGeom) * 8,
                                                        &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    return TensorRequirements{result.dtype,
                              {shape[0], shape[1], shape[2]},
                              result.minimum_alignment,
                              result.storage_bytes};
  }

  /** @brief Expand a curved surface; caller checks the device numerical status after completion. */
  inline void generate_sample_points(const curf_wgs84_surface& surface,
                                     const TensorOutput& output,
                                     const TensorOutput& numerical_status,
                                     cudaStream_t stream) {
    check_contract();
    const auto& output_tensor = output.tensor();
    const auto& numerical_status_tensor = numerical_status.tensor();
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_generate_wgs84_surface_points(&surface,
                                                           &output_tensor,
                                                           &numerical_status_tensor,
                                                           stream,
                                                           &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
  }
}  // namespace curf::coordinates
#endif  // CURF_INCLUDE_CURF_COORDINATES_LATTICE_HPP_
