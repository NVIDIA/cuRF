// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <matx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda/std/array>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>

#include "common/processing/matx_guard.hpp"
#include "common/processing/matx_views.hpp"
#include "coordinates/processing/lattice.hpp"
#include "curf/error.hpp"

namespace curf::detail {
  namespace {
    /// @brief Carry only numerical geometry into MatX's executor; frame metadata remains host-only.
    template <typename G, bool Polar>
    struct PointFormula {
      double origin[3], row[3], column[3];
      double radius, radial_step, angular_step;
      std::int64_t center_row, center_column;

      __host__ __device__ G operator()(cuda::std::array<matx::index_t, 3> index,
                                       [[maybe_unused]] auto shape) const {
        const auto axis = index[2];
        if constexpr (Polar) {
          const double rho = radius + static_cast<double>(index[0] - center_row) * radial_step;
          const double theta = static_cast<double>(index[1] - center_column) * angular_step;
          return static_cast<G>(origin[axis] +
                                rho * (cos(theta) * row[axis] + sin(theta) * column[axis]));
        } else {
          return static_cast<G>(origin[axis] + static_cast<double>(index[0]) * row[axis] +
                                static_cast<double>(index[1]) * column[axis]);
        }
      }
    };

    /// @brief Execute the unchanged affine/range-bearing expression through MatX's launch tooling.
    template <typename G, bool Polar>
    void assign(const curf_image_grid* regular,
                const curf_polar_auxiliary_grid* polar,
                const DLTensor* output,
                cudaStream_t stream) {
      const auto layout = device_layout(output, kDLFloat, sizeof(G) * 8);
      const auto rows = Polar ? polar->rows : regular->rows;
      const auto columns = Polar ? polar->columns : regular->columns;
      if (layout.rank != 3 || layout.shape[0] != rows || layout.shape[1] != columns ||
          layout.shape[2] != 3)
        throw std::invalid_argument("Point output must match real [rows,columns,3]");
      const auto metadata = Polar ? metadata_region_for(std::span(polar, 1))
                                  : metadata_region_for(std::span(regular, 1));
      if (metadata_regions_overlap(layout.region, metadata))
        throw std::invalid_argument("Point payload overlaps its host geometry record");
      if constexpr (std::is_same_v<G, float>) {
        for (int axis = 0; axis < 3; ++axis) {
          long double bound = 0;
          if constexpr (Polar) {
            const long double radius =
                polar->range_center_m +
                static_cast<long double>(rows - 1 - rows / 2) * polar->range_step_m;
            bound = std::abs(static_cast<long double>(polar->apex_m[axis])) +
                    radius * (std::abs(static_cast<long double>(polar->look_direction[axis])) +
                              std::abs(static_cast<long double>(polar->cross_direction[axis])));
          } else {
            for (int row = 0; row < 2; ++row)
              for (int col = 0; col < 2; ++col) {
                const long double value =
                    regular->origin_m[axis] +
                    static_cast<long double>(row * (rows - 1)) * regular->row_step_m[axis] +
                    static_cast<long double>(col * (columns - 1)) * regular->column_step_m[axis];
                bound = std::max(bound, std::abs(value));
              }
          }
          if (bound > std::numeric_limits<float>::max())
            throw std::invalid_argument("Host geometry exceeds float32 point range");
        }
      }
      PointFormula<G, Polar> formula{};
      for (int axis = 0; axis < 3; ++axis) {
        formula.origin[axis] = Polar ? polar->apex_m[axis] : regular->origin_m[axis];
        formula.row[axis] = Polar ? polar->look_direction[axis] : regular->row_step_m[axis];
        formula.column[axis] = Polar ? polar->cross_direction[axis] : regular->column_step_m[axis];
      }
      if constexpr (Polar) {
        formula.radius = polar->range_center_m;
        formula.radial_step = polar->range_step_m;
        formula.angular_step = polar->bearing_step_rad;
        formula.center_row = rows / 2;
        formula.center_column = columns / 2;
      }
      check_stream_context(stream);
      invoke_matx([&] {
        auto destination = matx_view<G, 3>(layout);
        (destination = matx::apply_idx(
             formula,
             matx::zeros<int>(cuda::std::array<matx::index_t, 3>{rows, columns, 3})))
            .run(stream);
      });
      cuda_check(cudaGetLastError());
    }
  }  // namespace

  void generate_points(const curf_image_grid* regular,
                       const curf_polar_auxiliary_grid* polar,
                       const DLTensor* output,
                       cudaStream_t stream) {
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = regular ? curf_image_grid_validate(regular, &diagnostic)
                                : curf_polar_auxiliary_grid_validate(polar, &diagnostic);
    if (status != CURF_SUCCESS) throw Error(status, diagnostic);
    if (!output || output->dtype.code != kDLFloat ||
        (output->dtype.bits != 32 && output->dtype.bits != 64))
      throw std::invalid_argument("Point output must use float32/64 geometry");
    if (regular) {
      if (output->dtype.bits == 32)
        assign<float, false>(regular, nullptr, output, stream);
      else
        assign<double, false>(regular, nullptr, output, stream);
    } else {
      if (output->dtype.bits == 32)
        assign<float, true>(nullptr, polar, output, stream);
      else
        assign<double, true>(nullptr, polar, output, stream);
    }
  }
}  // namespace curf::detail
