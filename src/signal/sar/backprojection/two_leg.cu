// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <limits>

#include "signal/sar/backprojection/backprojection.hpp"
#include "signal/sar/two_leg/prepared.hpp"

namespace curf::detail {
  namespace {
    namespace bp = scene::detail::backprojection;
    using bp::FormationGrid;

    template <typename T>
    bp::StridedMatrix<T> borrow(TensorView view) {
      return {static_cast<T*>(view.data), view.s0, view.s1};
    }

    Vec3 vector(const double (&values)[3]) { return {values[0], values[1], values[2]}; }

    double norm(Vec3 value) { return std::hypot(value.x, value.y, value.z); }

    void validate_grid_extent(const curf_image_grid& grid) {
      constexpr double max_coordinate_m = 1e9;
      for (int axis = 0; axis < 3; ++axis) {
        const double origin = grid.origin_m[axis];
        const double row = (grid.rows - 1) * grid.row_step_m[axis];
        const double column = (grid.columns - 1) * grid.column_step_m[axis];
        if (!(std::max({std::abs(origin),
                        std::abs(origin + row),
                        std::abs(origin + column),
                        std::abs(origin + row + column)}) <= max_coordinate_m)) {
          unsupported("Tx/Rx grid exceeds the Cartesian coordinate envelope");
        }
      }
    }

    double anchor_remainder(const curf_image_grid& grid, double minimum_range) {
      // The centre anchor is at most eight steps from any pixel on each axis.
      // Sum the step norms to bound skew grids as well as orthogonal ones.
      const double delta =
          std::min<std::int64_t>(grid.columns - 1, bp::kBlockSide / 2) *
              norm(vector(grid.column_step_m)) +
          std::min<std::int64_t>(grid.rows - 1, bp::kBlockSide / 2) * norm(vector(grid.row_step_m));
      if (!std::isfinite(minimum_range) || minimum_range <= 0 || !(delta <= minimum_range / 4)) {
        throw std::invalid_argument(
            "Tx/Rx Taylor requires a positive leg bound at least four times the block radius");
      }
      const double ratio = delta / minimum_range;
      const double remainder = delta * ratio * ratio * ratio;
      return remainder;
    }
  }  // namespace

  void validate_two_leg_config(const curf_image_grid& grid,
                               const curf_backprojection_config& config) {
    constexpr int max_columns = std::numeric_limits<int>::max() - bp::kBlockSide;
    if (grid.rows > bp::kBlockSide * 65535 || grid.columns > max_columns)
      unsupported("Tx/Rx formation exceeds image launch limits");
    validate_grid_extent(grid);
    switch (config.backend) {
      case CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64:
        static_cast<void>(anchor_remainder(grid, config.minimum_leg_range_m));
        break;
      case CURF_BACKPROJECTION_DIRECT_FP64:
        if (config.minimum_leg_range_m != 0)
          throw std::invalid_argument("Direct Tx/Rx formation takes no leg bound");
        break;
      default:
        unsupported("Unsupported explicit Tx/Rx backend");
    }
  }

  void validate_two_leg_points(const PointView& points, const curf_backprojection_config& config) {
    if (config.backend != CURF_BACKPROJECTION_DIRECT_FP64)
      unsupported("Explicit Tx/Rx points require direct_fp64");
    if (config.minimum_leg_range_m != 0 || points.bits != 64)
      throw std::invalid_argument("Direct Tx/Rx points require float64 geometry and no leg bound");
    if (points.rows > bp::kBlockSide * 65535 ||
        points.columns > std::numeric_limits<int>::max() - bp::kBlockSide)
      unsupported("Tx/Rx formation exceeds image launch limits");
  }

  void validate_two_leg_request(const curf_backprojection_config& config,
                                const BackprojectionRequest& request) {
    if (request.grid)
      validate_two_leg_config(*request.grid, config);
    else
      validate_two_leg_points(request.points, config);
    if (request.profiles.n0 > std::numeric_limits<int>::max())
      unsupported("Tx/Rx formation exceeds pulse launch limits");
    if (!(request.spacing >= 1e-9 && request.spacing <= 1e9) || !std::isfinite(request.origin) ||
        std::abs(request.origin) > 1e10 || !(request.frequency > 0 && request.frequency <= 1e12)) {
      throw std::invalid_argument(
          "Tx/Rx range or frequency sampling exceeds its finite numeric envelope");
    }
    if (config.backend == CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64) {
      const double remainder = anchor_remainder(*request.grid, config.minimum_leg_range_m);
      if (!(remainder * (2 / kSpeedOfLight) * request.frequency <= 1e-5) ||
          !(remainder / request.spacing <= 1e-3))
        unsupported("Tx/Rx Taylor exceeds the phase or bin error bound for this grid");
    }
  }

  template <typename T>
  void launch_two_leg_backprojection(const curf_backprojection_config& config,
                                     const BackprojectionRequest& request,
                                     TensorView rx,
                                     cudaStream_t stream,
                                     TwoLegOutput output) {
    if (output != TwoLegOutput::Overwrite && (request.profiles.n0 == 0 || request.profiles.n1 == 1))
      return;
    const auto* grid = request.grid;
    const bool anchored = config.backend == CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64;
    auto write = bp::CheckedOutput::Overwrite;
    if (output == TwoLegOutput::Add) write = bp::CheckedOutput::Add;
    if (output == TwoLegOutput::Subtract) write = bp::CheckedOutput::Subtract;
    using Complex = cuda::std::complex<T>;
    const bp::CheckedProfiles<T> profiles{
        borrow<const Complex>(request.profiles),
        borrow<const double>(request.positions),
        borrow<const double>(rx),
        borrow<const double>(request.references),
        borrow<const T>(request.weights),
        borrow<Complex>(request.image),
        request.spacing,
        request.origin,
        anchored ? bp::CheckedKernel::Anchored : bp::CheckedKernel::Direct,
        write,
        {static_cast<const double*>(request.points.data),
         request.points.row_stride,
         request.points.column_stride,
         request.points.axis_stride}};
    const FormationGrid formation{
        grid ? vector(grid->column_step_m) : Vec3{},
        grid ? vector(grid->row_step_m) : Vec3{},
        grid ? vector(grid->origin_m) : Vec3{},
        1,
        1,
        static_cast<int>(request.image.n1),
        static_cast<int>(request.image.n0),
        static_cast<int>(request.profiles.n1),
        request.profiles.n1 == 1 ? 0 : static_cast<int>(request.profiles.n0),
        request.frequency,
        kSpeedOfLight / (2 * request.spacing)};
    cuda_check(bp::submit_prepared(stream, formation, profiles));
  }

  template void launch_two_leg_backprojection<float>(const curf_backprojection_config&,
                                                     const BackprojectionRequest&,
                                                     TensorView,
                                                     cudaStream_t,
                                                     TwoLegOutput);
  template void launch_two_leg_backprojection<double>(const curf_backprojection_config&,
                                                      const BackprojectionRequest&,
                                                      TensorView,
                                                      cudaStream_t,
                                                      TwoLegOutput);
}  // namespace curf::detail
