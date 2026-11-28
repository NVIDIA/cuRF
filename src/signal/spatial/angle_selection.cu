// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "subspace_internal.cuh"

namespace curf::detail::subspace {
  namespace {
    struct Eligibility {
      RuntimeIndex validity, outcome;
      Index count;
      bool item_validity;

      __device__ bool allows(Index item, Index q) const {
        return (!validity.data || load<uint8_t>(validity, item_validity ? item * count + q : q)) &&
               (!outcome.data || load<uint32_t>(outcome, item * count + q) == 0);
      }
    };

    RuntimeLayout validity_layout(const DLTensor* validity,
                                  const Batch& b,
                                  const Shape& scan_shape,
                                  bool execution) {
      if (!validity) return {};
      Shape shape = scan_shape;
      if (validity->ndim != static_cast<int>(scan_shape.size()))
        shape.insert(shape.begin(), b.items.begin(), b.items.end());
      return role(validity, shape, kDLUInt, 8, execution);
    }

    template <class T>
    __device__ T grid_value(const RuntimeIndex& spectrum,
                            const Eligibility& eligibility,
                            const Grid& grid,
                            Index item,
                            Index offset) {
      const auto d = grid.directions[offset];
      if ((d.x == 0 && d.y == 0 && d.z == 0) || !eligibility.allows(item, offset))
        return -cuda::std::numeric_limits<T>::infinity();
      const T value = load<T>(spectrum, item * grid.azimuths * grid.elevations + offset);
      return isfinite(value) ? value : -cuda::std::numeric_limits<T>::infinity();
    }

    template <class T>
    __device__ bool grid_peak(const RuntimeIndex& spectrum,
                              const Eligibility& eligibility,
                              const Grid& grid,
                              Index item,
                              Index q,
                              T score) {
      const auto az = q / grid.elevations, el = q % grid.elevations;
      for (Index y = az - 1; y <= az + 1; ++y) {
        for (Index x = el - 1; x <= el + 1; ++x) {
          if (y < 0 || x < 0 || y >= grid.azimuths || x >= grid.elevations || (y == az && x == el))
            continue;
          if (grid_value<T>(spectrum, eligibility, grid, item, y * grid.elevations + x) >= score)
            return false;
        }
      }
      return true;
    }

    template <class T>
    __device__ double grid_offset(const RuntimeIndex& spectrum,
                                  const Eligibility& eligibility,
                                  const Grid& grid,
                                  Index item,
                                  Index q,
                                  Index stride,
                                  T score) {
      const auto a =
          static_cast<double>(grid_value<T>(spectrum, eligibility, grid, item, q - stride));
      const auto b =
          static_cast<double>(grid_value<T>(spectrum, eligibility, grid, item, q + stride));
      const double curvature = a - 2. * score + b;
      if (!isfinite(curvature) || curvature >= 0.) return 0;
      return fmin(.5, fmax(-.5, .5 * (a - b) / curvature));
    }

    struct Scan {
      RuntimeIndex spectrum, directions;
      Eligibility eligibility;
      Index count;
      double separation_cosine;
      AngleFrame frame;
      Grid grid;
      bool combined;
    };

    template <class T>
    __device__ bool scan_position(const Scan& scan,
                                  Index item,
                                  Index q,
                                  Index step,
                                  T score,
                                  curf_direction& direction,
                                  double& first,
                                  double& second) {
      constexpr double tolerance = 32 * cuda::std::numeric_limits<T>::epsilon();
      if (scan.grid.directions) {
        const auto& g = scan.grid;
        if (step && !grid_peak(scan.spectrum, scan.eligibility, g, item, q, score)) return false;
        direction = g.directions[q];
        if (direction.x == 0 && direction.y == 0 && direction.z == 0) return false;
        if (g.refine) {
          const auto r = q / g.elevations, c = q % g.elevations;
          double az = r, el = c;
          if (r > 0 && r + 1 < g.azimuths)
            az += grid_offset(scan.spectrum, scan.eligibility, g, item, q, g.elevations, score);
          if (c > 0 && c + 1 < g.elevations)
            el += grid_offset(scan.spectrum, scan.eligibility, g, item, q, 1, score);
          curf_direction refined{};
          if (to_direction(scan.frame,
                           g.azimuth_start + az * g.azimuth_step,
                           g.elevation_start + el * g.elevation_step,
                           tolerance,
                           refined))
            direction = refined;
        }
      } else {
        direction = {load<T>(scan.directions, q * 3),
                     load<T>(scan.directions, q * 3 + 1),
                     load<T>(scan.directions, q * 3 + 2)};
      }
      return from_direction(scan.frame, direction, tolerance, first, second);
    }

    template <class T>
    __global__ void select_kernel(const __grid_constant__ Models model,
                                  const __grid_constant__ Scan scan,
                                  const __grid_constant__ AngleResult out) {
      for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
           item < model.items;
           item += static_cast<Index>(gridDim.x) * blockDim.x) {
        clear_angles<T>(out, item);
        auto status = load<uint32_t>(model.status, item);
        Index written = 0;
        bool overflow = false;
        if (status == CURF_ANGLE_SELECTION_SUCCESS) {
          const auto requested = source_count(model, item);
          T previous = cuda::std::numeric_limits<T>::infinity();
          Index previous_direction = -1;
          for (int32_t step = 0; step < requested; ++step) {
            Index selected = -1;
            T best = -cuda::std::numeric_limits<T>::infinity();
            double best_first = 0, best_second = 0;
            for (Index q = 0; q < scan.count; ++q) {
              if (!scan.eligibility.allows(item, q)) continue;
              const T score = load<T>(scan.spectrum, item * scan.count + q);
              if (!isfinite(score) || score <= T{} || score <= best || score > previous ||
                  (score == previous && q <= previous_direction))
                continue;
              curf_direction direction{};
              double a = 0, b = 0;
              if (!scan_position(scan, item, q, step, score, direction, a, b)) continue;
              bool separated = true;
              for (Index prior = 0; prior < written; ++prior) {
                const Index offset = (item * out.capacity + prior) * 2;
                curf_direction earlier{};
                to_direction(scan.frame,
                             load<T>(out.angles, offset),
                             load<T>(out.angles, offset + 1),
                             32 * cuda::std::numeric_limits<T>::epsilon(),
                             earlier);
                if (direction_dot(direction, earlier) > scan.separation_cosine) {
                  separated = false;
                  break;
                }
              }
              if (!separated) continue;
              selected = q;
              best = score;
              best_first = a;
              best_second = b;
            }
            if (selected < 0) {
              status = written || (scan.combined && requested > scan.count)
                           ? CURF_ANGLE_SELECTION_INCOMPLETE
                           : CURF_ANGLE_SELECTION_NO_SOLUTION;
              break;
            }
            if (written == out.capacity) {
              overflow = true;
              status = CURF_ANGLE_SELECTION_INCOMPLETE;
              break;
            }
            const Index offset = (item * out.capacity + written) * 2;
            store(out.angles, offset, static_cast<T>(best_first));
            store(out.angles, offset + 1, static_cast<T>(best_second));
            ++written;
            previous = best;
            previous_direction = selected;
          }
        }
        finish_angles<T>(out, model.status, item, written, overflow, status);
      }
    }

    double uniform_step(std::span<const double> axis) {
      if (axis.size() < 3)
        throw std::invalid_argument("Refinement requires at least three samples per axis");
      const double step = axis[1] - axis[0];
      if (!(step > 0) || !std::isfinite(step))
        throw std::invalid_argument("Refinement requires increasing uniform axes");
      for (std::size_t i = 2; i < axis.size(); ++i)
        if (std::abs(axis[i] - axis[i - 1] - step) > 1e-9 * std::abs(step))
          throw std::invalid_argument("Refinement requires increasing uniform axes");
      return step;
    }

  }  // namespace

  void validate_grid_axes(std::span<const double> azimuth,
                          std::span<const double> elevation,
                          curf_angle_convention convention,
                          uint8_t refine) {
    if (azimuth.empty() || elevation.empty())
      throw std::invalid_argument("Grid selection needs nonempty coordinate axes");
    uint64_t generated = 0;
    curf_error error = CURF_ERROR_INIT;
    const auto result = curf_scan_directions(azimuth.data(),
                                             azimuth.size(),
                                             elevation.data(),
                                             elevation.size(),
                                             convention,
                                             nullptr,
                                             nullptr,
                                             0,
                                             &generated,
                                             &error);
    if (result != CURF_SUCCESS) throw Error(result, error);
    if (refine) {
      (void)uniform_step(azimuth);
      (void)uniform_step(elevation);
    }
  }

  Grid stage_grid(std::span<const double> azimuth,
                  std::span<const double> elevation,
                  curf_angle_convention convention,
                  uint8_t refine,
                  Index q,
                  bool has_items,
                  cudaStream_t stream,
                  std::optional<AsyncMemory>& workspace) {
    if (!has_items) {
      validate_grid_axes(azimuth, elevation, convention, refine);
      return {};
    }
    const double az_step = refine ? uniform_step(azimuth) : 0;
    const double el_step = refine ? uniform_step(elevation) : 0;
    std::vector<curf_direction> host_directions(q);
    uint64_t generated = 0;
    curf_error error = CURF_ERROR_INIT;
    const auto result = curf_scan_directions(azimuth.data(),
                                             azimuth.size(),
                                             elevation.data(),
                                             elevation.size(),
                                             convention,
                                             host_directions.data(),
                                             nullptr,
                                             q,
                                             &generated,
                                             &error);
    if (result != CURF_SUCCESS) throw Error(result, error);
    const auto size = bytes({q}, sizeof(curf_direction));
    workspace.emplace(size, current_device_pool(), stream);
    try {
      cuda_check(cudaMemcpyAsync(workspace->data,
                                 host_directions.data(),
                                 size,
                                 cudaMemcpyHostToDevice,
                                 stream));
      cuda_check(cudaStreamSynchronize(stream));
    } catch (...) {
      static_cast<void>(cudaStreamSynchronize(stream));
      throw;
    }
    return {static_cast<const curf_direction*>(workspace->data),
            static_cast<Index>(azimuth.size()),
            static_cast<Index>(elevation.size()),
            azimuth.front(),
            elevation.front(),
            az_step,
            el_step,
            bool(refine)};
  }

  void launch_selection(const Batch& b,
                        const AngleOutputs& out,
                        const SelectionInputs& in,
                        Grid grid,
                        int bits,
                        double separation,
                        uint8_t partial,
                        curf_angle_convention convention,
                        SelectionOrigin origin,
                        cudaStream_t stream) {
    if (!b.count) return;
    const Models model{runtime_index(b.rows),
                       runtime_index(in.counts),
                       runtime_index(out.status),
                       b.count,
                       b.capacity,
                       in.count == INT64_MAX ? in.count : in.count + 1,
                       in.requested};
    const Scan scan{runtime_index(in.spectrum),
                    runtime_index(in.directions),
                    {runtime_index(in.validity),
                     runtime_index(in.direction_status),
                     in.count,
                     in.item_validity},
                    in.count,
                    std::cos(separation),
                    angle_frame(convention),
                    grid,
                    origin == SelectionOrigin::music};
    const AngleResult target{runtime_index(out.angles),
                             runtime_index(out.written),
                             runtime_index(out.overflow),
                             out.capacity,
                             partial == CURF_ANGLE_SELECTION_TOP_RESULTS};
    if (bits == 32)
      select_kernel<float><<<blocks(b.count), threads, 0, stream>>>(model, scan, target);
    else
      select_kernel<double><<<blocks(b.count), threads, 0, stream>>>(model, scan, target);
    cuda_check(cudaGetLastError());
  }

  void execute_selection(const DLTensor* spectrum,
                         const DLTensor* directions,
                         std::span<const double> azimuth,
                         std::span<const double> elevation,
                         const DLTensor* validity,
                         const DLTensor* active,
                         int32_t scalar,
                         const DLTensor* counts,
                         const DLTensor* angles,
                         const DLTensor* written,
                         const DLTensor* overflow,
                         const DLTensor* status,
                         const DLTensor* row_status,
                         double min_sep,
                         uint8_t partial,
                         curf_angle_convention convention,
                         uint8_t refine,
                         cudaStream_t stream,
                         SelectionOrigin origin) {
    validate_selection_controls(min_sep, partial, convention, refine);
    if (!counts && scalar < 0) throw std::invalid_argument("Invalid requested count");
    const bool grid = !directions;
    const bool music = origin == SelectionOrigin::music;
    if (grid && (azimuth.empty() || elevation.empty()))
      throw std::invalid_argument("Grid selection needs nonempty coordinate axes");
    check_stream_context(stream);
    if (grid) reject_capture(stream);
    const int bits = component_bits(spectrum, false);
    const auto s = layout(spectrum, kDLFloat, bits, true);
    const std::size_t trailing = grid ? 2 : 1;
    if (s.shape.size() < trailing) throw std::invalid_argument("Invalid spectrum rank");
    const auto b = batch({s.shape.begin(), s.shape.end() - trailing}, active, true);
    const Index q = elements(std::span(s.shape).last(trailing));
    const auto scan_shape = std::span(s.shape).last(trailing);
    if ((!music && !q) || (grid && (q != elements(Shape{static_cast<Index>(azimuth.size()),
                                                        static_cast<Index>(elevation.size())}) ||
                                    azimuth.size() != static_cast<std::size_t>(scan_shape[0]))))
      throw std::invalid_argument("Scan and spectrum extents disagree");
    const Shape valid_shape(scan_shape.begin(), scan_shape.end());
    const Shape directions_shape{q, 3};
    const auto d =
        directions ? role(directions, directions_shape, kDLFloat, bits, true) : RuntimeLayout{};
    const auto v = validity_layout(validity, b, valid_shape, true);
    const auto c = counts ? role(counts, b.items, kDLInt, 32, true) : RuntimeLayout{};
    if (!music && !counts && scalar > q)
      throw std::invalid_argument("Requested count exceeds scan size");
    const auto out = angle_outputs(b, bits, active, angles, written, overflow, status, row_status);
    const std::array writable{out.angles.region,
                              out.written.region,
                              out.overflow.region,
                              out.status.region,
                              out.row_status.region};
    const std::array borrowed{s.region, d.region, v.region, c.region, b.rows.region};
    check_spatial_metadata(writable, borrowed);
    std::optional<AsyncMemory> workspace;
    const auto grid_view =
        grid
            ? stage_grid(azimuth, elevation, convention, refine, q, b.count != 0, stream, workspace)
            : Grid{};
    if (!music) {
      validate_rows(b, out.row_status, stream);
      if (b.count) {
        const Models model{runtime_index(b.rows),
                           runtime_index(c),
                           runtime_index(out.status),
                           b.count,
                           b.capacity,
                           q == INT64_MAX ? q : q + 1,
                           scalar};
        initialize(model, stream);
      }
    }
    launch_selection(b,
                     out,
                     {s, d, v, RuntimeLayout{}, c, q, scalar, v.shape.size() != trailing},
                     grid_view,
                     bits,
                     min_sep,
                     partial,
                     convention,
                     origin,
                     stream);
    if (workspace) workspace->release();
  }
}  // namespace curf::detail::subspace

using namespace curf::detail;
using namespace curf::detail::subspace;

extern "C" curf_status curf_select_list_angles(const DLTensor* spectrum,
                                               const DLTensor* directions,
                                               const DLTensor* direction_validity,
                                               const DLTensor* valid_rows,
                                               int32_t requested_count,
                                               const DLTensor* requested_counts,
                                               const DLTensor* angles,
                                               const DLTensor* written_count,
                                               const DLTensor* overflow,
                                               const DLTensor* status,
                                               const DLTensor* row_count_status,
                                               double minimum_separation_rad,
                                               uint8_t partial_results,
                                               curf_angle_convention convention,
                                               cudaStream_t stream,
                                               curf_error* error) {
  return guard_call("curf_select_list_angles", error, [&] {
    if (!directions) throw std::invalid_argument("A direction list is required");
    execute_selection(spectrum,
                      directions,
                      {},
                      {},
                      direction_validity,
                      valid_rows,
                      requested_count,
                      requested_counts,
                      angles,
                      written_count,
                      overflow,
                      status,
                      row_count_status,
                      minimum_separation_rad,
                      partial_results,
                      convention,
                      0,
                      stream);
  });
}

extern "C" curf_status curf_select_grid_angles(const DLTensor* spectrum,
                                               const double* azimuth,
                                               uint64_t azimuth_count,
                                               const double* elevation,
                                               uint64_t elevation_count,
                                               const DLTensor* direction_validity,
                                               const DLTensor* valid_rows,
                                               int32_t requested_count,
                                               const DLTensor* requested_counts,
                                               const DLTensor* angles,
                                               const DLTensor* written_count,
                                               const DLTensor* overflow,
                                               const DLTensor* status,
                                               const DLTensor* row_count_status,
                                               double minimum_separation_rad,
                                               uint8_t partial_results,
                                               curf_angle_convention convention,
                                               uint8_t refine,
                                               cudaStream_t stream,
                                               curf_error* error) {
  return guard_call("curf_select_grid_angles", error, [&] {
    if (!azimuth || !elevation || azimuth_count > PTRDIFF_MAX / sizeof(double) ||
        elevation_count > PTRDIFF_MAX / sizeof(double))
      throw std::invalid_argument("Invalid selection grid axes");
    execute_selection(spectrum,
                      nullptr,
                      std::span(azimuth, azimuth_count),
                      std::span(elevation, elevation_count),
                      direction_validity,
                      valid_rows,
                      requested_count,
                      requested_counts,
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
  });
}

extern "C" curf_status curf_select_list_angles_requirements(
    const DLTensor* spectrum,
    const DLTensor* directions,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_select_list_angles_requirements", error, [&] {
    validate_selection_controls(minimum_separation_rad, partial_results, convention, 0);
    const auto bits = component_bits(spectrum, false);
    const auto scan = layout(spectrum, kDLFloat, bits, false);
    constexpr std::size_t payload = 1;
    if (scan.shape.size() < payload) throw std::invalid_argument("Invalid spectrum rank");
    const auto b = batch({scan.shape.begin(), scan.shape.end() - payload}, valid_rows, false);
    const auto scan_shape = std::span(scan.shape).last(payload);
    const auto q = elements(scan_shape);
    if (!q || (!requested_counts && (requested_count < 0 || requested_count > q)))
      throw std::invalid_argument("Invalid scan size or requested count");
    (void)role(directions, Shape{q, 3}, kDLFloat, bits, false);
    (void)
        validity_layout(direction_validity, b, Shape(scan_shape.begin(), scan_shape.end()), false);
    if (requested_counts) (void)role(requested_counts, b.items, kDLInt, 32, false);
    angle_requirements(b,
                       bits,
                       valid_rows != nullptr,
                       {spectrum, directions, direction_validity, valid_rows, requested_counts},
                       angle_capacity,
                       result,
                       shapes,
                       shape_capacity);
  });
}

extern "C" curf_status curf_select_grid_angles_requirements(
    const DLTensor* spectrum,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_select_grid_angles_requirements", error, [&] {
    validate_selection_controls(minimum_separation_rad, partial_results, convention, refine);
    const auto bits = component_bits(spectrum, false);
    const auto scan = layout(spectrum, kDLFloat, bits, false);
    constexpr std::size_t payload = 2;
    if (scan.shape.size() < payload) throw std::invalid_argument("Invalid spectrum rank");
    const auto b = batch({scan.shape.begin(), scan.shape.end() - payload}, valid_rows, false);
    const auto scan_shape = std::span(scan.shape).last(payload);
    const auto q = elements(scan_shape);
    if (!q || (!requested_counts && (requested_count < 0 || requested_count > q)))
      throw std::invalid_argument("Invalid scan size or requested count");
    if (!azimuth || !elevation || azimuth_count != static_cast<uint64_t>(scan_shape[0]) ||
        elevation_count != static_cast<uint64_t>(scan_shape[1]))
      throw std::invalid_argument("Invalid selection grid axes");
    validate_grid_axes(std::span(azimuth, azimuth_count),
                       std::span(elevation, elevation_count),
                       convention,
                       refine);
    (void)
        validity_layout(direction_validity, b, Shape(scan_shape.begin(), scan_shape.end()), false);
    if (requested_counts) (void)role(requested_counts, b.items, kDLInt, 32, false);
    angle_requirements(b,
                       bits,
                       valid_rows != nullptr,
                       {spectrum, direction_validity, valid_rows, requested_counts},
                       angle_capacity,
                       result,
                       shapes,
                       shape_capacity,
                       nullptr,
                       nullptr,
                       {metadata_region_for(std::span(azimuth, azimuth_count)),
                        metadata_region_for(std::span(elevation, elevation_count))});
  });
}
