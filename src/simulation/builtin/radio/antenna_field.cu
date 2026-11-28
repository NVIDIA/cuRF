// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CUDA field evaluation of the built-in antenna patterns.
 *
 * One kernel covers every family: it rotates each body-frame direction into
 * the pattern frame, evaluates the scalar voltage, Jones vector or measured
 * table there, and re-expresses the pattern-frame H/V field on the body-frame
 * H/V basis of the IAntennaPattern contract.
 */
#include <curf/core/tensor.hpp>
#include <curf/simulation/radio/receiver_effect.hpp>
#include <curf/simulation/radio/scalar_antenna_math.cuh>
#include <initializer_list>
#include <limits>

#include "radio/antenna_field.hpp"

namespace curf::scene::detail {
  namespace {
    using radio::scalar::polarization_basis;
    using radio::scalar::Quat;
    using radio::scalar::rotate;

    // Bilinear interpolation of corner values (lower-left, lower-right,
    // upper-left, upper-right) with fractional azimuth and elevation weights.
    __device__ inline double bilinear(double lower_left,
                                      double lower_right,
                                      double upper_left,
                                      double upper_right,
                                      double azimuth_weight,
                                      double elevation_weight) {
      const double lower = lower_left + (lower_right - lower_left) * azimuth_weight;
      const double upper = upper_left + (upper_right - upper_left) * azimuth_weight;
      return lower + (upper - lower) * elevation_weight;
    }

    // H and V field of a pattern-frame direction.
    struct Field {
      c128 h, v;
    };

    // Index of the cell that holds `value` on a strictly increasing axis of
    // `count` >= 2 nodes: the largest i <= count - 2 with axis[i] <= value. The
    // caller has checked axis[0] <= value <= axis[count - 1].
    __device__ inline std::int32_t table_cell(const double* axis,
                                              std::int32_t count,
                                              double value) {
      std::int32_t lower = 0, upper = count - 1;
      while (upper - lower > 1) {
        const std::int32_t middle = lower + (upper - lower) / 2;
        if (value >= axis[middle])
          lower = middle;
        else
          upper = middle;
      }
      return lower;
    }

    // Interpolate the table's H and V fields at a pattern-frame direction, or
    // return the authored outside value beyond the grid. Scaled by the peak.
    __device__ inline Field table_field(const AntennaProfile& pattern, Vec3 direction) {
      const double azimuth =
          direction.x == 0 && direction.y == 0 ? 0 : atan2(direction.y, direction.x);
      const double elevation = atan2(direction.z, hypot(direction.x, direction.y));
      const double* azimuths = pattern.table_axes;
      const double* elevations = pattern.table_axes + pattern.azimuth_count;
      const std::size_t stride = static_cast<std::size_t>(pattern.azimuth_count);
      const std::size_t nodes = stride * static_cast<std::size_t>(pattern.elevation_count);
      c128 values[2]{{static_cast<double>(pattern.outside[0].real()),
                      static_cast<double>(pattern.outside[0].imag())},
                     {static_cast<double>(pattern.outside[1].real()),
                      static_cast<double>(pattern.outside[1].imag())}};

      if (azimuth >= azimuths[0] && azimuth <= azimuths[pattern.azimuth_count - 1] &&
          elevation >= elevations[0] && elevation <= elevations[pattern.elevation_count - 1]) {
        const std::int32_t column = table_cell(azimuths, pattern.azimuth_count, azimuth);
        const std::int32_t row = table_cell(elevations, pattern.elevation_count, elevation);

        // Divide by the spacing directly; its reciprocal may not be finite.
        const double azimuth_weight =
            (azimuth - azimuths[column]) / (azimuths[column + 1] - azimuths[column]);
        const double elevation_weight =
            (elevation - elevations[row]) / (elevations[row + 1] - elevations[row]);
        const std::size_t index = static_cast<std::size_t>(row) * stride + column;
        for (std::size_t component = 0; component < 2; ++component) {
          const c64* field = pattern.table_field + component * nodes;
          const c64 lower_left = field[index];
          const c64 lower_right = field[index + 1];
          const c64 upper_left = field[index + stride];
          const c64 upper_right = field[index + stride + 1];
          values[component] = {bilinear(lower_left.real(),
                                        lower_right.real(),
                                        upper_left.real(),
                                        upper_right.real(),
                                        azimuth_weight,
                                        elevation_weight),
                               bilinear(lower_left.imag(),
                                        lower_right.imag(),
                                        upper_left.imag(),
                                        upper_right.imag(),
                                        azimuth_weight,
                                        elevation_weight)};
        }
      }
      return {values[0] * pattern.peak, values[1] * pattern.peak};
    }

    // Pattern-frame field: the table, the Jones vector times the scalar
    // voltage, or the scalar voltage on H.
    __device__ inline Field pattern_field(const AntennaProfile& pattern, Vec3 local) {
      if (pattern.table_axes) return table_field(pattern, local);
      const double voltage =
          radio::scalar::voltage(static_cast<radio::ScalarPatternFamily>(pattern.family),
                                 pattern.peak,
                                 pattern.az,
                                 pattern.el,
                                 local);
      if (!pattern.polarized) return {{voltage, 0}, {0, 0}};
      return {c128{pattern.jones[0], pattern.jones[1]} * voltage,
              c128{pattern.jones[2], pattern.jones[3]} * voltage};
    }

    // One thread per [row, carrier] direction. The warm-up launch has count zero.
    __global__ void field_kernel(const double* directions,
                                 c64* out,
                                 std::size_t count,
                                 const __grid_constant__ AntennaProfile pattern) {
      const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      const Vec3 body{directions[3 * i], directions[3 * i + 1], directions[3 * i + 2]};
      const double(&m)[4] = pattern.pattern_to_body;
      const Quat mount{m[0], m[1], m[2], m[3]};

      // Without a mounting the pattern and body bases coincide exactly.
      const Vec3 local =
          pattern.mounted ? rotate({mount.w, -mount.x, -mount.y, -mount.z}, body) : body;
      const Field local_field = pattern_field(pattern, local);
      Field result = local_field;
      if (pattern.mounted) {
        // Rotate the pattern's H/V axes into the body frame and project them
        // onto the body H/V basis of this direction.
        const radio::scalar::Polarization pattern_axes = polarization_basis(local),
                                          body_axes = polarization_basis(body);
        const Vec3 h = rotate(mount, pattern_axes.h), v = rotate(mount, pattern_axes.v);
        result = {local_field.h * dot(h, body_axes.h) + local_field.v * dot(v, body_axes.h),
                  local_field.h * dot(h, body_axes.v) + local_field.v * dot(v, body_axes.v)};
      }
      out[2 * i] = {static_cast<float>(result.h.real()), static_cast<float>(result.h.imag())};
      out[2 * i + 1] = {static_cast<float>(result.v.real()), static_cast<float>(result.v.imag())};
    }

    // A dense CUDA tensor of the given type and extents on `device`.
    Status field_view(const TensorView& value,
                      DType dtype,
                      std::initializer_list<std::int64_t> dims,
                      int device) noexcept {
      if (value.dtype != dtype || value.device != Device::cuda || value.device_id != device ||
          value.rank != dims.size())
        return invalid("antenna field tensor type/rank/device differs");
      std::size_t axis = 0;
      for (const std::int64_t dimension : dims)
        if (value.shape[axis++] != dimension) return invalid("antenna field tensor extent differs");
      return validate_dense_view(value);
    }
  }  // namespace

  Status warm_antenna_kernels(cudaStream_t stream) noexcept {
    field_kernel<<<1, 1, 0, stream>>>(nullptr, nullptr, 0, AntennaProfile{});
    return cuda_status(cudaGetLastError());
  }

  // Check the four tensors, then launch one thread per direction.
  Status antenna_field(const AntennaProfile& profile,
                       const TensorView& directions,
                       const TensorView& frequency,
                       const TensorView& beam,
                       TensorView out,
                       const ExecCtx& ctx) noexcept {
    if (!ctx.stream) return invalid("antenna field requires an explicit stream");
    if (directions.rank != 3 || directions.shape[0] < 0 || directions.shape[1] < 0)
      return invalid("antenna direction shape differs");
    const std::int64_t rows = directions.shape[0], carriers = directions.shape[1];
    Status status = field_view(directions, DType::f64, {rows, carriers, 3}, ctx.device);
    if (is_ok(status)) status = field_view(frequency, DType::f64, {rows}, ctx.device);
    if (is_ok(status)) status = field_view(beam, DType::u32, {rows}, ctx.device);
    if (is_ok(status)) status = field_view(out, DType::c64, {rows, carriers, 2}, ctx.device);
    if (is_ok(status)) status = radio::disjoint_views(out, directions);
    if (is_ok(status)) status = radio::disjoint_views(out, frequency);
    if (is_ok(status)) status = radio::disjoint_views(out, beam);
    if (!is_ok(status)) return status;

    const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(carriers);
    const std::size_t blocks = (count + 127) / 128;
    if (blocks > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      return unsupported("antenna field exceeds the CUDA launch grid");
    if (count)
      field_kernel<<<static_cast<unsigned>(blocks), 128, 0, ctx.stream>>>(
          static_cast<const double*>(directions.data),
          static_cast<c64*>(out.data),
          count,
          profile);
    return cuda_status(cudaGetLastError());
  }
}  // namespace curf::scene::detail
