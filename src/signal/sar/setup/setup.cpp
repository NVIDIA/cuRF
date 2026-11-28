// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "signal/sar/setup/setup.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

#include "common/processing/cuda_tensor.hpp"
#include "coordinates/processing/wgs84.hpp"
#include "curf/constants.hpp"
#include "curf/error.hpp"

namespace curf::detail::sar_setup {
  namespace {
    using V = std::array<double, 3>;
    using L = long double;
    constexpr double light_speed = curf::constants::speed_of_light_m_per_s;

    /** @brief Finite Cartesian metadata arithmetic, independent of MatX payload execution. */
    V subtract(V a, V b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

    double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

    V arithmetic_midpoint(V tx, V rx) {
      return {0.5 * tx[0] + 0.5 * rx[0], 0.5 * tx[1] + 0.5 * rx[1], 0.5 * tx[2] + 0.5 * rx[2]};
    }

    double norm(V a) { return std::hypot(a[0], a[1], a[2]); }

    V scale(V a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }

    V unit(V a) {
      const auto n = norm(a);
      if (!(n > 0) || !std::isfinite(n)) throw std::invalid_argument("Degenerate SAR direction");
      return scale(a, 1 / n);
    }

    V triple(const double* p) { return {p[0], p[1], p[2]}; }

    void copy(V a, double* p) { std::copy(a.begin(), a.end(), p); }

    using curf::detail::checked;

    /** @brief Round a nonnegative analytical enclosure upward with a conservative FP margin. */
    double upper(L value) {
      if (!(value >= 0) || !std::isfinite(value) || value > std::numeric_limits<double>::max())
        throw std::invalid_argument("SAR analytical bound exceeds finite double range");
      if (value == 0) return 0;
      return std::nextafter(
          static_cast<double>(value * (1 + 128 * std::numeric_limits<double>::epsilon())),
          std::numeric_limits<double>::infinity());
    }

    /** @brief Validate role-independent accuracy controls; zero is a permitted strict override. */
    void validate_limits(const curf_sar_setup_limits* limits) {
      if (!limits) throw std::invalid_argument("SAR setup limits are null");
      for (auto x : {limits->approximation_phase_rad,
                     limits->trajectory_samples,
                     limits->aperture_ratio,
                     limits->bearing_half_angle_rad})
        if (!std::isfinite(x) || x < 0)
          throw std::invalid_argument("SAR limits must be finite and nonnegative");
    }

    /** @brief Describe readable metadata; null output records are rejected before region
     * comparison. */
    template <class T>
    MetadataRegion region(const T* p) {
      if (!p) throw std::invalid_argument("SAR setup record is null");
      return metadata_region_for(std::span(p, 1));
    }

    /** @brief Borrow and fully validate native inputs without allocating or publishing payloads. */
    class Aperture {
     public:
      explicit Aperture(const curf_sar_aperture_inputs* input) : input_(input) {
        region(input);
        const DLTensor* tensors[]{input->transmit_position_m,
                                  input->receive_position_m,
                                  input->reference_position_m,
                                  input->frequency_origin_hz,
                                  input->frequency_step_hz};
        for (int i = 0; i < 5; ++i)
          views_[i] = tensor_view(tensors[i], i < 3 ? 2 : 1, kDLFloat, 64, true);
        count_ = views_[0].n0;
        if (count_ < 2 || count_ > INT32_MAX || input->frequency_samples < 2 ||
            input->fft_length < input->frequency_samples || input->fft_length > INT32_MAX)
          throw std::invalid_argument("SAR setup requires P>=2, N>=2 and N<=K<=INT_MAX");
        for (int i = 0; i < 5; ++i) {
          if (views_[i].n0 != count_ || (i < 3 && views_[i].n1 != 3))
            throw std::invalid_argument("SAR setup arrays must share [P,3] positions and [P] axes");
          for (std::int64_t p = 0; p < count_; ++p)
            for (int j = 0; j < (i < 3 ? 3 : 1); ++j) {
              const auto x = value(i, p, j);
              if (!std::isfinite(x) || (i >= 3 && !(x > 0)))
                throw std::invalid_argument(
                    "SAR native metadata must be finite, with positive axes");
            }
        }
        for (std::int64_t p = 0; p < count_; ++p) {
          const L last = static_cast<L>(value(3, p)) +
                         (input->frequency_samples - 1) * static_cast<L>(value(4, p));
          if (!std::isfinite(last) || last > std::numeric_limits<double>::max())
            throw std::invalid_argument("SAR stored frequency axis exceeds finite double range");
        }
      }

      double value(int field, std::int64_t pulse, int axis = 0) const {
        const auto& v = views_[field];
        return static_cast<const double*>(v.data)[pulse * v.s0 + axis * v.s1];
      }

      V position(int field, std::int64_t p) const {
        return {value(field, p, 0), value(field, p, 1), value(field, p, 2)};
      }

      V midpoint(std::int64_t p) const {
        return arithmetic_midpoint(position(0, p), position(1, p));
      }

      std::int64_t count() const { return count_; }

      const curf_sar_aperture_inputs& inputs() const { return *input_; }

      /** @brief Reject writable/readable overlap including descriptor metadata before writes. */
      void disjoint(std::initializer_list<MetadataRegion> outputs,
                    std::initializer_list<MetadataRegion> extra = {}) const {
        const DLTensor* tensors[]{input_->transmit_position_m,
                                  input_->receive_position_m,
                                  input_->reference_position_m,
                                  input_->frequency_origin_hz,
                                  input_->frequency_step_hz};
        for (auto out : outputs) {
          require_disjoint_metadata(out, region(input_));
          for (int i = 0; i < 5; ++i) {
            require_disjoint_metadata(out, views_[i].region);
            require_disjoint_metadata(out, region(tensors[i]));
            const auto rank = static_cast<std::size_t>(tensors[i]->ndim);
            require_disjoint_metadata(out, metadata_region_for(std::span(tensors[i]->shape, rank)));
            if (tensors[i]->strides)
              require_disjoint_metadata(out,
                                        metadata_region_for(std::span(tensors[i]->strides, rank)));
          }
          for (auto in : extra) require_disjoint_metadata(out, in);
        }
        for (const auto* i = outputs.begin(); i != outputs.end(); ++i)
          for (const auto* j = i + 1; j != outputs.end(); ++j) require_disjoint_metadata(*i, *j);
      }

     private:
      const curf_sar_aperture_inputs* input_;
      std::array<TensorView, 5> views_{};
      std::int64_t count_ = 0;
    };

    /** @brief Compute values once for either the public component or composed setup. */
    curf_sar_aperture_geometry geometry(const Aperture& a) {
      curf_sar_aperture_geometry g{};
      curf_error error = CURF_ERROR_INIT;
      checked(curf_derive_sar_range_sampling(&g.sampling,
                                             a.value(3, 0),
                                             a.value(4, 0),
                                             a.inputs().frequency_samples,
                                             a.inputs().fft_length,
                                             &error),
              error);
      g.pulses = a.count();
      copy(a.position(2, (g.pulses - 1) / 2), g.reference_m);
      copy(a.midpoint((g.pulses - 1) / 2), g.phase_center_m);
      copy(subtract(a.midpoint(g.pulses - 1), a.midpoint(0)), g.displacement_m);
      L deviation = 0;
      for (std::int64_t p = 0; p < a.count(); ++p) {
        const L origin = static_cast<L>(a.value(3, p)) - a.value(3, 0);
        const L step = static_cast<L>(a.value(4, p)) - a.value(4, 0);
        deviation =
            std::max(deviation,
                     std::max(std::abs(origin),
                              std::abs(origin + (a.inputs().frequency_samples - 1) * step)));
      }
      g.frequency_deviation_hz = upper(deviation);
      return g;
    }

    /** @brief Validate midpoint payload and its descriptor arrays independently of input reads. */
    TensorView output_view(const DLTensor* output, const Aperture& a) {
      auto v = tensor_view(output, 2, kDLFloat, 64, true);
      if (v.n0 != a.count() || v.n1 != 3)
        throw std::invalid_argument("Effective position output must be float64 host [P,3]");
      require_disjoint_metadata(v.region, region(output));
      require_disjoint_metadata(v.region, metadata_region_for(std::span(output->shape, 2)));
      if (output->strides)
        require_disjoint_metadata(v.region, metadata_region_for(std::span(output->strides, 2)));
      return v;
    }

    /** @brief Final no-throw publication after every validation and suitability gate passes. */
    void publish(const Aperture& a, TensorView out) {
      for (std::int64_t p = 0; p < a.count(); ++p) {
        const auto mid = a.midpoint(p);
        for (int j = 0; j < 3; ++j)
          static_cast<double*>(out.data)[p * out.s0 + j * out.s1] = mid[j];
      }
    }

    /** @brief Derive the declared uniform projected-aperture physical sampling, not array
     * stretching.
     */
    template <class Position>
    curf_uniform_pga_setup uniform(Position midpoint,
                                   std::int64_t count,
                                   double frequency,
                                   const curf_wgs84_surface& surface,
                                   std::int64_t rows,
                                   double spacing) {
      curf_error error = CURF_ERROR_INIT;
      checked(curf_wgs84_surface_validate(&surface, &error), error);
      if (!(frequency > 0) || !std::isfinite(frequency))
        throw std::invalid_argument("PGA reference frequency must be positive and finite");
      const auto apex = midpoint((count - 1) / 2), center = triple(surface.center_m);
      const auto to_center = subtract(center, apex), look = unit(to_center);
      const auto displacement = subtract(midpoint(count - 1), midpoint(0));
      const auto track = unit(subtract(displacement, scale(look, dot(displacement, look))));
      const double step = dot(displacement, track) / (count - 1);
      if (!(step > 0) || !std::isfinite(step))
        throw std::invalid_argument("No positive finite projected pulse spacing");
      curf_uniform_pga_setup u{};
      u.grid.frame.frame_type = CURF_COORDINATE_FRAME_ECEF;
      u.grid.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
      copy(apex, u.grid.apex_m);
      copy(look, u.grid.look_direction);
      copy(track, u.grid.cross_direction);
      u.grid.range_center_m = norm(to_center);
      u.grid.range_step_m = spacing;
      u.grid.bearing_step_rad = light_speed / frequency / (2 * count * step);
      u.grid.rows = rows;
      u.grid.columns = count;
      checked(curf_polar_auxiliary_grid_validate(&u.grid, &error), error);
      u.pulse_step_m = step;
      u.source_step_m = step;
      u.pulse_origin_m = -static_cast<double>((count - 1) / 2) * step;
      u.source_origin_m = u.pulse_origin_m;
      u.monotone = 1;
      double previous = -std::numeric_limits<double>::infinity();
      for (std::int64_t p = 0; p < count; ++p) {
        const auto delta = subtract(midpoint(p), apex);
        const auto residual = subtract(delta, scale(track, u.pulse_origin_m + p * step));
        const auto transverse = subtract(residual, scale(look, dot(residual, look)));
        u.trajectory_error_samples = std::max(u.trajectory_error_samples, norm(transverse) / step);
        const auto coordinate = dot(delta, track);
        if (!(coordinate > previous)) u.monotone = 0;
        previous = coordinate;
      }
      u.aperture_ratio = (count - 1) * step / u.grid.range_center_m;
      u.bearing_half_angle_rad = static_cast<double>(count / 2) * u.grid.bearing_step_rad;
      if (!std::isfinite(u.trajectory_error_samples) || !std::isfinite(u.aperture_ratio) ||
          !std::isfinite(u.bearing_half_angle_rad))
        throw std::invalid_argument("Uniform-aperture measurements exceed finite range");
      return u;
    }

    /** @brief Lazy effective positions let the composed path defer all payload writes. */
    curf_uniform_pga_setup uniform(const Aperture& a,
                                   const curf_wgs84_surface& surface,
                                   std::int64_t rows,
                                   double spacing) {
      return uniform([&](std::int64_t p) { return a.midpoint(p); },
                     a.count(),
                     geometry(a).sampling.phase_reference_frequency_hz,
                     surface,
                     rows,
                     spacing);
    }

    /** @brief Compare all semantic PGA controls/metrics; never compare inactive struct padding. */
    void same_setup(const curf_uniform_pga_setup& supplied, const curf_uniform_pga_setup& derived) {
      const auto& a = supplied.grid;
      const auto& b = derived.grid;
      if (a.rows != b.rows || a.columns != b.columns || a.frame.frame_type != b.frame.frame_type ||
          a.frame.ellipsoid != b.frame.ellipsoid || a.frame.flags != b.frame.flags ||
          a.range_center_m != b.range_center_m || a.range_step_m != b.range_step_m ||
          a.bearing_step_rad != b.bearing_step_rad ||
          supplied.source_origin_m != derived.source_origin_m ||
          supplied.source_step_m != derived.source_step_m ||
          supplied.pulse_origin_m != derived.pulse_origin_m ||
          supplied.pulse_step_m != derived.pulse_step_m ||
          supplied.trajectory_error_samples != derived.trajectory_error_samples ||
          supplied.aperture_ratio != derived.aperture_ratio ||
          supplied.bearing_half_angle_rad != derived.bearing_half_angle_rad ||
          supplied.monotone != derived.monotone)
        throw std::invalid_argument("PGA setup is inconsistent with native metadata and surface");
      for (int j = 0; j < 3; ++j)
        if (a.apex_m[j] != b.apex_m[j] || a.look_direction[j] != b.look_direction[j] ||
            a.cross_direction[j] != b.cross_direction[j])
          throw std::invalid_argument("PGA directions are inconsistent with the selected model");
    }

    /**
     * @brief Bound the reference-subtracted half-path approximation for one pulse.
     * @details With h=(R-T)/2, the second directional derivative of grad(norm(z)) has norm
     * <=6*|h|^2/rho^2 by the triangle inequality. Central differencing then gives the midpoint
     * half-path gradient bound 3*|R-T|^2/(4*rho^2). Integrate from SRP to every point (distance D).
     * rho=|mid-SRP|-D-|R-T|/2 bounds all scene/baseline interpolation segments. Add 2*midpoint
     * rounding error using the norm's Lipschitz bound. No small-baseline series truncation is used.
     */
    std::optional<L> midpoint_half_path_bound(V tx, V rx, V mid, V ref, L distance) {
      L b2 = 0, r2 = 0, rounding2 = 0;
      for (int j = 0; j < 3; ++j) {
        const L b = static_cast<L>(rx[j]) - tx[j];
        b2 += b * b;
        const L exact = (static_cast<L>(rx[j]) + tx[j]) * 0.5L;
        const L dr = exact - ref[j];
        r2 += dr * dr;
        const L round = exact - mid[j];
        rounding2 += round * round;
      }
      const L rho = std::sqrt(r2) - distance - std::sqrt(b2) * 0.5L;
      if (!(rho > 0)) return std::nullopt;
      return 0.75L * b2 * distance / (rho * rho) + 2 * std::sqrt(rounding2);
    }

    curf_sar_setup_diagnostics report(const Aperture& a,
                                      const curf_sar_aperture_geometry& g,
                                      const curf_wgs84_surface& surface,
                                      const curf_uniform_pga_setup* auxiliary,
                                      const curf_sar_setup_limits& limits,
                                      bool midpoint = true) {
      curf_sar_setup_diagnostics d{};
      L max_range_error = 0, max_distance = 0, max_frequency = 0;
      const L product_radius = wgs84::radius(surface);
      L radius = product_radius;
      if (auxiliary) {
        const auto& u = *auxiliary;
        const L radial = static_cast<L>(u.grid.rows / 2) * u.grid.range_step_m;
        const L angle = u.bearing_half_angle_rad;
        // For theta beyond pi this uses the diameter, not a decreasing sine expression.
        const L evaluation_allowance = 128 * std::numeric_limits<double>::epsilon() *
                                       (norm(triple(u.grid.apex_m)) + u.grid.range_center_m +
                                        radial + norm(triple(surface.center_m)));
        const L polar_radius = evaluation_allowance + radial +
                               2 * (u.grid.range_center_m + radial) *
                                   std::sin(std::min(angle, std::numbers::pi_v<L>) / 2);
        radius = std::max(product_radius, polar_radius);
      }
      for (std::int64_t p = 0; p < a.count(); ++p) {
        max_frequency =
            std::max(max_frequency,
                     static_cast<L>(a.value(3, p)) +
                         (a.inputs().frequency_samples - 1) * static_cast<L>(a.value(4, p)));
        const auto tx = a.position(0, p), rx = a.position(1, p), mid = a.midpoint(p),
                   ref = a.position(2, p);
        L dc2 = 0;
        for (int j = 0; j < 3; ++j) {
          const L dc = static_cast<L>(surface.center_m[j]) - ref[j];
          dc2 += dc * dc;
        }
        const L distance = std::sqrt(dc2) + radius;
        max_distance = std::max(max_distance, distance);
        if (!midpoint) {
          // The sphere about the pulse SRP encloses the whole scene and the SRP-to-pixel segments.
          // Require each leg to stay outside it. The half-path change is at most distance.
          const L enclosure = upper(distance);
          const auto leg_range = [&](V sensor) {
            return std::hypot(static_cast<L>(sensor[0]) - ref[0],
                              static_cast<L>(sensor[1]) - ref[1],
                              static_cast<L>(sensor[2]) - ref[2]);
          };
          if (std::min(leg_range(tx), leg_range(rx)) <= enclosure)
            d.refusal_flags |= CURF_SAR_SETUP_DISTANCE_DOMAIN;
          continue;
        }
        const auto range_error = midpoint_half_path_bound(tx, rx, mid, ref, distance);
        if (!range_error) {
          d.refusal_flags |= CURF_SAR_SETUP_DISTANCE_DOMAIN;
          continue;
        }
        max_range_error = std::max(max_range_error, *range_error);
      }
      d.midpoint_range_bound_m = (midpoint && (d.refusal_flags & CURF_SAR_SETUP_DISTANCE_DOMAIN))
                                     ? std::numeric_limits<double>::infinity()
                                     : upper(max_range_error);
      const L wave_number = 4 * std::numbers::pi_v<L> * max_frequency / light_speed;
      d.midpoint_phase_bound_rad = std::isfinite(d.midpoint_range_bound_m)
                                       ? upper(wave_number * d.midpoint_range_bound_m)
                                       : std::numeric_limits<double>::infinity();
      d.midpoint_bin_bound =
          std::isfinite(d.midpoint_range_bound_m)
              ? upper(static_cast<L>(d.midpoint_range_bound_m) / g.sampling.range_spacing_m)
              : std::numeric_limits<double>::infinity();
      d.common_axis_phase_bound_rad =
          upper(4 * std::numbers::pi_v<L> * g.frequency_deviation_hz * max_distance / light_speed);
      d.combined_phase_bound_rad = d.common_axis_phase_bound_rad;
      if (midpoint)
        d.combined_phase_bound_rad =
            std::isfinite(d.midpoint_phase_bound_rad)
                ? upper(static_cast<L>(d.midpoint_phase_bound_rad) + d.common_axis_phase_bound_rad)
                : std::numeric_limits<double>::infinity();
      if (d.combined_phase_bound_rad > limits.approximation_phase_rad)
        d.refusal_flags |= CURF_SAR_SETUP_PHASE_EXCEEDED;
      if (auxiliary) {
        const auto& u = *auxiliary;
        d.trajectory_error_samples = u.trajectory_error_samples;
        d.aperture_ratio = u.aperture_ratio;
        d.bearing_half_angle_rad = u.bearing_half_angle_rad;
        if (d.trajectory_error_samples > limits.trajectory_samples)
          d.refusal_flags |= CURF_SAR_SETUP_TRAJECTORY_EXCEEDED;
        if (d.aperture_ratio > limits.aperture_ratio ||
            d.bearing_half_angle_rad > limits.bearing_half_angle_rad)
          d.refusal_flags |= CURF_SAR_SETUP_ANGLE_EXCEEDED;
        if (!u.monotone) d.refusal_flags |= CURF_SAR_SETUP_NONMONOTONE;
      }
      return d;
    }

    template <typename Request>
    curf_wgs84_surface product_surface(const Request* request,
                                       const curf_sar_aperture_geometry& aperture) {
      if (request->flags & ~UINT32_C(7))
        throw std::invalid_argument("Unknown SAR image override flags");
      curf_wgs84_surface surface{};
      curf_error error = CURF_ERROR_INIT;
      checked(
          curf_derive_wgs84_surface(
              request->flags & CURF_SAR_IMAGE_HAS_CENTER ? request->center_m : aperture.reference_m,
              request->flags & CURF_SAR_IMAGE_HAS_DIRECTION ? request->column_direction
                                                            : aperture.displacement_m,
              &surface,
              request->rows,
              request->columns,
              request->row_spacing_m,
              request->column_spacing_m,
              request->flags & CURF_SAR_IMAGE_HAS_HEIGHT ? &request->height_m : nullptr,
              &error),
          error);
      return surface;
    }
  }  // namespace

  void assess_affine(const DLTensor* transmit,
                     const DLTensor* receive,
                     const DLTensor* references,
                     const curf_image_grid* grid,
                     double frequency,
                     double spacing,
                     double phase_limit,
                     curf_backprojection_model model,
                     curf_backprojection_assessment* output) {
    const auto output_region = region(output);
    if (model != CURF_BACKPROJECTION_EFFECTIVE_CENTER &&
        model != CURF_BACKPROJECTION_EXPLICIT_TX_RX)
      throw std::invalid_argument("Unknown backprojection propagation model");
    if (!std::isfinite(frequency) || frequency <= 0 || !std::isfinite(spacing) || spacing <= 0 ||
        !std::isfinite(phase_limit) || phase_limit < 0)
      throw std::invalid_argument(
          "Backprojection assessment requires finite positive sampling and a nonnegative phase "
          "limit");

    curf_error error = CURF_ERROR_INIT;
    checked(curf_image_grid_validate(grid, &error), error);
    require_disjoint_metadata(output_region, region(grid));
    const DLTensor* tensors[]{transmit, receive, references};
    std::array<TensorView, 3> views{};
    for (int i = 0; i < 3; ++i) {
      const auto* tensor = tensors[i];
      views[i] = tensor_view(tensor, 2, kDLFloat, 64, true);
      if (views[i].n0 == 0 || views[i].n0 != views[0].n0 || views[i].n1 != 3)
        throw std::invalid_argument(
            "Backprojection assessment requires matching nonempty [P,3] positions");
      require_disjoint_metadata(output_region, views[i].region);
      require_disjoint_metadata(output_region, region(tensor));
      require_disjoint_metadata(output_region, metadata_region_for(std::span(tensor->shape, 2)));
      if (tensor->strides)
        require_disjoint_metadata(output_region,
                                  metadata_region_for(std::span(tensor->strides, 2)));
    }

    // A norm is convex, so its maximum over the affine grid is bounded by
    // the farthest corner. Compute the corners once, even for a large image.
    std::array<std::array<L, 3>, 4> corners{};
    for (int axis = 0; axis < 3; ++axis) {
      const L origin = grid->origin_m[axis];
      const L row = static_cast<L>(grid->rows - 1) * grid->row_step_m[axis];
      const L column = static_cast<L>(grid->columns - 1) * grid->column_step_m[axis];
      corners[0][axis] = origin;
      corners[1][axis] = origin + row;
      corners[2][axis] = origin + column;
      corners[3][axis] = origin + row + column;
    }
    L max_range_error = 0;
    for (std::int64_t pulse = 0; pulse < views[0].n0; ++pulse) {
      std::array<V, 3> positions{};
      for (int i = 0; i < 3; ++i) {
        const auto& v = views[i];
        for (int axis = 0; axis < 3; ++axis) {
          const double value = static_cast<const double*>(v.data)[pulse * v.s0 + axis * v.s1];
          if (!std::isfinite(value))
            throw std::invalid_argument("Backprojection assessment positions must be finite");
          positions[i][axis] = value;
        }
      }
      const auto& [tx, rx, ref] = positions;
      if (tx == rx || !std::isfinite(max_range_error)) continue;
      L distance2 = 0;
      for (const auto& corner : corners) {
        L norm2 = 0;
        for (int axis = 0; axis < 3; ++axis) {
          const L delta = corner[axis] - ref[axis];
          norm2 += delta * delta;
        }
        distance2 = std::max(distance2, norm2);
      }
      if (distance2 == 0) continue;
      const auto range_error =
          midpoint_half_path_bound(tx, rx, arithmetic_midpoint(tx, rx), ref, std::sqrt(distance2));
      max_range_error =
          std::max(max_range_error, range_error.value_or(std::numeric_limits<L>::infinity()));
    }

    curf_backprojection_assessment result{};
    const double infinity = std::numeric_limits<double>::infinity();
    if (std::isfinite(max_range_error)) {
      result.midpoint_range_bound_m = upper(max_range_error);
      result.midpoint_phase_bound_rad = upper(4 * std::numbers::pi_v<L> * frequency *
                                              result.midpoint_range_bound_m / light_speed);
      result.midpoint_bin_bound = upper(static_cast<L>(result.midpoint_range_bound_m) / spacing);
    } else {
      result.midpoint_range_bound_m = result.midpoint_phase_bound_rad = result.midpoint_bin_bound =
          infinity;
    }
    const bool midpoint_meets_limit = result.midpoint_phase_bound_rad <= phase_limit;
    if (model == CURF_BACKPROJECTION_EFFECTIVE_CENTER && !midpoint_meets_limit)
      result.advisory = CURF_BACKPROJECTION_ADVISORY_MIDPOINT_ACCURACY;
    if (model == CURF_BACKPROJECTION_EXPLICIT_TX_RX && midpoint_meets_limit)
      result.advisory = CURF_BACKPROJECTION_ADVISORY_EXPLICIT_TX_RX_COST;
    *output = result;
  }

  namespace {
    void validate_product_dimensions(std::int64_t rows,
                                     std::int64_t columns,
                                     double dr,
                                     double dc) {
      if (rows < 1 || columns < 1 || rows > INT64_MAX / columns / 3 || !(dr > 0) || !(dc > 0) ||
          !std::isfinite(dr) || !std::isfinite(dc))
        throw std::invalid_argument("Image dimensions/spacing are invalid");
    }
  }  // namespace

  void product_defaults(curf_sar_product_request* output,
                        std::int64_t rows,
                        std::int64_t columns,
                        double dr,
                        double dc) {
    region(output);
    validate_product_dimensions(rows, columns, dr, dc);
    curf_sar_product_request request{};
    request.rows = rows;
    request.columns = columns;
    request.row_spacing_m = dr;
    request.column_spacing_m = dc;
    request.approximation_phase_rad = CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD;
    *output = request;
  }

  void defaults(curf_sar_image_request* output,
                std::int64_t rows,
                std::int64_t columns,
                double dr,
                double dc) {
    region(output);
    validate_product_dimensions(rows, columns, dr, dc);
    curf_sar_image_request r{};
    r.rows = rows;
    r.columns = columns;
    r.row_spacing_m = dr;
    r.column_spacing_m = dc;
    r.auxiliary_rows = 128;
    r.limits = CURF_SAR_SETUP_LIMITS_INIT;
    *output = r;
  }

  void prepare(const curf_sar_aperture_inputs* inputs,
               const DLTensor* positions,
               curf_sar_aperture_geometry* output) {
    const Aperture a(inputs);
    const auto v = output_view(positions, a);
    a.disjoint({region(output), v.region}, {region(positions)});
    require_disjoint_metadata(region(output), metadata_region_for(std::span(positions->shape, 2)));
    if (positions->strides)
      require_disjoint_metadata(region(output),
                                metadata_region_for(std::span(positions->strides, 2)));
    const auto g = geometry(a);
    publish(a, v);
    *output = g;
  }

  void pga(const DLTensor* positions,
           const curf_wgs84_surface* surface,
           curf_uniform_pga_setup* output,
           double frequency,
           std::int64_t rows,
           double spacing) {
    const auto view = tensor_view(positions, 2, kDLFloat, 64, true);
    if (view.n0 < 2 || view.n0 > INT32_MAX || view.n1 != 3)
      throw std::invalid_argument("PGA positions must be float64 host [P,3], 2<=P<=INT_MAX");
    for (auto input : {view.region,
                       region(positions),
                       region(surface),
                       metadata_region_for(std::span(positions->shape, 2))})
      require_disjoint_metadata(region(output), input);
    if (positions->strides)
      require_disjoint_metadata(region(output),
                                metadata_region_for(std::span(positions->strides, 2)));
    const auto point = [&](std::int64_t p) {
      V v{};
      for (int j = 0; j < 3; ++j) {
        v[j] = static_cast<const double*>(view.data)[p * view.s0 + j * view.s1];
        if (!std::isfinite(v[j])) throw std::invalid_argument("PGA positions must be finite");
      }
      return v;
    };
    for (std::int64_t p = 0; p < view.n0; ++p) point(p);
    const auto u = uniform(point, view.n0, frequency, *surface, rows, spacing);
    *output = u;
  }

  void assess(const curf_sar_aperture_inputs* inputs,
              const curf_wgs84_surface* surface,
              const curf_uniform_pga_setup* autofocus,
              curf_sar_setup_diagnostics* output,
              const curf_sar_setup_limits* limits) {
    const Aperture a(inputs);
    a.disjoint({region(output)}, {region(surface), region(autofocus), region(limits)});
    validate_limits(limits);
    const auto u = uniform(a, *surface, autofocus->grid.rows, autofocus->grid.range_step_m);
    same_setup(*autofocus, u);
    *output = report(a, geometry(a), *surface, &u, *limits);
  }

  void derive_product(const curf_sar_aperture_inputs* inputs,
                      const DLTensor* positions,
                      curf_sar_product_setup* output,
                      curf_sar_setup_diagnostics* diagnostics,
                      const curf_sar_product_request* request,
                      curf_backprojection_model model) {
    const Aperture aperture(inputs);
    const bool midpoint = model == CURF_BACKPROJECTION_EFFECTIVE_CENTER;
    if (!midpoint && model != CURF_BACKPROJECTION_EXPLICIT_TX_RX)
      throw std::invalid_argument("Unknown backprojection propagation model");
    if (!midpoint && positions)
      throw std::invalid_argument("Effective positions only apply to midpoint product setup");
    TensorView view{};
    if (positions) {
      view = output_view(positions, aperture);
      aperture.disjoint({region(output), region(diagnostics), view.region},
                        {region(request), region(positions)});
      for (auto out : {region(output), region(diagnostics)}) {
        require_disjoint_metadata(out, metadata_region_for(std::span(positions->shape, 2)));
        if (positions->strides)
          require_disjoint_metadata(out, metadata_region_for(std::span(positions->strides, 2)));
      }
    } else {
      aperture.disjoint({region(output), region(diagnostics)}, {region(request)});
    }
    curf_sar_setup_limits limits = CURF_SAR_SETUP_LIMITS_INIT;
    limits.approximation_phase_rad = request->approximation_phase_rad;
    validate_limits(&limits);
    const auto geometry_value = geometry(aperture);
    const auto surface = product_surface(request, geometry_value);
    const auto assessment = report(aperture, geometry_value, surface, nullptr, limits, midpoint);
    *diagnostics = assessment;
    if (assessment.refusal_flags) {
      const std::string message =
          "Unsupported SAR product setup: common-axis phase bound=" +
          std::to_string(assessment.common_axis_phase_bound_rad) +
          " rad, combined phase bound=" + std::to_string(assessment.combined_phase_bound_rad) +
          " rad, refusal_flags=" + std::to_string(assessment.refusal_flags);
      unsupported(message.c_str());
    }
    if (positions) publish(aperture, view);
    *output = {surface, geometry_value.sampling, assessment};
  }

  void derive(const curf_sar_aperture_inputs* inputs,
              const DLTensor* positions,
              curf_sar_image_setup* output,
              curf_sar_setup_diagnostics* diagnostics,
              const curf_sar_image_request* request) {
    const Aperture a(inputs);
    const auto v = output_view(positions, a);
    a.disjoint({region(output), region(diagnostics), v.region},
               {region(request), region(positions)});
    for (auto out : {region(output), region(diagnostics)}) {
      require_disjoint_metadata(out, metadata_region_for(std::span(positions->shape, 2)));
      if (positions->strides)
        require_disjoint_metadata(out, metadata_region_for(std::span(positions->strides, 2)));
    }
    validate_limits(&request->limits);
    curf_sar_image_setup result{};
    result.aperture = geometry(a);
    result.surface = product_surface(request, result.aperture);
    const double radial =
        request->auxiliary_range_spacing_m == 0
            ? std::max(result.aperture.sampling.range_spacing_m,
                       std::min(request->row_spacing_m, request->column_spacing_m))
            : request->auxiliary_range_spacing_m;
    result.autofocus = uniform(a, result.surface, request->auxiliary_rows, radial);
    result.diagnostics =
        report(a, result.aperture, result.surface, &result.autofocus, request->limits);
    if (result.diagnostics.refusal_flags) {
      curf_error diagnostic = CURF_ERROR_INIT;
      const std::string message =
          "Unsupported SAR setup: combined phase bound=" +
          std::to_string(result.diagnostics.combined_phase_bound_rad) +
          " rad; trajectory departure=" +
          std::to_string(result.diagnostics.trajectory_error_samples) +
          " samples; refusal_flags=" + std::to_string(result.diagnostics.refusal_flags);
      write_error(&diagnostic, CURF_ERROR_DOMAIN_NONE, 0, {}, message);
      *diagnostics = result.diagnostics;
      throw Error(CURF_ERROR_NOT_SUPPORTED, diagnostic);
    }
    publish(a, v);
    *diagnostics = result.diagnostics;
    *output = result;
  }
}  // namespace curf::detail::sar_setup
