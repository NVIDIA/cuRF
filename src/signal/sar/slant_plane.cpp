// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "signal/sar/slant/slant_plane.hpp"

#include <algorithm>
#include <memory>
#include <utility>

#include "common/processing/c_api_guard.hpp"
#include "curf/signal/sar_slant_plane.h"

namespace {
  namespace sar = curf::signal;
  namespace geo = curf::signal::projection_detail;
  using curf::Vec3;

  template <typename T>
  T& required(T* value) {
    if (!value) throw std::invalid_argument("Missing slant-plane argument");
    return *value;
  }

  curf_sar_slant_plane_spectrum spectrum(const sar::SarAxisSpectrum& source) {
    return {source.center, source.lower, source.upper, source.impulse_response_width_m};
  }

  struct Projection {
    curf::coordinates::ImageGrid grid;
    Vec3 scp;
    sar::MonostaticProjection model;

    explicit Projection(const curf_sar_slant_plane_geometry& geometry)
        : grid(geometry.ecef_grid),
          scp(geo::vec(grid.position(grid.rows() / 2, grid.columns() / 2))),
          model(make_projection(geometry)) {
      if (grid.c_record().frame.frame_type != CURF_COORDINATE_FRAME_ECEF)
        throw std::invalid_argument("Slant-plane projection requires an ECEF grid");
    }

    static sar::MonostaticProjection make_projection(const curf_sar_slant_plane_geometry& g) {
      if (!std::isfinite(g.center_time_s))
        throw std::invalid_argument("Nonfinite slant-plane center time");
      const sar::SarTrajectory arp = sar::published_trajectory(g.arp);
      return {arp.evaluate(g.center_time_s), arp.evaluate(g.center_time_s, 1)};
    }
  };
}  // namespace

struct curf_sar_slant_plane_setup {
  sar::ResolvedSlantPlane value;
};

extern "C" curf_status curf_sar_slant_plane_request_default(curf_sar_slant_plane_request* out,
                                                            curf_error* error) {
  return curf::detail::guard_call("curf_sar_slant_plane_request_default", error, [&] {
    auto& request = required(out);
    request = {};
    request.model = CURF_BACKPROJECTION_EFFECTIVE_CENTER;
    request.approximation_phase_rad = CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD;
    request.projection_limit_pixels = 0.1;
  });
}

extern "C" curf_status curf_sar_slant_plane_resolve(const curf_sar_aperture_inputs* inputs,
                                                    const curf_sar_spotlight_support* support,
                                                    const curf_sar_slant_plane_request* request,
                                                    curf_sar_slant_plane_setup** out,
                                                    curf_error* error) {
  return curf::detail::guard_call("curf_sar_slant_plane_resolve", error, [&] {
    const auto& a = required(inputs);
    const auto& s = required(support);
    const auto& r = required(request);
    required(out);
    const sar::SarApertureInputs native{a.transmit_position_m,
                                        a.receive_position_m,
                                        a.reference_position_m,
                                        a.frequency_origin_hz,
                                        a.frequency_step_hz,
                                        a.frequency_samples,
                                        a.fft_length};
    const sar::SlantPlaneRequest selection{{r.reference_m[0], r.reference_m[1], r.reference_m[2]},
                                           r.rows,
                                           r.columns,
                                           r.row_spacing_m,
                                           r.column_spacing_m,
                                           static_cast<sar::BackprojectionModel>(r.model),
                                           r.approximation_phase_rad,
                                           r.projection_limit_pixels};
    *out = new curf_sar_slant_plane_setup{sar::resolve_slant_plane_internal(native, s, selection)};
  });
}

extern "C" curf_status curf_sar_slant_plane_get(const curf_sar_slant_plane_setup* setup,
                                                curf_sar_slant_plane_view* out,
                                                curf_error* error) {
  return curf::detail::guard_call("curf_sar_slant_plane_get", error, [&] {
    const auto& value = required(setup).value;
    const auto& g = value.product;
    curf_sar_slant_plane_view result{};
    result.product.ecef_grid = g.ecef_grid.c_record();
    result.product.arp.order = g.trajectory.order;
    for (int i = 0; i <= g.trajectory.order; ++i) {
      const auto c = geo::array(g.trajectory.coefficients[i]);
      std::copy(c.begin(), c.end(), result.product.arp.coefficients[i]);
    }
    result.product.row = spectrum(g.row);
    result.product.column = spectrum(g.column);
    result.product.reference_height_m = g.reference_height_m;
    result.product.center_time_s = g.center_time_s;
    result.product.processed_start_s = g.processed_start_s;
    result.product.processed_end_s = g.processed_end_s;
    result.product.processed_min_hz = g.processed_min_hz;
    result.product.processed_max_hz = g.processed_max_hz;
    result.formation_grid = value.formation_grid.c_record();
    result.sampling = value.sampling;
    result.pulses = static_cast<std::int64_t>(value.valid_fx.size() / 2);
    result.tx_or_center_m = value.tx_or_center_m.data();
    result.receive_m = value.receive_m.empty() ? nullptr : value.receive_m.data();
    result.references_m = value.references_m.data();
    result.valid_fx = value.valid_fx.data();
    const auto carrier = g.carrier_cycles_per_sample();
    std::copy(carrier.begin(), carrier.end(), result.carrier_cycles_per_sample);
    result.common_axis_phase_bound_rad = value.common_axis_phase_bound_rad;
    result.midpoint_phase_bound_rad = value.assessment.midpoint_phase_bound_rad;
    result.midpoint_bin_bound = value.assessment.midpoint_bin_bound;
    result.advisory = value.assessment.advisory;
    result.max_position_residual_m = g.trajectory.max_position_residual_m;
    result.max_velocity_residual_mps = value.max_velocity_residual_mps;
    result.sampled_projection_error_pixels = value.sampled_projection_error_pixels;
    required(out) = result;
  });
}

extern "C" void curf_sar_slant_plane_destroy(curf_sar_slant_plane_setup** setup) {
  if (setup) delete std::exchange(*setup, nullptr);
}

extern "C" curf_status curf_sar_slant_plane_to_image(const curf_sar_slant_plane_geometry* geometry,
                                                     const double point[3],
                                                     double pixel[2],
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_sar_slant_plane_to_image", error, [&] {
    required(point);
    required(pixel);
    const Projection p(required(geometry));
    const auto result = p.model.to_image({point[0], point[1], point[2]}, p.grid, p.scp);
    std::copy(result.begin(), result.end(), pixel);
  });
}

extern "C" curf_status curf_sar_slant_plane_to_height(const curf_sar_slant_plane_geometry* geometry,
                                                      const double pixel[2],
                                                      double height,
                                                      double point[3],
                                                      curf_error* error) {
  return curf::detail::guard_call("curf_sar_slant_plane_to_height", error, [&] {
    required(point);
    required(pixel);
    const Projection p(required(geometry));
    const Vec3 position =
        geo::add(geo::vec(p.grid.origin_m()),
                 geo::add(geo::scale(geo::vec(p.grid.row_step_m()), pixel[0]),
                          geo::scale(geo::vec(p.grid.column_step_m()), pixel[1])));
    const auto result = p.model.to_height(position, p.scp, height);
    std::copy(result.begin(), result.end(), point);
  });
}
