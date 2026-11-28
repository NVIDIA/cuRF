// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/sar_setup.h"

#include "common/processing/c_api_guard.hpp"
#include "signal/sar/setup/setup.hpp"

extern "C" curf_status curf_sar_image_request_default(curf_sar_image_request* output,
                                                      int64_t rows,
                                                      int64_t columns,
                                                      double dr,
                                                      double dc,
                                                      curf_error* error) {
  return curf::detail::guard_call("curf_sar_image_request_default", error, [=] {
    curf::detail::sar_setup::defaults(output, rows, columns, dr, dc);
  });
}

extern "C" curf_status curf_assess_affine_backprojection(const DLTensor* tx,
                                                         const DLTensor* rx,
                                                         const DLTensor* references,
                                                         const curf_image_grid* grid,
                                                         double frequency,
                                                         double spacing,
                                                         double phase_limit,
                                                         curf_backprojection_model model,
                                                         curf_backprojection_assessment* output,
                                                         curf_error* error) {
  return curf::detail::guard_call("curf_assess_affine_backprojection", error, [=] {
    curf::detail::sar_setup::assess_affine(tx,
                                           rx,
                                           references,
                                           grid,
                                           frequency,
                                           spacing,
                                           phase_limit,
                                           model,
                                           output);
  });
}

extern "C" curf_status curf_prepare_midpoint_sar_aperture(const curf_sar_aperture_inputs* inputs,
                                                          const DLTensor* positions,
                                                          curf_sar_aperture_geometry* output,
                                                          curf_error* error) {
  return curf::detail::guard_call("curf_prepare_midpoint_sar_aperture", error, [=] {
    curf::detail::sar_setup::prepare(inputs, positions, output);
  });
}

extern "C" curf_status curf_derive_uniform_pga_setup(const DLTensor* positions,
                                                     const curf_wgs84_surface* surface,
                                                     curf_uniform_pga_setup* output,
                                                     double frequency,
                                                     int64_t rows,
                                                     double spacing,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_derive_uniform_pga_setup", error, [=] {
    curf::detail::sar_setup::pga(positions, surface, output, frequency, rows, spacing);
  });
}

extern "C" curf_status curf_assess_sar_setup(const curf_sar_aperture_inputs* inputs,
                                             const curf_wgs84_surface* surface,
                                             const curf_uniform_pga_setup* autofocus,
                                             curf_sar_setup_diagnostics* output,
                                             const curf_sar_setup_limits* limits,
                                             curf_error* error) {
  return curf::detail::guard_call("curf_assess_sar_setup", error, [=] {
    curf::detail::sar_setup::assess(inputs, surface, autofocus, output, limits);
  });
}

extern "C" curf_status curf_derive_sar_image_setup(const curf_sar_aperture_inputs* inputs,
                                                   const DLTensor* positions,
                                                   curf_sar_image_setup* output,
                                                   curf_sar_setup_diagnostics* diagnostics,
                                                   const curf_sar_image_request* request,
                                                   curf_error* error) {
  return curf::detail::guard_call("curf_derive_sar_image_setup", error, [=] {
    curf::detail::sar_setup::derive(inputs, positions, output, diagnostics, request);
  });
}

extern "C" curf_status curf_sar_product_request_default(curf_sar_product_request* output,
                                                        std::int64_t rows,
                                                        std::int64_t columns,
                                                        double row_spacing_m,
                                                        double column_spacing_m,
                                                        curf_error* error) {
  return curf::detail::guard_call("curf_sar_product_request_default", error, [=] {
    curf::detail::sar_setup::product_defaults(output,
                                              rows,
                                              columns,
                                              row_spacing_m,
                                              column_spacing_m);
  });
}

extern "C" curf_status curf_derive_sar_product_setup(const curf_sar_aperture_inputs* inputs,
                                                     const DLTensor* effective_positions,
                                                     curf_sar_product_setup* output,
                                                     curf_sar_setup_diagnostics* diagnostics,
                                                     const curf_sar_product_request* request,
                                                     curf_backprojection_model model,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_derive_sar_product_setup", error, [=] {
    curf::detail::sar_setup::derive_product(inputs,
                                            effective_positions,
                                            output,
                                            diagnostics,
                                            request,
                                            model);
  });
}
