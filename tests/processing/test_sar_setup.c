// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "curf/abi.h"
#include "curf/contract.h"
#include "curf/signal/sar_setup.h"
#include "curf/signal/sar_slant_plane.h"

/** @brief Strict C11 consumer: compose the public host APIs with caller-owned storage. */
int main(void) {
  enum { P = 128 };

  double tx[P * 3], rx[P * 3], reference[P * 3], origin[P], step[P], positions[P * 3];
  int64_t shape[2] = {P, 3}, strides[2] = {3, 1}, vector_stride = 1;
  DLTensor views[6] = {0};
  void* payloads[6] = {tx, rx, reference, origin, step, positions};
  curf_sar_image_request request;
  curf_sar_image_setup setup;
  curf_sar_setup_diagnostics diagnostics;
  curf_error error = CURF_ERROR_INIT;
  int i;
  if (strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) != 0) return 1;
  for (i = 0; i < P; ++i) {
    tx[3 * i] = rx[3 * i] = 6978137.;
    tx[3 * i + 1] = (i - 63) * 2. - 20.;
    rx[3 * i + 1] = (i - 63) * 2. + 20.;
    tx[3 * i + 2] = rx[3 * i + 2] = 800000.;
    reference[3 * i] = 6378137.;
    reference[3 * i + 1] = reference[3 * i + 2] = 0.;
    origin[i] = 9.6e9;
    step[i] = 1e5;
  }
  for (i = 0; i < 6; ++i) {
    views[i].data = payloads[i];
    views[i].device = (DLDevice){kDLCPU, 0};
    views[i].ndim = (i == 3 || i == 4) ? 1 : 2;
    views[i].dtype = (DLDataType){kDLFloat, 64, 1};
    views[i].shape = shape;
    views[i].strides = views[i].ndim == 1 ? &vector_stride : strides;
  }
  const curf_sar_aperture_inputs inputs =
      {&views[0], &views[1], &views[2], &views[3], &views[4], 64, 65};
  if (curf_sar_image_request_default(&request, 33, 39, 16, 16, &error) != CURF_SUCCESS ||
      curf_derive_sar_image_setup(&inputs, &views[5], &setup, &diagnostics, &request, &error) !=
          CURF_SUCCESS) {
    fprintf(stderr, "%s\n", error.message);
    return 1;
  }
  if (diagnostics.refusal_flags != 0 || positions[0] != 6978137. || setup.surface.rows != 33 ||
      setup.autofocus.grid.columns != P || !(diagnostics.midpoint_phase_bound_rad > 0) ||
      !isfinite(setup.surface.height_m))
    return 1;
  curf_sar_product_request product_request;
  curf_sar_product_setup product, two_leg;
  if (curf_sar_product_request_default(&product_request, 33, 39, 16, 16, &error) != CURF_SUCCESS ||
      product_request.approximation_phase_rad != CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD ||
      curf_derive_sar_product_setup(&inputs,
                                    &views[5],
                                    &product,
                                    &diagnostics,
                                    &product_request,
                                    CURF_BACKPROJECTION_EFFECTIVE_CENTER,
                                    &error) != CURF_SUCCESS ||
      diagnostics.trajectory_error_samples != 0 || diagnostics.midpoint_phase_bound_rad <= 0 ||
      curf_derive_sar_product_setup(&inputs,
                                    NULL,
                                    &two_leg,
                                    &diagnostics,
                                    &product_request,
                                    CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                    &error) != CURF_SUCCESS ||
      two_leg.surface.rows != 33 || two_leg.surface.columns != 39 ||
      two_leg.surface.height_m != product.surface.height_m ||
      two_leg.sampling.range_origin_m != product.sampling.range_origin_m)
    return 1;

  step[1] += 1;
  if (curf_derive_sar_product_setup(&inputs,
                                    NULL,
                                    &two_leg,
                                    &diagnostics,
                                    &product_request,
                                    CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                    &error) != CURF_SUCCESS ||
      two_leg.diagnostics.common_axis_phase_bound_rad <= 0)
    return 1;
  product_request.approximation_phase_rad = 0;
  two_leg.surface.rows = -1;
  if (curf_derive_sar_product_setup(&inputs,
                                    NULL,
                                    &two_leg,
                                    &diagnostics,
                                    &product_request,
                                    CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                    &error) != CURF_ERROR_NOT_SUPPORTED ||
      diagnostics.refusal_flags != CURF_SAR_SETUP_PHASE_EXCEEDED ||
      diagnostics.combined_phase_bound_rad != diagnostics.common_axis_phase_bound_rad ||
      two_leg.surface.rows != -1)
    return 1;
  {
    double t[P * 2 + 1], receive_time[P], low[P], high[P], velocity[P * 4 + 1];
    for (i = 0; i < P; ++i) {
      const double offset = ((double)i / (P - 1) - .5) * .5;
      t[2 * i + 1] = 100 + offset;
      receive_time[i] = t[2 * i + 1] + .004;
      tx[3 * i] = rx[3 * i] = 6384137 + 32 * offset * offset;
      tx[3 * i + 1] = rx[3 * i + 1] = 160 * offset;
      tx[3 * i + 2] = rx[3 * i + 2] = 8000;
      reference[3 * i] = 6378137;
      reference[3 * i + 1] = reference[3 * i + 2] = 0;
      origin[i] = 9.5e9;
      step[i] = 2e6;
      low[i] = origin[i] + step[i];
      high[i] = origin[i] + 6 * step[i];
      velocity[4 * i + 1] = 64 * offset;
      velocity[4 * i + 2] = 160;
      velocity[4 * i + 3] = 0;
    }
    int64_t support_shape[] = {P, 3}, time_stride[] = {2}, velocity_strides[] = {4, 1};
    const DLTensor times =
        {t, {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, support_shape, time_stride, sizeof(double)};
    const DLTensor rx_times =
        {receive_time, {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, support_shape, NULL, 0};
    const DLTensor lower = {low, {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, support_shape, NULL, 0};
    const DLTensor upper = {high, {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, support_shape, NULL, 0};
    const DLTensor velocities = {velocity,
                                 {kDLCPU, 0},
                                 2,
                                 {kDLFloat, 64, 1},
                                 support_shape,
                                 velocity_strides,
                                 sizeof(double)};
    const curf_sar_spotlight_support support =
        {&times, &rx_times, &lower, &upper, &velocities, &velocities};
    curf_sar_slant_plane_request formation;
    if (curf_sar_slant_plane_request_default(&formation, &error) != CURF_SUCCESS ||
        formation.model != CURF_BACKPROJECTION_EFFECTIVE_CENTER ||
        formation.approximation_phase_rad != CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD ||
        formation.projection_limit_pixels != .1)
      return 1;
    formation.reference_m[0] = 6378137;
    formation.rows = 31;
    formation.columns = 37;
    formation.row_spacing_m = .8;
    formation.column_spacing_m = 1;
    curf_sar_slant_plane_setup* slant = NULL;
    curf_sar_slant_plane_view view;
    double pixel[2], point[3];
    if (curf_sar_slant_plane_resolve(&inputs, &support, &formation, &slant, &error) !=
            CURF_SUCCESS ||
        curf_sar_slant_plane_get(slant, &view, &error) != CURF_SUCCESS ||
        view.product.arp.order != 2 || view.pulses != P || view.receive_m ||
        view.valid_fx[0] != 1 || view.valid_fx[1] != 7 ||
        curf_sar_slant_plane_to_image(&view.product, formation.reference_m, pixel, &error) !=
            CURF_SUCCESS ||
        fabs(pixel[0] - 15) > 1e-5 || fabs(pixel[1] - 18) > 1e-5 ||
        curf_sar_slant_plane_to_height(&view.product, pixel, 0, point, &error) != CURF_SUCCESS ||
        fabs(point[0] - 6378137) > 1e-5) {
      fprintf(stderr, "Slant-plane setup/projection: %s\n", error.message);
      curf_sar_slant_plane_destroy(&slant);
      return 1;
    }
    curf_sar_slant_plane_destroy(&slant);
    if (slant) return 1;
    for (i = 0; i < P; ++i) {
      tx[3 * i + 1] -= 0.01;
      rx[3 * i + 1] += 0.01;
    }
    curf_sar_slant_plane_request explicit_model = formation;
    explicit_model.model = CURF_BACKPROJECTION_EXPLICIT_TX_RX;
    if (curf_sar_slant_plane_resolve(&inputs, &support, &explicit_model, &slant, &error) !=
            CURF_SUCCESS ||
        curf_sar_slant_plane_get(slant, &view, &error) != CURF_SUCCESS ||
        view.advisory != CURF_BACKPROJECTION_ADVISORY_EXPLICIT_TX_RX_COST ||
        !(view.midpoint_bin_bound > 0)) {
      fprintf(stderr, "Slant-plane advisory: %s\n", error.message);
      curf_sar_slant_plane_destroy(&slant);
      return 1;
    }
    curf_sar_slant_plane_destroy(&slant);
    velocity[4 * (P - 1) + 2] = NAN;
    if (curf_sar_slant_plane_resolve(&inputs, &support, &formation, &slant, &error) !=
            CURF_ERROR_INVALID_ARGUMENT ||
        slant || !strstr(error.message, "Nonfinite aperture trajectory velocity")) {
      fprintf(stderr, "Slant-plane velocity validation: %s\n", error.message);
      curf_sar_slant_plane_destroy(&slant);
      return 1;
    }
  }
  return 0;
}
