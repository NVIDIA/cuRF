// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_SAR_SETUP_SETUP_HPP_
#define CURF_SRC_DETAIL_SAR_SETUP_SETUP_HPP_
#include <cstdint>

#include "curf/signal/sar_setup.h"

namespace curf::detail::sar_setup {
  /** @brief Independent host components; validation and publication are transactional. */
  void prepare(const curf_sar_aperture_inputs*, const DLTensor*, curf_sar_aperture_geometry*);
  void pga(const DLTensor*,
           const curf_wgs84_surface*,
           curf_uniform_pga_setup*,
           double,
           int64_t,
           double);
  void assess(const curf_sar_aperture_inputs*,
              const curf_wgs84_surface*,
              const curf_uniform_pga_setup*,
              curf_sar_setup_diagnostics*,
              const curf_sar_setup_limits*);
  void product_defaults(curf_sar_product_request*, std::int64_t, std::int64_t, double, double);
  void derive_product(const curf_sar_aperture_inputs*,
                      const DLTensor*,
                      curf_sar_product_setup*,
                      curf_sar_setup_diagnostics*,
                      const curf_sar_product_request*,
                      curf_backprojection_model);
  void derive(const curf_sar_aperture_inputs*,
              const DLTensor*,
              curf_sar_image_setup*,
              curf_sar_setup_diagnostics*,
              const curf_sar_image_request*);
  void defaults(curf_sar_image_request*, int64_t, int64_t, double, double);
  void assess_affine(const DLTensor*,
                     const DLTensor*,
                     const DLTensor*,
                     const curf_image_grid*,
                     double,
                     double,
                     double,
                     curf_backprojection_model,
                     curf_backprojection_assessment*);
}  // namespace curf::detail::sar_setup
#endif  // CURF_SRC_DETAIL_SAR_SETUP_SETUP_HPP_
