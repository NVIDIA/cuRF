// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FP64 host reference of one tile field (the fields of evolution/tile_fields.hpp) and
 * the spectral multiplier of each field.
 */
#pragma once

#include <complex>
#include <curf/core/status.hpp>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "evolution/bin_wavenumber.hpp"
#include "evolution/tile_fields.hpp"
#include "spectrum/sea_inputs.hpp"

namespace curf::ocean_surface {

  // The field's spectrum at one bin from h = h+ + h- and h+ - h- (the multipliers listed at
  // TileField); zero at k = 0.
  std::complex<double> field_spectrum(TileField field,
                                      const BinWavenumber& bin,
                                      std::complex<double> sum,
                                      std::complex<double> difference);

  // One field of one tile at absolute time t_s (seconds since epoch_gps_ns), FP64: the
  // multiplier on each bin, then the unscaled 2D inverse DFT (curf::internal::fft_2d).
  // h0 is treated as zero at k = 0 and on the Nyquist row and column, as in TileEvaluator.
  // invalid_argument for a bad tile, h0 of the wrong size, a nonfinite t_s or an unknown
  // field. out is resized to N*N, [jy][ix].
  Status evaluate_tile_host(const SeaParameters& parameters,
                            const TileBand& tile,
                            const std::vector<std::complex<double>>& h0,
                            double t_s,
                            TileField field,
                            std::vector<double>& out);

}  // namespace curf::ocean_surface
