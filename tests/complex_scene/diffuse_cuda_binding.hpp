// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CUDA batch evaluation of the diffuse backscatter law (po/diffuse_math.hpp): one
 *        sigma0 and one f_s(k_i, -k_i) per case. The carrier kernel uses the same
 *        functions; this entry point evaluates them on the device for a list of cases.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <curf/core/status.hpp>
#include <vector>

#include "po/diffuse_math.hpp"

namespace curf::complex_scene {

  struct DiffuseBackscatterCase {
    DiffuseSurface diffuse;
    PoSurface reflector;  // the face's surface, for |Gamma|^2
    Polarization polarization;
    double cosine;  // cos(theta_i)
  };

  // On the current CUDA device: reflectivity |reflection_factor|^2, sigma0
  // (diffuse_sigma0) and pattern (backscatter_pattern) per case, in case order.
  Status diffuse_backscatter_cuda(const std::vector<DiffuseBackscatterCase>& cases,
                                  std::vector<double>& reflectivity,
                                  std::vector<double>& sigma0,
                                  std::vector<double>& pattern,
                                  cudaStream_t stream = nullptr);

}  // namespace curf::complex_scene
