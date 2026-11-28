// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "tests/processing/backprojection_c_driver.h"

curf_status backprojection_c_driver(const DLTensor* profiles,
                                    const DLTensor* positions,
                                    const DLTensor* references,
                                    const DLTensor* weights,
                                    const curf_image_grid* grid,
                                    const DLTensor* image,
                                    double spacing,
                                    double origin,
                                    double frequency,
                                    curf_backprojection_backend backend,
                                    cudaStream_t stream,
                                    curf_error* error) {
  return curf_backproject(profiles,
                          positions,
                          references,
                          weights,
                          grid,
                          image,
                          spacing,
                          origin,
                          frequency,
                          backend,
                          stream,
                          error);
}
