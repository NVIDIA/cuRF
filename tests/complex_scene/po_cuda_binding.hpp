// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The one place the CUDA-vs-host PO check touches the CUDA batch API
// (po/triangle_po_cuda.hpp). The check itself only needs one amplitude per
// (triangle, request) case.

#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <complex>
#include <vector>

#include "mesh/materials.hpp"
#include "po/triangle_po.hpp"

namespace complex_scene_test {

  struct PoTriangleCase {
    std::array<curf::complex_scene::Vec3, 3> vertices_m;
    curf::complex_scene::PoRequest request;
  };

  // Evaluates triangle_po_amplitude for every case with the CUDA path on the current
  // device and the given stream, all cases with the same material. amplitudes[i]
  // belongs to cases[i].
  curf::Status evaluate_triangle_po_cuda(const std::vector<PoTriangleCase>& cases,
                                         const curf::complex_scene::Material& material,
                                         std::vector<std::complex<double>>& amplitudes,
                                         cudaStream_t stream = nullptr);

}  // namespace complex_scene_test
