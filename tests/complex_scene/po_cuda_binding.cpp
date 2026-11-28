// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Binding of the CUDA-vs-host PO check to the CUDA batch API
// (po/triangle_po_cuda.hpp): each case is packed on the host and evaluated in one
// synchronous call on the caller's stream.

#include "po_cuda_binding.hpp"

#include "po/triangle_po_cuda.hpp"

namespace complex_scene_test {

  curf::Status evaluate_triangle_po_cuda(const std::vector<PoTriangleCase>& cases,
                                         const curf::complex_scene::Material& material,
                                         std::vector<std::complex<double>>& amplitudes,
                                         cudaStream_t stream) {
    std::vector<curf::complex_scene::TrianglePoCase> packed;
    packed.reserve(cases.size());
    for (const PoTriangleCase& entry : cases) {
      packed.push_back(curf::complex_scene::make_triangle_po_case(entry.vertices_m[0],
                                                                  entry.vertices_m[1],
                                                                  entry.vertices_m[2],
                                                                  material,
                                                                  entry.request,
                                                                  false));
    }
    return curf::complex_scene::triangle_po_amplitudes_cuda(packed, amplitudes, stream);
  }

}  // namespace complex_scene_test
