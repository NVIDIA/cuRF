// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Test reference: a host triangle PO. Production PO runs only on the GPU
 *        (po/triangle_po_cuda.hpp); the tests compare it with these functions.
 */
#pragma once

#include <complex>
#include <curf/core/status.hpp>
#include <vector>

#include "mesh/geometry.hpp"
#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "po/triangle_po.hpp"
#include "trace/tracer.hpp"

namespace curf::complex_scene::reference {

  // Monostatic PO amplitude of the triangle (a, b, c), wound counter-clockwise about its
  // lit normal. It is the Gordon closed form of
  //   S = sqrt(4 pi) / lambda * (n.s) * Gamma * int_A exp(+j 2k s.(x - centroid)) dA
  // with s the unit vector from the centroid toward the radar, times
  // exp(+j 2k (|radar - r0| - |radar - centroid|)), which carries the centroid to r0
  // (exp(+j 2k s.d) in the far field). Gamma is +1 for PEC and the normalized Fresnel
  // coefficient otherwise (po/triangle_po_math.hpp). Returns 0 when the triangle faces
  // away (n.s <= 0) or is degenerate, and NaN when validate_po_material rejects the
  // material. There is no visibility test.
  std::complex<double> triangle_po_amplitude(const Vec3& a_m,
                                             const Vec3& b_m,
                                             const Vec3& c_m,
                                             const Material& material,
                                             const PoRequest& request);

  // Coherent sum of triangle_po_amplitude over the mesh. A triangle counts only when it
  // faces the radar and its centroid is visible from the radar, which is traced with
  // OptiX on the current CUDA device. materials is indexed by mesh.material_ids.
  // Builds a tracer for this one request; use mesh_po_amplitudes_host to reuse one GAS.
  // Returns invalid_argument for a non-positive frequency, a vertex index or material id
  // out of range, a material_ids size that differs from the triangle count, or a
  // material that validate_po_material rejects; tracer errors are passed on.
  Status mesh_po_amplitude_host(const TriangleMesh& mesh,
                                const std::vector<Material>& materials,
                                const PoRequest& request,
                                std::complex<double>& amplitude);

  // mesh_po_amplitude_host for many requests (for example one per TX row) against one
  // GAS: tracer must already be built from mesh, and is only traced here. All shadow
  // rays go to the tracer in one occluded call. amplitudes[i] belongs to requests[i].
  // Returns the errors above, and invalid_argument when the tracer's triangle count
  // differs from the mesh.
  Status mesh_po_amplitudes_host(const TriangleMesh& mesh,
                                 const std::vector<Material>& materials,
                                 const std::vector<PoRequest>& requests,
                                 Tracer& tracer,
                                 std::vector<std::complex<double>>& amplitudes);

}  // namespace curf::complex_scene::reference
