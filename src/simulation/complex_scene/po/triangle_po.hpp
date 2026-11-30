// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Single-bounce physical optics (PO) of flat triangles: the request type and the
 *        host setup (shadow-ray lift, material check).
 *
 * Amplitudes S are in sqrt(m^2) with sigma = |S|^2, referenced to a phase point r0:
 * a point carrier at r0 with coefficient S reproduces the scatterer's return. The
 * convention is in docs/explanation/simulation/physics/complex-scene-scattering.md. The PO runs
 * only on the GPU (po/triangle_po_cuda.hpp, po/triangle_po_math.hpp); the validated host form used
 * by the tests is in tests/complex_scene/reference/po_host_reference.hpp.
 */
#pragma once

#include <complex>
#include <cstdint>
#include <curf/core/status.hpp>
#include <vector>

#include "mesh/geometry.hpp"
#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "trace/tracer.hpp"

namespace curf::complex_scene {

  enum class Polarization : std::uint8_t { hh, vv };

  struct PoRequest {
    Vec3 radar_m;      // monostatic radar position
    Vec3 reference_m;  // r0, the phase reference
    double frequency_hz;
    Polarization polarization;
    // The unit scene vertical in the mesh frame. H is horizontal with respect to it
    // (h = up x d / |up x d| for the direction d toward the radar), as in SBR.
    Vec3 up_direction = {0.0, 0.0, 1.0};
  };

  // Lift (m) of a shadow-ray origin above its triangle's centroid, along the normal:
  // max(1e-5 of the mesh's bounding-box diagonal, 64 float ulps of its largest
  // coordinate relative to the bounding-box center, the Tracer's GAS frame), so the ray
  // clears its own triangle in the float GAS. 0 for an empty mesh. The PO tile kernels
  // and the SBR leg rays use it, and callers building their own shadow rays must too.
  double shadow_ray_offset_m(const TriangleMesh& mesh);

  // invalid_argument unless the material is PEC or has a finite, passive relative
  // permittivity (Im eps <= 0 under exp(+j omega t)).
  Status validate_po_material(const Material& material);

}  // namespace curf::complex_scene
