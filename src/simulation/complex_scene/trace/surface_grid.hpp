// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The triangles of a regular surface grid (a surface patch), shared by the tracer's
 *        programs and the SBR evaluation: cell (i, j) of an nx-wide grid holds triangles
 *        2 (j nx + i) and 2 (j nx + i) + 1, (v00, v10, v11) and (v00, v11, v01), counter-
 *        clockwise seen from +z, with vertex (i, j) at index j (nx + 1) + i.
 */
#pragma once

#if defined(__CUDACC__)
#define CURF_GRID_HD __host__ __device__
#else
#define CURF_GRID_HD
#endif

namespace curf::complex_scene {

  // The three vertex indices of grid triangle `triangle` of an nx-wide grid.
  CURF_GRID_HD inline void grid_triangle_vertices(unsigned long long triangle,
                                                  unsigned long long nx,
                                                  unsigned long long (&vertices)[3]) {
    const unsigned long long cell = triangle / 2;
    const unsigned long long i = cell % nx;
    const unsigned long long j = cell / nx;
    const unsigned long long row = nx + 1;
    const unsigned long long v00 = j * row + i;
    const unsigned long long v11 = (j + 1) * row + i + 1;
    vertices[0] = v00;
    vertices[1] = triangle % 2 == 0 ? v00 + 1 : v11;
    vertices[2] = triangle % 2 == 0 ? v11 : (j + 1) * row + i;
  }

}  // namespace curf::complex_scene
