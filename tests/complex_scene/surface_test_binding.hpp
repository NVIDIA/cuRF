// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A sea-patch vertex kernel, transcribed for complex_scene.surface.row_vertices, which compares
// the generic kernel with it bit for bit. Built with the solver core's arithmetic flags.

#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>

#include "surface/surface_sampling.hpp"

namespace complex_scene_test {

  // The sea-patch sample columns: elevation, orbital velocity (columns 1..3), then the
  // displacement when present.
  struct PreSurfaceColumns {
    std::uint32_t width;
    std::int32_t displacement;
  };

  curf::Status launch_sea_patch_row_vertices(const curf::complex_scene::PatchLattice& patch,
                                             const float* samples,
                                             PreSurfaceColumns columns,
                                             std::uint32_t first_key,
                                             std::uint32_t second_key,
                                             double weight,
                                             double* vertices_m,
                                             float* velocities_m_s,
                                             cudaStream_t stream) noexcept;

}  // namespace complex_scene_test
