// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Header containment: the mesh occlusion header alone, compiled into
// curf_complex_scene_occlusion_test, which links only the tracer library, the contracts and
// cudart and adds no complex_scene include directory. A header that needs an internal file of
// the plug-in fails this build.

#include <curf/simulation/complex_scene/mesh_occlusion.hpp>

static_assert(sizeof(curf::complex_scene::SegmentRay) == 7 * sizeof(double));
static_assert(curf::complex_scene::OcclusionSettings{}.chunk_segments == std::int64_t{1} << 21);
