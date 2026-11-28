// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <thrust/version.h>

#include <cub/version.cuh>
#include <cuda/std/version>
#include <cuda/version>

#if CCCL_MAJOR_VERSION != 3 || CCCL_MINOR_VERSION != 3 || CCCL_PATCH_VERSION != 4
#error "cuRF requires CCCL 3.3.4 headers."
#endif
#if _LIBCUDACXX_CUDA_API_VERSION_MAJOR != 3 || _LIBCUDACXX_CUDA_API_VERSION_MINOR != 3 || \
    _LIBCUDACXX_CUDA_API_VERSION_PATCH != 4
#error "cuRF requires libcu++ 3.3.4 headers."
#endif
#if THRUST_MAJOR_VERSION != 3 || THRUST_MINOR_VERSION != 3 || THRUST_SUBMINOR_VERSION != 4
#error "cuRF requires Thrust 3.3.4 headers."
#endif
#if CUB_MAJOR_VERSION != 3 || CUB_MINOR_VERSION != 3 || CUB_SUBMINOR_VERSION != 4
#error "cuRF requires CUB 3.3.4 headers."
#endif

#include <matx/core/defines.h>
#include <matx/version_config.h>
#ifndef MATX_DISABLE_CUB_CACHE
#error "cuRF requires MATX_DISABLE_CUB_CACHE for qualified normalization capture."
#endif
#if MATX_VERSION_MAJOR != 1 || MATX_VERSION_MINOR != 1 || MATX_VERSION_PATCH != 0
#error "cuRF requires active MatX 1.1.0 headers."
#endif
static_assert(sizeof(matx::index_t) == 8, "cuRF requires 64-bit MatX indices.");
