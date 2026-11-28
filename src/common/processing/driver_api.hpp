// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_DRIVER_API_HPP_
#define CURF_SRC_DETAIL_COMMON_DRIVER_API_HPP_

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace curf::detail::driver {

  /// @brief The driver interface the declarations below use, CUDA 12.0's.
  ///
  /// A function that later gained a version (`cuStreamGetCtx` took a second pointer in 12.5)
  /// is looked up at this version, so it keeps the form the code is written against.
  constexpr unsigned int kDriverVersion = 12000;

  /// @brief Find a driver function through the CUDA runtime, or null when there is no driver.
  ///
  /// The processing libraries call a handful of driver functions but must load on a host with no
  /// NVIDIA driver, so they do not link `libcuda.so.1`. The runtime opens the driver on first use
  /// and reports a missing one here, where the caller turns it into a CUDA error.
  template <typename Function>
  Function entry(const char* name) noexcept {
    void* address = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPointByVersion(name,
                                         &address,
                                         kDriverVersion,
                                         cudaEnableDefault,
                                         &status) != cudaSuccess ||
        status != cudaDriverEntryPointSuccess) {
      static_cast<void>(cudaGetLastError());
      return nullptr;
    }
    return reinterpret_cast<Function>(address);
  }

  /// @brief The driver functions the processing libraries call, found together on first use.
  ///
  /// Every function is looked up when the first one is used, not when each is first called: some
  /// are first called while the process exits, after the CUDA runtime has been torn down, and a
  /// lookup then crashes.
  struct Functions {
    CUresult (*context_current)(CUcontext*) = entry<CUresult (*)(CUcontext*)>("cuCtxGetCurrent");
    CUresult (*context_push)(CUcontext) = entry<CUresult (*)(CUcontext)>("cuCtxPushCurrent");
    CUresult (*context_pop)(CUcontext*) = entry<CUresult (*)(CUcontext*)>("cuCtxPopCurrent");
    CUresult (*context_id)(CUcontext, unsigned long long*) =                // NOLINT(runtime/int)
        entry<CUresult (*)(CUcontext, unsigned long long*)>("cuCtxGetId");  // NOLINT(runtime/int)
    CUresult (*stream_context)(CUstream, CUcontext*) =
        entry<CUresult (*)(CUstream, CUcontext*)>("cuStreamGetCtx");
    CUresult (*error_string)(CUresult, const char**) =
        entry<CUresult (*)(CUresult, const char**)>("cuGetErrorString");
    CUresult (*pointer_attribute)(void*, CUpointer_attribute, CUdeviceptr) =
        entry<CUresult (*)(void*, CUpointer_attribute, CUdeviceptr)>("cuPointerGetAttribute");
  };

  inline const Functions& functions() noexcept {
    static const Functions table;
    return table;
  }

  inline CUresult context_current(CUcontext* context) noexcept {
    const auto function = functions().context_current;
    return function ? function(context) : CUDA_ERROR_NOT_INITIALIZED;
  }

  inline CUresult context_push(CUcontext context) noexcept {
    const auto function = functions().context_push;
    return function ? function(context) : CUDA_ERROR_NOT_INITIALIZED;
  }

  inline CUresult context_pop(CUcontext* context) noexcept {
    const auto function = functions().context_pop;
    return function ? function(context) : CUDA_ERROR_NOT_INITIALIZED;
  }

  inline CUresult context_id(CUcontext context,
                             unsigned long long* identity) noexcept {  // NOLINT(runtime/int)
    const auto function = functions().context_id;
    return function ? function(context, identity) : CUDA_ERROR_NOT_INITIALIZED;
  }

  inline CUresult stream_context(CUstream stream, CUcontext* context) noexcept {
    const auto function = functions().stream_context;
    return function ? function(stream, context) : CUDA_ERROR_NOT_INITIALIZED;
  }

  inline CUresult error_string(CUresult code, const char** message) noexcept {
    const auto function = functions().error_string;
    return function ? function(code, message) : CUDA_ERROR_NOT_INITIALIZED;
  }

  inline CUresult pointer_attribute(void* data,
                                    CUpointer_attribute attribute,
                                    CUdeviceptr pointer) noexcept {
    const auto function = functions().pointer_attribute;
    return function ? function(data, attribute, pointer) : CUDA_ERROR_NOT_INITIALIZED;
  }

}  // namespace curf::detail::driver

#endif  // CURF_SRC_DETAIL_COMMON_DRIVER_API_HPP_
