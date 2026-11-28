// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cusolverDn.h>
#include <dlfcn.h>

#include <atomic>
#include <cstdio>

#include "curf/signal/eigensystem.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  enum class Fault { none, create, bind, solve };
  std::atomic<Fault> fault{Fault::none};
  std::atomic<void*> solver_workspace{nullptr};
  std::atomic<cudaStream_t> tested_stream{nullptr};
  std::atomic<bool> workspace_released{false}, failed_solve_synchronized{false};

  bool inject(Fault expected) { return fault.compare_exchange_strong(expected, Fault::none); }

  template <typename Function>
  Function original(const char* symbol) {
    const auto function = reinterpret_cast<Function>(dlsym(RTLD_NEXT, symbol));
    curf_test::require(function != nullptr, "Cannot resolve solver fault-injection target");
    return function;
  }
}  // namespace

extern "C" cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* handle) {
  if (inject(Fault::create)) return CUSOLVER_STATUS_INTERNAL_ERROR;
  static const auto function = original<decltype(&cusolverDnCreate)>("cusolverDnCreate");
  return function(handle);
}

extern "C" cusolverStatus_t cusolverDnSetStream(cusolverDnHandle_t handle, cudaStream_t stream) {
  if (inject(Fault::bind)) return CUSOLVER_STATUS_INTERNAL_ERROR;
  static const auto function = original<decltype(&cusolverDnSetStream)>("cusolverDnSetStream");
  return function(handle, stream);
}

extern "C" cusolverStatus_t cusolverDnXsyevd(cusolverDnHandle_t handle,
                                             cusolverDnParams_t params,
                                             cusolverEigMode_t mode,
                                             cublasFillMode_t uplo,
                                             std::int64_t n,
                                             cudaDataType matrix_type,
                                             void* matrix,
                                             std::int64_t lda,
                                             cudaDataType value_type,
                                             void* values,
                                             cudaDataType compute_type,
                                             void* device_workspace,
                                             std::size_t device_bytes,
                                             void* host_workspace,
                                             std::size_t host_bytes,
                                             int* info) {
  if (inject(Fault::solve)) {
    solver_workspace = device_workspace;
    return CUSOLVER_STATUS_INTERNAL_ERROR;
  }
  static const auto function = original<decltype(&cusolverDnXsyevd)>("cusolverDnXsyevd");
  return function(handle,
                  params,
                  mode,
                  uplo,
                  n,
                  matrix_type,
                  matrix,
                  lda,
                  value_type,
                  values,
                  compute_type,
                  device_workspace,
                  device_bytes,
                  host_workspace,
                  host_bytes,
                  info);
}

extern "C" cudaError_t cudaFreeAsync(void* pointer, cudaStream_t stream) {
  static const auto function = original<decltype(&cudaFreeAsync)>("cudaFreeAsync");
  const auto status = function(pointer, stream);
  if (pointer && pointer == solver_workspace && stream == tested_stream && status == cudaSuccess)
    workspace_released = true;
  return status;
}

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  static const auto function = original<decltype(&cudaStreamSynchronize)>("cudaStreamSynchronize");
  const auto status = function(stream);
  if (solver_workspace && stream == tested_stream && status == cudaSuccess)
    failed_solve_synchronized = true;
  return status;
}

int main() {
  try {
    using namespace curf_test;
    Buffer<std::complex<double>> covariance(4);
    Buffer<double> eigenvalues(2);
    Buffer<std::uint32_t> status(1);
    covariance[0] = {2, 0};
    covariance[3] = {3, 0};
    const auto input = matrix(covariance, 2, 2, 2, 1);
    const auto values = vector_view(eigenvalues, 2);
    const DLTensor
        flags{status.data, {kDLCUDAManaged, 0}, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};
    Stream stream;
    tested_stream = stream.value;
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto submit = [&] {
      return curf_covariance_eigendecompose(&input.dl_tensor(),
                                            nullptr,
                                            &values.dl_tensor(),
                                            nullptr,
                                            &flags,
                                            nullptr,
                                            stream.value,
                                            &diagnostic);
    };
    // Test handle creation first so the device cache starts empty.
    for (const auto failure : {Fault::create, Fault::bind, Fault::solve}) {
      fault = failure;
      require(submit() == CURF_ERROR_BACKEND && fault == Fault::none &&
                  diagnostic.domain == CURF_ERROR_DOMAIN_CUSOLVER &&
                  diagnostic.native_code == CUSOLVER_STATUS_INTERNAL_ERROR,
              "An injected cuSOLVER error preserves the native diagnostic");
      if (failure == Fault::solve)
        require(solver_workspace && workspace_released && failed_solve_synchronized,
                "Failed solve synchronizes its stream and releases its device workspace");
      check(cudaStreamSynchronize(stream.value));
      status[0] = 99;
      eigenvalues[0] = eigenvalues[1] = -1;
      require(submit() == CURF_SUCCESS && status[0] == CURF_EIGENSYSTEM_SUCCESS &&
                  eigenvalues[0] == 2 && eigenvalues[1] == 3,
              "Retry on the same stream writes fresh eigenvalues and status");
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
