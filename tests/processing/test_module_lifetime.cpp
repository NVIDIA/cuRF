// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>

#include "curf/contract.h"
#include "curf/signal/window.h"

namespace {
  void check(bool valid) {
    if (!valid) throw std::runtime_error("CUDA module close/reopen qualification failed");
  }

  void* open_library(const char* path) {
    void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    check(library != nullptr);
    using Digest = const char* (*)();
    const auto digest = reinterpret_cast<Digest>(dlsym(library, "curf_contract_digest"));
    check(digest && std::strcmp(digest(), CURF_CONTRACT_DIGEST) == 0);
    return library;
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    check(argc == 2);
    // Close a loaded image before any kernel launch, then reopen and execute it.
    check(dlclose(open_library(argv[1])) == 0);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    double* values = nullptr;
    check(cudaMallocManaged(reinterpret_cast<void**>(&values), 32 * sizeof(double)) == cudaSuccess);
    std::int64_t length = 16, stride = 2;
    const DLTensor output{values, {kDLCUDAManaged, 0}, 1, {kDLFloat, 64, 1}, &length, &stride, 0};
    for (int repeat = 0; repeat < 2; ++repeat) {
      void* library = open_library(argv[1]);
      const auto generate =
          reinterpret_cast<decltype(&curf_generate_window)>(dlsym(library, "curf_generate_window"));
      check(generate != nullptr);
      check(generate(&output, nullptr, stream, nullptr) == CURF_SUCCESS);
      check(cudaStreamSynchronize(stream) == cudaSuccess);
      cudaGraph_t graph{};
      cudaGraphExec_t executable{};
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess);
      check(generate(&output, nullptr, stream, nullptr) == CURF_SUCCESS);
      check(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
      check(dlclose(library) == 0);
      check(cudaGraphInstantiate(&executable, graph, 0) == cudaSuccess);
      for (int i = 0; i < 32; ++i) values[i] = 42;
      check(cudaGraphLaunch(executable, stream) == cudaSuccess);
      check(cudaStreamSynchronize(stream) == cudaSuccess);
      for (int i = 0; i < 16; ++i) check(values[2 * i] == 1 && values[2 * i + 1] == 42);
      check(cudaGraphExecDestroy(executable) == cudaSuccess);
      check(cudaGraphDestroy(graph) == cudaSuccess);
    }
    check(cudaFree(values) == cudaSuccess);
    check(cudaStreamDestroy(stream) == cudaSuccess);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
