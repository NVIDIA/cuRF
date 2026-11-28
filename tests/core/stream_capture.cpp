// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>

#include <array>
#include <curf/core/allocator.hpp>

#include "test_support.hpp"

int main() {
  return test::run([] {
    using namespace curf;
    Stream stream;
    test::ok(Stream::create(0, stream));
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::cuda, 0, 256}, pool));
    AllocationLease lease;
    test::ok(pool.acquire(64, stream, lease));
    test::ok(lease.record_use(stream));
    test::cuda_ok(cudaMemsetAsync(lease.data(), 0, 64, stream.handle()));
    test::ok(stream.synchronize());

    int device_count = 0;
    test::cuda_ok(cudaGetDeviceCount(&device_count));
    CUcontext before = nullptr;
    test::require(cuCtxGetCurrent(&before) == CUDA_SUCCESS, "current context unavailable");
    test::cuda_ok(cudaStreamBeginCapture(stream.handle(), cudaStreamCaptureModeThreadLocal));
    Stream borrowed;
    const Status borrowed_status = Stream::borrow(stream.handle(), 0, borrowed);
    const Status use_status = lease.record_use(stream.handle());
    void* const capture_allocation = pool.allocate(64, stream.handle());
    const Status allocation_status = pool.last_status();
    // An out-of-range declaration must fail without invalidating capture.
    Stream rejected;
    const Status wrong_device = Stream::borrow(stream.handle(), device_count, rejected);
    CUcontext after = nullptr;
    const CUresult context_status = cuCtxGetCurrent(&after);
    const cudaError_t write_status = cudaMemsetAsync(lease.data(), 0x42, 64, stream.handle());
    cudaGraph_t graph = nullptr;
    const cudaError_t end_status = cudaStreamEndCapture(stream.handle(), &graph);
    test::ok(borrowed_status);
    test::ok(use_status);
    test::require(
        capture_allocation == nullptr && allocation_status.code == StatusCode::not_supported,
        "capture-time allocation was not refused without invalidating capture");
    test::require(wrong_device.code == StatusCode::invalid_argument && !rejected.valid(),
                  "out-of-range stream device accepted during capture");
    test::require(context_status == CUDA_SUCCESS && before == after,
                  "stream device validation changed the current context");
    test::cuda_ok(write_status);
    test::cuda_ok(end_status);
    test::require(graph != nullptr, "capture produced no graph");
    cudaGraphExec_t executable = nullptr;
    test::cuda_ok(cudaGraphInstantiate(&executable, graph, 0));
    test::cuda_ok(cudaGraphLaunch(executable, stream.handle()));
    test::ok(stream.synchronize());
    std::array<unsigned char, 64> observed{};
    test::cuda_ok(
        cudaMemcpy(observed.data(), lease.data(), observed.size(), cudaMemcpyDeviceToHost));
    for (const auto value : observed) test::require(value == 0x42, "graph replay lost its write");
    test::cuda_ok(cudaGraphExecDestroy(executable));
    test::cuda_ok(cudaGraphDestroy(graph));
    borrowed.reset();
    lease.reset();
    test::ok(pool.drain());
  });
}
