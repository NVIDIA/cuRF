// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdint>
#include <curf/core/matx.hpp>
#include <utility>

#include "test_support.hpp"

namespace {
  void bridge() {
    using namespace curf;
    Stream stream;
    test::ok(Stream::create(0, stream));
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::cuda, 0, 256}, pool));
    Tensor owner;
    test::ok(Tensor::allocate(pool, DType::f32, std::array<std::int64_t, 2>{4, 8}, stream, owner));
    MatXView<float, 2> native;
    test::ok(owner.matx<float, 2>(native));
    test::ok(native.lease().record_use(stream));
    (native.tensor() = 7.0f).run(matx::cudaExecutor{stream.handle()});
    test::cuda_ok(cudaGetLastError());
    Tensor strided;
    test::ok(owner.view(std::array<std::int64_t, 2>{4, 4},
                        std::array<std::int64_t, 2>{8, 2},
                        0,
                        strided));
    MatXView<float, 2> internal;
    test::ok(make_matx_view(strided, internal));
    test::ok(internal.lease().record_use(stream));
    (internal.tensor() = 3.0f).run(matx::cudaExecutor{stream.handle()});
    std::array<float, 32> host{};
    test::cuda_ok(cudaMemcpyAsync(host.data(),
                                  owner.data(),
                                  sizeof(host),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::ok(stream.synchronize());
    for (std::size_t i = 0; i < host.size(); ++i)
      test::require(host[i] == (i % 2 == 0 ? 3.0f : 7.0f),
                    "non-owning MatX strided write mismatch");
    TensorView boundary{};
    AllocationLease lease;
    test::ok(owner.dense_view(boundary, lease));
    MatXView<float, 2> public_native;
    test::ok(make_matx_view(boundary, lease, public_native));
    MatXView<double, 2> wrong_type;
    test::require(make_matx_view(boundary, lease, wrong_type).code == StatusCode::invalid_argument,
                  "MatX dtype mismatch accepted");
    Tensor offset;
    test::ok(owner.view(std::array<std::int64_t, 1>{1},
                        std::array<std::int64_t, 1>{1},
                        sizeof(float),
                        offset));
    TensorView invalid_boundary{};
    AllocationLease invalid_lease;
    test::require(
        offset.dense_view(invalid_boundary, invalid_lease).code == StatusCode::not_supported,
        "unaligned CUDA boundary accepted");
    MatXView<float, 1> offset_native;
    test::ok(make_matx_view(offset, offset_native));
    owner.reset();
    strided.reset();
    offset.reset();
    lease.reset();
    native.reset();
    internal.reset();
    offset_native.reset();
    test::require(pool.stats().leased_bytes == 256, "MatX wrapper lost the retained storage lease");
    public_native.reset();
    test::ok(pool.drain());
    test::ok(pool.trim());
    Tensor scalar;
    test::ok(Tensor::allocate(pool, DType::f32, {}, stream, scalar));
    MatXView<float, 0> scalar_native;
    test::ok(make_matx_view(scalar, scalar_native));
    (scalar_native.tensor() = 9.0f).run(matx::cudaExecutor{stream.handle()});
    test::ok(scalar_native.lease().record_use(stream));
    float scalar_host = 0;
    test::cuda_ok(cudaMemcpyAsync(&scalar_host,
                                  scalar.data(),
                                  sizeof(float),
                                  cudaMemcpyDeviceToHost,
                                  stream.handle()));
    test::ok(stream.synchronize());
    test::require(scalar_host == 9.0f, "scalar MatX bridge mismatch");
  }
  void indexing_checks() {
    using namespace curf;
    Stream stream;
    test::ok(Stream::create(0, stream));
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::host, -1, 256}, pool));
    Tensor owner;
    test::ok(Tensor::allocate(pool, DType::f32, std::array<std::int64_t, 1>{1}, owner));
    Tensor broadcast;
    test::ok(owner.view(std::array<std::int64_t, 1>{2147483648LL},
                        std::array<std::int64_t, 1>{0},
                        0,
                        broadcast));
    MatXView<float, 1> native;
    test::require(make_matx_view(broadcast, native).code == StatusCode::not_supported,
                  "MatX count overflow accepted");
    Tensor huge_stride;
    test::ok(owner.view(std::array<std::int64_t, 1>{1},
                        std::array<std::int64_t, 1>{2147483648LL},
                        0,
                        huge_stride));
    test::require(make_matx_view(huge_stride, native).code == StatusCode::not_supported,
                  "MatX stride overflow accepted");
    TensorView view{};
    AllocationLease lease;
    test::ok(owner.dense_view(view, lease));
    view.data = static_cast<std::byte*>(view.data) + sizeof(float);
    test::require(make_matx_view(view, lease, native).code == StatusCode::invalid_argument,
                  "MatX span exceeded lease");
  }
}  // namespace
int main() {
  return test::run([] {
    bridge();
    indexing_checks();
  });
}
