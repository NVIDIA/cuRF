// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdint>
#include <curf/core/tensor.hpp>
#include <limits>
#include <string_view>
#include <utility>

#include "test_support.hpp"

namespace {
  void checked_shapes() {
    using namespace curf;
    TensorLayout layout;
    test::ok(validate_dense_view(TensorView{}));
    test::ok(dense_layout(DType::f32, std::array<std::int64_t, 3>{2, 3, 4}, layout));
    test::require(layout.elements == 24 && layout.bytes == 96 && layout.strides[0] == 12 &&
                      layout.strides[1] == 4 && layout.strides[2] == 1,
                  "dense layout mismatch");
    test::ok(dense_layout(DType::c64, {}, layout));
    test::require(layout.rank == 0 && layout.elements == 1 && layout.bytes == 8,
                  "scalar layout mismatch");
    test::ok(dense_layout(DType::f64, std::array<std::int64_t, 2>{4, 0}, layout));
    test::require(layout.elements == 0 && layout.bytes == 0, "empty layout mismatch");
    test::require(dense_layout(DType::f32, std::array<std::int64_t, 1>{-1}, layout).code ==
                      StatusCode::invalid_argument,
                  "negative dimension accepted");
    test::require(
        dense_layout(DType::u8, std::array<std::int64_t, 6>{1, 1, 1, 1, 1, 1}, layout).code ==
            StatusCode::invalid_argument,
        "rank six accepted");
    test::require(
        dense_layout(DType::u8,
                     std::array<std::int64_t, 2>{std::numeric_limits<std::int64_t>::max(), 2},
                     layout)
                .code == StatusCode::invalid_argument,
        "shape product overflow accepted");
    test::require(
        dense_layout(DType::c128,
                     std::array<std::int64_t, 1>{std::numeric_limits<std::int64_t>::max()},
                     layout)
                .code == StatusCode::invalid_argument,
        "byte product overflow accepted");
    test::require(
        dense_layout(static_cast<DType>(255), {}, layout).code == StatusCode::invalid_argument,
        "invalid dtype accepted");
    // Value 2 is retired and has no size.
    const std::array<std::size_t, 14> sizes{4, 8, 0, 8, 16, 4, 1, 2, 4, 8, 1, 2, 4, 8};
    for (std::size_t i = 0; i < sizes.size(); ++i)
      test::require(dtype_size(static_cast<DType>(i)) == sizes[i], "dtype size mismatch");
    test::ok(check_work_limits({3, 4, 5}, 3, 4, 5));
    test::require(check_work_limits({3, 4, 5}, 4, 0, 0).code == StatusCode::work_limit,
                  "work limit missed");
    // The refusal names the first limit exceeded and its execution key.
    const auto names = [](const Status& status, std::string_view key) {
      return status.code == StatusCode::work_limit && status.message &&
             std::string_view(status.message).find(key) != std::string_view::npos;
    };
    test::require(
        names(check_work_limits({3, 4, 5}, 4, 9, 9), "execution.work_limits.max_carriers"),
        "carrier limit not named");
    test::require(names(check_work_limits({3, 4, 5}, 3, 5, 9), "execution.work_limits.max_paths"),
                  "path limit not named");
    test::require(names(check_work_limits({3, 4, 5}, 3, 4, 6), "execution.work_limits.max_bytes"),
                  "byte limit not named");
    test::require(check_work_limits({-1, 4, 5}, 0, 0, 0).code == StatusCode::invalid_argument,
                  "negative work limit accepted");
  }
  void host_ownership() {
    using namespace curf;
    MemoryPool pool;
    test::ok(MemoryPool::create({Device::host, -1, 512}, pool));
    Tensor owner;
    test::ok(Tensor::allocate(pool, DType::f32, std::array<std::int64_t, 2>{4, 8}, owner));
    test::require(reinterpret_cast<std::uintptr_t>(owner.data()) % 256 == 0,
                  "host alignment missed");
    auto* data = static_cast<float*>(owner.data());
    data[9] = 17.0f;
    Tensor copy = owner;
    Tensor moved = std::move(owner);
    test::require(!owner.valid() && moved.valid(), "move ownership mismatch");
    Tensor strided;
    test::ok(copy.view(std::array<std::int64_t, 2>{4, 4},
                       std::array<std::int64_t, 2>{8, 2},
                       0,
                       strided));
    TensorView boundary{};
    AllocationLease lease;
    test::require(strided.dense_view(boundary, lease).code == StatusCode::not_supported,
                  "strided boundary accepted");
    Tensor offset;
    test::ok(copy.view(std::array<std::int64_t, 1>{4},
                       std::array<std::int64_t, 1>{1},
                       sizeof(float) * 9,
                       offset));
    test::ok(offset.dense_view(boundary, lease));
    test::require(static_cast<float*>(boundary.data)[0] == 17.0f, "offset view mismatch");
    Tensor invalid;
    test::require(
        copy.view(std::array<std::int64_t, 1>{40}, std::array<std::int64_t, 1>{1}, 0, invalid)
                .code == StatusCode::invalid_argument,
        "out-of-storage view accepted");
    test::require(
        copy.view(std::array<std::int64_t, 1>{1}, std::array<std::int64_t, 1>{-1}, 0, invalid)
                .code == StatusCode::not_supported,
        "negative view stride accepted");
    test::require(
        copy.view(std::array<std::int64_t, 1>{1}, std::array<std::int64_t, 1>{1}, 1, invalid)
                .code == StatusCode::invalid_argument,
        "partial element offset accepted");
    copy.reset();
    moved.reset();
    strided.reset();
    offset.reset();
    test::require(pool.stats().leased_bytes == 256, "retained boundary lease lost its charge");
    test::require(static_cast<float*>(boundary.data)[0] == 17.0f, "retained boundary storage lost");
    lease.reset();
    test::ok(pool.collect());
    test::require(pool.stats().reusable_bytes == 256, "host lease release did not allow reuse");
    test::ok(pool.trim());
    test::require(pool.stats().reserved_bytes == 0, "trim did not release host cache");
    Tensor empty;
    test::ok(Tensor::allocate(pool, DType::u8, std::array<std::int64_t, 1>{0}, empty));
    test::require(empty.valid() && !empty.data() && pool.stats().reserved_bytes == 0,
                  "empty tensor allocated storage");
    test::ok(empty.dense_view(boundary, lease));
    test::ok(validate_dense_view(boundary));
  }
  void validation_and_raw_adapter() {
    using namespace curf;
    MemoryPool pool;
    test::require(
        MemoryPool::create({Device::host, 0, 256}, pool).code == StatusCode::invalid_argument,
        "host device ID accepted");
    test::require(MemoryPool::create({static_cast<Device>(255), 0, 256}, pool).code ==
                      StatusCode::invalid_argument,
                  "unknown memory category accepted");
    test::ok(MemoryPool::create({Device::host, -1, 256}, pool));
    auto* pointer = pool.allocate(7, nullptr);
    test::require(pointer && pool.stats().leased_bytes == 256, "raw allocation failed");
    pool.deallocate(pointer, 8, nullptr);
    test::require(
        pool.last_status().code == StatusCode::invalid_argument && pool.stats().leased_bytes == 256,
        "invalid raw release freed storage");
    pool.deallocate(pointer, 7, nullptr);
    test::ok(pool.last_status());
    test::require(pool.stats().reusable_bytes == 256, "raw release lost capacity accounting");
    AllocationLease oversized;
    test::require(pool.acquire(std::numeric_limits<std::size_t>::max(), oversized).code ==
                      StatusCode::invalid_argument,
                  "allocation byte overflow accepted");
    test::require(pool.acquire(257, oversized).code == StatusCode::work_limit,
                  "budget grew for oversized request");
    test::ok(pool.close());
    test::require(pool.acquire(7, oversized).code == StatusCode::invalid_argument,
                  "closed pool allocated");
    test::ok(pool.drain());
  }
}  // namespace
int main() {
  return test::run([] {
    checked_shapes();
    host_ownership();
    validation_and_raw_adapter();
  });
}
