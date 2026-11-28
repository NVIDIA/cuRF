// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include <curf/core/rng.hpp>
#include <new>

#include "support.hpp"

namespace {
  int allocations_before_failure = -1;
}
void* operator new(std::size_t bytes) {
  if (allocations_before_failure == 0) {
    allocations_before_failure = -1;
    throw std::bad_alloc{};
  }
  if (allocations_before_failure > 0) --allocations_before_failure;
  if (auto* pointer = std::malloc(bytes == 0 ? 1 : bytes)) return pointer;
  throw std::bad_alloc{};
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

int main() {
  return test::run([] {
    using namespace curf;
    using namespace curf::rng;
    NamespaceRegistry registry;
    test::ok(NamespaceRegistry::create(2, registry));
    std::uint64_t id = 0;
    test::ok(registry.register_namespace("existing", 8, id));
    for (const int fail_after : {0, 1}) {
      allocations_before_failure = fail_after;
      const auto status = NamespaceRegistry::create(7, registry);
      allocations_before_failure = -1;
      test::require(status.code == StatusCode::out_of_memory && registry.capacity() == 2 &&
                        registry.size() == 1,
                    "registry allocation failure escaped noexcept or changed the output");
    }
    allocations_before_failure = 0;
    const auto status = registry.register_namespace("second", 6, id);
    const bool allocation_was_not_used = allocations_before_failure == 0;
    allocations_before_failure = -1;
    test::require(is_ok(status) && allocation_was_not_used && registry.size() == 2,
                  "registration allocated after bounded setup");
  });
}
