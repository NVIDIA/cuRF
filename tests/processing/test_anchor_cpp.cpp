// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifdef CURF_EXPECT_MISMATCH
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <array>
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <string_view>

#include "curf/abi.hpp"
#include "curf/coordinates/anchor.h"
#include "curf/coordinates/anchor.hpp"
#include "curf/error.h"
#include "curf/error.hpp"
#ifndef CURF_EXPECT_MISMATCH
#include "tests/processing/anchor_cases.h"
#endif

namespace {
  std::atomic<bool> deny_allocations{false};
  std::atomic<std::size_t> allocation_attempts{0};
}  // namespace

[[gnu::noinline]] void* operator new(std::size_t size) {
  if (deny_allocations.load()) {
    allocation_attempts.fetch_add(1);
    throw std::bad_alloc();
  }
  if (auto* result = std::malloc(size == 0 ? 1 : size)) {
    return result;
  }
  throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }

[[gnu::noinline]] void operator delete(void* pointer) noexcept { std::free(pointer); }

void operator delete[](void* pointer) noexcept { ::operator delete(pointer); }

void operator delete(void* pointer, std::size_t) noexcept { ::operator delete(pointer); }

void operator delete[](void* pointer, std::size_t) noexcept { ::operator delete(pointer); }

namespace {
  void require(bool condition, const char* message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

#ifndef CURF_EXPECT_MISMATCH
  void check_anchor(const curf::coordinates::GeodeticAnchor& anchor, bool expected) {
    std::array<unsigned char, sizeof(anchor)> original{};
    std::memcpy(original.data(), &anchor, sizeof(anchor));
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = curf_geodetic_anchor_validate(&anchor, &diagnostic);
    require(status == (expected ? CURF_SUCCESS : CURF_ERROR_INVALID_ARGUMENT),
            "C anchor status disagreed with boundary fixture");
    bool accepted = false;
    try {
      curf::coordinates::validate_anchor(anchor);
      accepted = true;
    } catch (const curf::Error& error) {
      require(error.status() == status &&
                  std::memcmp(&error.diagnostic(), &diagnostic, sizeof(diagnostic)) == 0 &&
                  std::strcmp(error.what(), diagnostic.message) == 0,
              "C++ anchor error did not retain C status and diagnostic");
    }
    require(accepted == expected && std::memcmp(original.data(), &anchor, sizeof(anchor)) == 0,
            "C++ anchor acceptance or input preservation failed");
  }

  void check_boundaries() {
    // Deny ordinary C++ allocation throughout every valid and invalid field case.
    deny_allocations.store(true);
    for (const auto& test : curf_test_anchor_cases) {
      for (unsigned int field = 0; field < 3; ++field) {
        curf_geodetic_anchor anchor{37.25, -122.5, -12.5};
        if (field == 0) {
          anchor.latitude_deg = test.value;
        } else if (field == 1) {
          anchor.longitude_deg = test.value;
        } else {
          anchor.ellipsoid_height_m = test.value;
        }
        check_anchor(anchor, (test.valid_field_mask & (1u << field)) != 0);
      }
    }
    check_anchor({90, 180, DBL_MAX}, true);
    check_anchor({-90, -180, -DBL_MAX}, true);
    check_anchor({-0.0, -0.0, -0.0}, true);
    check_anchor({DBL_TRUE_MIN, -DBL_TRUE_MIN, DBL_TRUE_MIN}, true);
    require(curf_geodetic_anchor_validate(nullptr, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Null anchor failed under allocation denial");
    deny_allocations.store(false);
    require(allocation_attempts.load() == 0, "Anchor validation attempted ordinary allocation");
  }
#else
  void check_mismatch_order() {
    const auto page_size = sysconf(_SC_PAGESIZE);
    require(page_size > 0, "Cannot determine page size");
    void* page = mmap(nullptr,
                      static_cast<std::size_t>(page_size),
                      PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS,
                      -1,
                      0);
    require(page != MAP_FAILED, "Cannot allocate protected anchor fixture");

    struct Mapping {
      void* page;
      std::size_t bytes;

      ~Mapping() { static_cast<void>(munmap(page, bytes)); }
    } mapping{page, static_cast<std::size_t>(page_size)};

    auto* anchor = std::construct_at(static_cast<curf_geodetic_anchor*>(page));
    require(mprotect(page, mapping.bytes, PROT_NONE) == 0, "Cannot protect anchor fixture");
    bool rejected = false;
    try {
      curf::coordinates::validate_anchor(*anchor);
    } catch (const std::runtime_error& error) {
      rejected = std::string_view(error.what()).starts_with("cuRF C contract mismatch");
    }
    require(rejected, "Contract mismatch was not rejected before anchor access");
  }
#endif
}  // namespace

int main() {
  try {
#ifdef CURF_EXPECT_MISMATCH
    check_mismatch_order();
#else
    curf::check_contract();
    check_boundaries();
#endif
    std::cout << "C++ anchor forwarding, boundaries, errors and access-order checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    deny_allocations.store(false);
    std::cerr << error.what() << '\n';
    return 1;
  }
}
