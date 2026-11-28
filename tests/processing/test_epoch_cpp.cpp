// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifdef CURF_EXPECT_MISMATCH
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string_view>

#include "curf/abi.hpp"
#include "curf/coordinates/epoch.h"
#include "curf/coordinates/frame_epoch.hpp"
#include "curf/error.h"
#include "curf/error.hpp"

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
  void check_epoch(const curf::coordinates::FrameEpoch& epoch, bool expected) {
    std::array<unsigned char, sizeof(epoch)> original{};
    std::memcpy(original.data(), &epoch, sizeof(epoch));
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = curf_frame_epoch_validate(&epoch, &diagnostic);
    require(status == (expected ? CURF_SUCCESS : CURF_ERROR_INVALID_ARGUMENT),
            "C epoch status disagreed with independent expectation");
    bool accepted = false;
    try {
      curf::coordinates::validate_epoch(epoch);
      accepted = true;
    } catch (const curf::Error& error) {
      require(error.status() == status &&
                  std::memcmp(&error.diagnostic(), &diagnostic, sizeof(diagnostic)) == 0 &&
                  std::strcmp(error.what(), diagnostic.message) == 0,
              "C++ epoch failure did not retain C status and bounded diagnostic");
    }
    require(accepted == expected && std::memcmp(original.data(), &epoch, sizeof(epoch)) == 0,
            "C++ epoch acceptance or input preservation failed");
  }

  void check_oracle(const char* path) {
    std::ifstream input(path);
    std::size_t count = 0;
    require(static_cast<bool>(input >> count) && count > 0, "Missing Gregorian fixtures");
    for (std::size_t index = 0; index < count; ++index) {
      std::int32_t year = 0;
      std::uint32_t month = 0;
      std::uint32_t days = 0;
      std::uint64_t mask = 0;
      require(static_cast<bool>(input >> year >> month >> days >> mask), "Malformed date fixture");
      for (std::uint32_t day = 0; day < 34; ++day) {
        const bool valid = year > 0 && (mask & (std::uint64_t{1} << day)) != 0;
        curf_frame_epoch epoch{CURF_TIME_SCALE_UTC, year, month, day, 23, 59, 59, 0, 0};
        check_epoch(epoch, valid);
        epoch.reference_second = 60;
        check_epoch(epoch, valid && day == days);
        epoch.time_scale = CURF_TIME_SCALE_TAI;
        check_epoch(epoch, false);
      }
    }
    input >> std::ws;
    require(input.eof(), "Unexpected trailing calendar fixtures");
    std::cout << count * 34 * 3 << " independent public epoch checks in each language passed\n";
  }

  void check_allocation_denial() {
    curf_frame_epoch epoch{CURF_TIME_SCALE_UTC,
                           2026,
                           11,
                           30,
                           23,
                           59,
                           60,
                           -0.0,
                           -std::numeric_limits<double>::denorm_min()};
    deny_allocations.store(true);
    check_epoch(epoch, true);
    epoch.reference_fractional_second = std::numeric_limits<double>::denorm_min();
    epoch.elapsed_seconds = std::numeric_limits<double>::max();
    check_epoch(epoch, true);
    epoch.reference_fractional_second = 1;
    check_epoch(epoch, false);
    require(curf_frame_epoch_validate(nullptr, nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Null epoch failed under allocation denial");
    deny_allocations.store(false);
    require(allocation_attempts.load() == 0, "Epoch validation attempted ordinary heap allocation");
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
    require(page != MAP_FAILED, "Cannot allocate protected epoch fixture");

    struct Mapping {
      void* page;
      std::size_t bytes;

      ~Mapping() { static_cast<void>(munmap(page, bytes)); }
    } mapping{page, static_cast<std::size_t>(page_size)};

    auto* epoch = std::construct_at(static_cast<curf_frame_epoch*>(page));
    require(mprotect(page, mapping.bytes, PROT_NONE) == 0, "Cannot protect epoch fixture");
    bool rejected = false;
    try {
      curf::coordinates::validate_epoch(*epoch);
    } catch (const std::runtime_error& error) {
      rejected = std::string_view(error.what()).starts_with("cuRF C contract mismatch");
    }
    require(rejected, "Contract mismatch was not rejected before epoch access");
  }
#endif
}  // namespace

int main(int argc, char** argv) {
  try {
#ifdef CURF_EXPECT_MISMATCH
    static_cast<void>(argc);
    static_cast<void>(argv);
    check_mismatch_order();
#else
    require(argc == 2, "Expected Gregorian fixture path");
    curf::check_contract();
    check_oracle(argv[1]);
    check_allocation_denial();
#endif
    return 0;
  } catch (const std::exception& error) {
    deny_allocations.store(false);
    std::cerr << error.what() << '\n';
    return 1;
  }
}
