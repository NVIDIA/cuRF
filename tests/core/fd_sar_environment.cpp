// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <curf/core/fd_sar_support.hpp>
#include <iostream>
#include <string>

namespace {
  using namespace curf;
  namespace fd = curf::fd_sar;

#if defined(__aarch64__)
  using Control = std::uint64_t;
  Control control() {
    Control value = 0;
    asm volatile("mrs %0, fpcr" : "=r"(value));
    return value;
  }
  void control(Control value) { asm volatile("msr fpcr, %0\n\tisb" : : "r"(value) : "memory"); }
  constexpr Control kModes[] = {1ull << 22, 2ull << 22, 3ull << 22, 1ull << 24, 1ull, 2ull};
#elif defined(__x86_64__) && defined(__SSE2__)
  using Control = unsigned;
  Control control() { return _mm_getcsr(); }
  void control(Control value) { _mm_setcsr(value); }
  constexpr Control kModes[] = {1u << 13, 2u << 13, 3u << 13, 1u << 15, 1u << 6};
#endif

  int environment() {
    const Control original = control();
    std::fenv_t original_environment{};
    if (std::fegetenv(&original_environment) != 0) return 7;
    struct Restore {
      Control value;
      std::fenv_t environment;
      ~Restore() {
        (void)std::fesetenv(&environment);
        control(value);
      }
    } restore{original, original_environment};
    if (!is_ok(fd::environment()) || control() != original) return 1;
    unsigned checked = 0;
    for (const Control mode : kModes) {
      control(original | mode);
      const Control before = control();
      // New FPCR fields are RES0 on older cores: a write then has no effect.
      if ((before & mode) != mode) continue;
      fd::Interval output{7, 11};
      const Status admitted = fd::environment();
      const Status added = fd::add({1, 1}, {2, 2}, output);
      if (is_ok(admitted) || is_ok(added) || output.lo != 7 || output.hi != 11 ||
          control() != before)
        return 2;
      ++checked;
      control(original);
      if (!is_ok(fd::environment())) return 3;
    }
    for (const int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
      if (std::fesetround(mode) != 0) return 4;
      const Control before = control();
      if (is_ok(fd::environment()) || std::fegetround() != mode || control() != before) return 5;
      if (std::fesetenv(&original_environment) != 0) return 8;
      control(original);
    }
    if (!is_ok(fd::environment()) || checked < 4) return 6;
    std::printf("Rejected %u hardware modes and three fenv rounding modes; state preserved.\n",
                checked);
    return 0;
  }

  double number() {
    std::string value;
    std::cin >> value;
    return std::strtod(value.c_str(), nullptr);
  }
}  // namespace

// A line-oriented bridge: the independent Python oracle chooses exact binary64
// operands and verifies the returned intervals with rational/Decimal arithmetic.
int main(int argc, [[maybe_unused]] char** argv) {
  if (argc > 1) return environment();
  if (!curf::is_ok(curf::fd_sar::environment())) return 10;
  std::string operation;
  while (std::cin >> operation) {
    fd::Interval result{7, 11};
    Status status = failure(StatusCode::invalid_argument, "unknown oracle operation");
    if (operation == "doppler" || operation == "delay") {
      fd::Row row{};
      for (auto* vector : {&row.tx, &row.rx, &row.srp, &row.tx_velocity, &row.rx_velocity})
        for (double& value : *vector) value = number();
      fd::Vector point{};
      for (double& value : point) value = number();
      status = operation == "doppler"
                   ? fd::doppler(row, result)
                   : fd::residual_delay(row, fd::singletons(point), true, result);
    } else {
      const fd::Interval left{number(), number()}, right{number(), number()};
      if (operation == "add") status = fd::add(left, right, result);
      if (operation == "sub") status = fd::sub(left, right, result);
      if (operation == "mul") status = fd::mul(left, right, result);
      if (operation == "divide") status = fd::divide(left, right, result);
      if (operation == "square") status = fd::square(left, result);
      if (operation == "root") status = fd::root(left, result);
    }
    std::printf("%d %a %a\n", static_cast<int>(status.code), result.lo, result.hi);
  }
}
