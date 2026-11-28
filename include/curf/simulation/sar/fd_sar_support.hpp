// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FD SAR support checks shared by every scattering mechanism.
 *
 * Certifies one FD row's Doppler and a point's or bounding sphere's delay
 * against the declared FD geometry (TOA1/TOA2), so every mechanism refuses the
 * same rows and points. Outward-rounded interval arithmetic: a pass is a
 * proof, not an estimate. Host only. Including files must be built with strict
 * IEEE binary64 (no fast math, no FMA contraction, round to nearest);
 * environment() refuses otherwise.
 */
#pragma once

#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf/core/status.hpp>
#include <limits>
#if defined(__x86_64__) && defined(__SSE2__)
#include <xmmintrin.h>
#endif

namespace curf::fd_sar {
  /** Closed interval [lo, hi]. */
  struct Interval {
    double lo, hi;
  };

  /** Exact Cartesian vector (m or m/s). */
  using Vector = std::array<double, 3>;
  /** Cartesian point with an interval per component (m). */
  using Point = std::array<Interval, 3>;

  /**
   * One FD row's platform positions and SRP (m) and velocities (m/s): `tx` and
   * `rx` are the transmitter and receiver positions (TxPos, RcvPos), `srp` the
   * scene reference point (SRPPos), and `tx_velocity` and `rx_velocity` are
   * TxVel and RcvVel.
   */
  struct Row {
    Vector tx, rx, srp, tx_velocity, rx_velocity;
  };

  /// @{
  /** Refusal messages; every refusal in this header is invalid_argument. */
  inline constexpr char kIntervalMessage[] = "FD SAR scalar interval is invalid";
  inline constexpr char kDopplerMessage[] = "FD Doppler differs from declared geometry";
  inline constexpr char kSupportMessage[] = "FD point delay lies outside declared support";
  inline constexpr char kEmptyMessage[] = "empty FD source requires zero support";
  inline constexpr char kGeometryMessage[] = "FD geometry cannot be certified";
  inline constexpr char kIdealMessage[] = "FD ideal/vacuum scalar must be zero";
  inline constexpr char kSphereSupportMessage[] =
      "FD mesh bounding sphere delay range lies outside the declared SAR support "
      "(conservative check)";
  inline constexpr char kSphereInsideMessage[] = "FD radar is inside the mesh bounding sphere";
  inline constexpr char kHostRowsMessage[] = "FD scalar validation requires original host rows";
  /// @}
  /** The exact zero interval. */
  inline constexpr Interval kZero{0.0, 0.0};

  /** invalid_argument with one of the messages above. */
  inline Status invalid(const char* message = kGeometryMessage) noexcept {
    return failure(StatusCode::invalid_argument, message);
  }

  /** Fails unless the compiler and the current FP state give strict binary64. */
  inline Status environment() noexcept {
#if !defined(__GNUC__) || defined(__clang__) || __GNUC__ != 13 || defined(__FAST_MATH__) || \
    !defined(__FLT_EVAL_METHOD__) || __FLT_EVAL_METHOD__ != 0 ||                            \
    (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ != 0)
    return invalid();
#else
    if constexpr (sizeof(double) != 8 || !std::numeric_limits<double>::is_iec559 ||
                  std::numeric_limits<double>::radix != 2 ||
                  std::numeric_limits<double>::digits != 53 ||
                  std::numeric_limits<double>::max_exponent != 1024 ||
                  std::numeric_limits<double>::min_exponent != -1021 ||
                  std::numeric_limits<double>::has_denorm != std::denorm_present ||
                  std::endian::native != std::endian::little)
      return invalid();
    if (std::fegetround() != FE_TONEAREST) return invalid();
#if defined(__x86_64__) && defined(__SSE2__)
    // MXCSR rounding control, FTZ and DAZ bits. Only read, never repaired.
    constexpr unsigned unsupported = (3u << 13) | (1u << 15) | (1u << 6);
    if ((_mm_getcsr() & unsupported) != 0) return invalid();
#elif defined(__aarch64__) && defined(__ARM_FP) && ((__ARM_FP & 8) != 0)
    // AArch64 FPCR: RMode[23:22], FZ[24], AH[1], FIZ[0]. The interval
    // operations need nearest rounding and gradual underflow of both inputs
    // and results. Alternative handling (AH) changes these semantics too.
    // FPCR is thread-local; inspect it without changing the caller's state.
    std::uint64_t fpcr = 0;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    constexpr std::uint64_t unsupported = (3ull << 22) | (1ull << 24) | 3ull;
    if ((fpcr & unsupported) != 0) return invalid();
#else
    return invalid();
#endif
    return success();
#endif
  }

  /** True when both bounds are finite and ordered. */
  inline bool finite(Interval value) noexcept {
    return std::isfinite(value.lo) && std::isfinite(value.hi) && value.lo <= value.hi;
  }

  /** True for exactly [0, 0]. */
  inline bool exact_zero(Interval value) noexcept { return value.lo == 0 && value.hi == 0; }

  /** The degenerate interval [value, value]. */
  inline Interval singleton(double value) noexcept { return {value, value}; }

  /** True when every component is finite. */
  inline bool finite(const Vector& value) noexcept {
    for (double component : value)
      if (!std::isfinite(component)) return false;
    return true;
  }

  /** True when every component interval is finite and ordered. */
  inline bool finite(const Point& value) noexcept {
    for (Interval component : value)
      if (!finite(component)) return false;
    return true;
  }

  /** True when every position and velocity of the row is finite. */
  inline bool finite(const Row& row) noexcept {
    return finite(row.tx) && finite(row.rx) && finite(row.srp) && finite(row.tx_velocity) &&
           finite(row.rx_velocity);
  }

  /** True when lo <= value <= hi. */
  inline bool contains(Interval interval, double value) noexcept {
    return interval.lo <= value && value <= interval.hi;
  }

  /** True when `point` is exactly the singleton `srp`. */
  inline bool at_srp(const Point& point, const Vector& srp) noexcept {
    for (std::size_t i = 0; i < 3; ++i)
      if (point[i].lo != srp[i] || point[i].hi != srp[i]) return false;
    return true;
  }

  /** [low, high] widened by one ulp on each side to cover the rounding. */
  inline Status outward(double low, double high, Interval& out) noexcept {
    const Status status = environment();
    if (!is_ok(status)) return status;
    if (!std::isfinite(low) || !std::isfinite(high)) return invalid();
    const Interval result{std::nextafter(low, -std::numeric_limits<double>::infinity()),
                          std::nextafter(high, std::numeric_limits<double>::infinity())};
    if (!finite(result)) return invalid();
    out = result;
    return success();
  }

  /**
   * Interval arithmetic with outward rounding. Each operation checks environment()
   * and refuses a non-finite or unordered operand or result with invalid_argument;
   * `out` is written only on success. Exact zeros pass through unrounded.
   */
  inline Status add(Interval left, Interval right, Interval& out) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!finite(left) || !finite(right)) return invalid();
    if (exact_zero(left)) {
      out = right;
      return success();
    }
    if (exact_zero(right)) {
      out = left;
      return success();
    }
    const double low = left.lo + right.lo;
    const double high = left.hi + right.hi;
    return outward(low, high, out);
  }

  /** -value; exact, no rounding. */
  inline Status negative(Interval value, Interval& out) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!finite(value)) return invalid();
    out = {-value.hi, -value.lo};
    return success();
  }

  /** left - right; equal singletons give exact zero. */
  inline Status sub(Interval left, Interval right, Interval& out) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!finite(left) || !finite(right)) return invalid();
    if (left.lo == left.hi && left.lo == right.lo && left.lo == right.hi) {
      out = kZero;
      return success();
    }
    return add(left, {-right.hi, -right.lo}, out);
  }

  /** left * right over all bound products. */
  inline Status mul(Interval left, Interval right, Interval& out) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!finite(left) || !finite(right)) return invalid();
    if (exact_zero(left) || exact_zero(right)) {
      out = kZero;
      return success();
    }
    const std::array<double, 2> a{left.lo, left.hi}, b{right.lo, right.hi};
    double low = 0, high = 0;
    bool first = true;
    for (double x : a)
      for (double y : b) {
        const double value = x * y;
        if (!std::isfinite(value)) return invalid();
        if (first || value < low) low = value;
        if (first || value > high) high = value;
        first = false;
      }
    return outward(low, high, out);
  }

  /** left / right for a strictly positive divisor. */
  inline Status divide(Interval left, Interval right, Interval& out) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!finite(left) || !finite(right) || right.lo <= 0) return invalid();
    const std::array<double, 2> a{left.lo, left.hi}, b{right.lo, right.hi};
    double low = 0, high = 0;
    bool first = true;
    for (double x : a)
      for (double y : b) {
        const double value = x / y;
        if (!std::isfinite(value)) return invalid();
        if (first || value < low) low = value;
        if (first || value > high) high = value;
        first = false;
      }
    return outward(low, high, out);
  }

  /** value^2, clamped at zero from below. */
  inline Status square(Interval value, Interval& out) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!finite(value)) return invalid();
    if (exact_zero(value)) {
      out = kZero;
      return success();
    }
    const double first = value.lo * value.lo, second = value.hi * value.hi;
    if (!std::isfinite(first) || !std::isfinite(second)) return invalid();
    const double low = value.lo <= 0 && value.hi >= 0 ? 0 : (first <= second ? first : second);
    const double high = first >= second ? first : second;
    Interval result{};
    status = outward(low, high, result);
    if (!is_ok(status)) return status;
    if (result.lo < 0) result.lo = 0;
    out = result;
    return success();
  }

  /** sqrt(value) for a nonnegative interval. */
  inline Status root(Interval value, Interval& out) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!finite(value) || value.lo < 0) return invalid();
    if (exact_zero(value)) {
      out = kZero;
      return success();
    }
    const double low = std::sqrt(value.lo), high = std::sqrt(value.hi);
    Interval result{};
    status = outward(low, high, result);
    if (!is_ok(status)) return status;
    if (result.lo < 0) result.lo = 0;
    out = result;
    return success();
  }

  /** Component-wise left - right. */
  inline Status difference(const Point& left, const Point& right, Point& out) noexcept {
    Point result{};
    for (std::size_t i = 0; i < 3; ++i) {
      const Status status = sub(left[i], right[i], result[i]);
      if (!is_ok(status)) return status;
    }
    out = result;
    return success();
  }

  /** Singleton intervals of each component. */
  inline Point singletons(const Vector& value) noexcept {
    return {singleton(value[0]), singleton(value[1]), singleton(value[2])};
  }

  /** Interval dot product. */
  inline Status dot(const Point& left, const Point& right, Interval& out) noexcept {
    Point products{};
    for (std::size_t i = 0; i < 3; ++i) {
      const Status status = mul(left[i], right[i], products[i]);
      if (!is_ok(status)) return status;
    }
    Interval first{};
    Status status = add(products[0], products[1], first);
    if (!is_ok(status)) return status;
    return add(first, products[2], out);
  }

  /** Interval Euclidean norm. */
  inline Status norm(const Point& value, Interval& out) noexcept {
    Point squares{};
    for (std::size_t i = 0; i < 3; ++i) {
      const Status status = square(value[i], squares[i]);
      if (!is_ok(status)) return status;
    }
    Interval first{}, total{};
    Status status = add(squares[0], squares[1], first);
    if (!is_ok(status)) return status;
    status = add(first, squares[2], total);
    if (!is_ok(status)) return status;
    return root(total, out);
  }

  /** |srp - tx| and |srp - rx|, both required to be positive. */
  inline Status srp_norms(const Row& row, std::array<Interval, 2>& out) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!finite(row)) return invalid();
    std::array<Interval, 2> result{};
    for (std::size_t leg = 0; leg < 2; ++leg) {
      Point delta{};
      status = difference(singletons(row.srp), singletons(leg == 0 ? row.tx : row.rx), delta);
      if (!is_ok(status)) return status;
      status = norm(delta, result[leg]);
      if (!is_ok(status) || result[leg].lo <= 0) return invalid();
    }
    out = result;
    return success();
  }

  /** Bistatic SRP Doppler in s/s: -(d|srp - tx|/dt + d|srp - rx|/dt) / c. */
  inline Status doppler(const Row& row, Interval& out) noexcept {
    std::array<Interval, 2> norms{};
    Status status = srp_norms(row, norms);
    if (!is_ok(status)) return status;
    bool stationary = true;
    for (std::size_t i = 0; i < 3; ++i)
      stationary = stationary && row.tx_velocity[i] == 0 && row.rx_velocity[i] == 0;
    if (stationary) {
      out = kZero;
      return success();
    }

    std::array<Interval, 2> rates{};
    for (std::size_t leg = 0; leg < 2; ++leg) {
      const Vector& position = leg == 0 ? row.tx : row.rx;
      const Vector& velocity = leg == 0 ? row.tx_velocity : row.rx_velocity;
      Point delta{};
      Interval numerator{};
      status = difference(singletons(position), singletons(row.srp), delta);
      if (!is_ok(status)) return status;
      status = dot(singletons(velocity), delta, numerator);
      if (!is_ok(status)) return status;
      status = divide(numerator, norms[leg], rates[leg]);
      if (!is_ok(status)) return status;
    }

    Interval sum{}, signed_sum{};
    status = add(rates[0], rates[1], sum);
    if (!is_ok(status)) return status;
    status = negative(sum, signed_sum);
    if (!is_ok(status)) return status;
    return divide(signed_sum, singleton(kSpeedOfLight), out);
  }

  /** Two-way delay of point relative to the SRP, in seconds. Each leg uses the
   * difference-of-squares form (p - srp).(a + b) / (|a| + |b|), with a and b
   * the point and SRP offsets from the platform.
   */
  inline Status residual_delay(const Row& row,
                               const Point& point,
                               bool require_positive_target_legs,
                               Interval& out) noexcept {
    std::array<Interval, 2> norms{};
    Status status = srp_norms(row, norms);
    if (!is_ok(status)) return status;
    if (!finite(point)) return invalid();
    if (at_srp(point, row.srp)) {
      out = kZero;
      return success();
    }

    std::array<Interval, 2> deltas{};
    for (std::size_t leg = 0; leg < 2; ++leg) {
      const Point platform = singletons(leg == 0 ? row.tx : row.rx);
      const Point srp = singletons(row.srp);
      Point a{}, b{}, point_minus_srp{}, sum{};
      status = difference(point, platform, a);
      if (!is_ok(status)) return status;
      status = difference(srp, platform, b);
      if (!is_ok(status)) return status;
      status = difference(point, srp, point_minus_srp);
      if (!is_ok(status)) return status;
      Interval length{}, numerator{}, denominator{};
      status = norm(a, length);
      if (!is_ok(status) || (require_positive_target_legs && length.lo <= 0)) return invalid();
      for (std::size_t i = 0; i < 3; ++i) {
        status = add(a[i], b[i], sum[i]);
        if (!is_ok(status)) return status;
      }
      status = dot(point_minus_srp, sum, numerator);
      if (!is_ok(status)) return status;
      status = add(length, norms[leg], denominator);
      if (!is_ok(status)) return status;
      status = divide(numerator, denominator, deltas[leg]);
      if (!is_ok(status)) return status;
    }

    Interval numerator{};
    status = add(deltas[0], deltas[1], numerator);
    if (!is_ok(status)) return status;
    return divide(numerator, singleton(kSpeedOfLight), out);
  }

  /** Check one row's scalars: a TOA interval, zero ideal-vacuum terms
   * (aFRR1, aFRR2, TDTropoSRP; signed zeros allowed) and aFDOP inside the
   * certified Doppler interval.
   */
  inline Status validate_row(const Row& row,
                             double afdop,
                             double toa1,
                             double toa2,
                             double afrr1,
                             double afrr2,
                             double td_tropo_srp) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!std::isfinite(afdop) || !std::isfinite(toa1) || !std::isfinite(toa2) || toa1 > toa2)
      return invalid(kIntervalMessage);
    if (!std::isfinite(afrr1) || !std::isfinite(afrr2) || !std::isfinite(td_tropo_srp) ||
        afrr1 != 0 || afrr2 != 0 || td_tropo_srp != 0)
      return invalid(kIdealMessage);
    Interval rate{};
    status = doppler(row, rate);
    if (!is_ok(status)) return status;
    if (!contains(rate, afdop)) return invalid(kDopplerMessage);
    return success();
  }

  /** Check that a point's certified delay lies inside [toa1, toa2]. */
  inline Status validate_point(const Row& row,
                               const Point& point,
                               double toa1,
                               double toa2,
                               bool require_positive_target_legs) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!std::isfinite(toa1) || !std::isfinite(toa2) || toa1 > toa2)
      return invalid(kIntervalMessage);
    Interval delay{};
    status = residual_delay(row, point, require_positive_target_legs, delay);
    if (!is_ok(status)) return status;
    if (toa1 > delay.lo || delay.hi > toa2) return invalid(kSupportMessage);
    return success();
  }

  /** Check that every point of a sphere has its two-way delay inside [toa1, toa2]:
   * the certified delay of the center widened by 2 radius / c, since each leg's
   * range moves by at most the radius. Both legs from the center must be longer
   * than the radius.
   */
  inline Status validate_sphere(const Row& row,
                                const Vector& center,
                                double radius,
                                double toa1,
                                double toa2) noexcept {
    Status status = environment();
    if (!is_ok(status)) return status;
    if (!std::isfinite(toa1) || !std::isfinite(toa2) || toa1 > toa2)
      return invalid(kIntervalMessage);
    if (!std::isfinite(radius) || radius < 0 || !finite(center)) return invalid();

    for (std::size_t leg = 0; leg < 2; ++leg) {
      Point offset{};
      Interval length{};
      status = difference(singletons(center), singletons(leg == 0 ? row.tx : row.rx), offset);
      if (is_ok(status)) status = norm(offset, length);
      if (!is_ok(status)) return status;
      if (length.lo <= radius) return invalid(kSphereInsideMessage);
    }

    Interval delay{}, reach{}, range{};
    status = residual_delay(row, singletons(center), true, delay);
    if (!is_ok(status)) return status;
    status = divide(singleton(2 * radius), singleton(kSpeedOfLight), reach);
    if (!is_ok(status)) return status;
    status = add(delay, {-reach.hi, reach.hi}, range);
    if (!is_ok(status)) return status;
    if (toa1 > range.lo || range.hi > toa2) return invalid(kSphereSupportMessage);
    return success();
  }

  /** An empty source must declare zero TOA support. */
  inline Status validate_empty(double toa1, double toa2) noexcept {
    const Status status = environment();
    if (!is_ok(status)) return status;
    if (!std::isfinite(toa1) || !std::isfinite(toa2) || toa1 != 0 || toa2 != 0)
      return invalid(kEmptyMessage);
    return success();
  }
}  // namespace curf::fd_sar
