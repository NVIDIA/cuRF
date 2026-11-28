// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The rules of sampled knots, shared by the sampled platform motion, the point
 *        scene's trajectory targets and the typed checks of curf::Simulator: exact
 *        instants and their order, where a query falls among the knots, derived knot
 *        velocities, the interpolation bound, the attitude rule and the slerp rate bound.
 *
 * Header-only and free of model state, so every caller runs the same checks with the same
 * arithmetic: what one accepts, the others accept, and derived values are equal bit for
 * bit. None of the arithmetic can be contracted into a fused multiply-add.
 */
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/coordinates/epoch.hpp>
#include <curf/core/status.hpp>
#include <limits>

#include "radio/motion_laws.hpp"

namespace curf::scene::detail {
  __extension__ typedef __int128 MotionWide;
  __extension__ typedef unsigned __int128 MotionUnsigned;

  // An exact instant: floor GPS nanoseconds plus a binary fraction of a
  // nanosecond (remainder / 2^shift). `complement` stores a negative
  // fraction as 1 - remainder / 2^shift so even subnormal offsets stay exact.
  struct MotionInstant {
    MotionWide floor_ns = 0;
    MotionUnsigned remainder = 0;
    int shift = 0;
    bool complement = false;
  };

  // Convert epoch + offset_s exactly. Fails, leaving `out` unchanged, when the
  // offset is not finite, exceeds 2^35 s or leaves the Epoch range.
  inline Status motion_instant(Epoch epoch, double offset_s, MotionInstant& out) noexcept {
    if (!std::isfinite(offset_s) || std::abs(offset_s) > 0x1p35)
      return invalid("sampled motion time is not representable");

    // offset_s = significand * 2^-shift seconds; split into whole and
    // fractional nanoseconds without rounding.
    const auto bits = std::bit_cast<std::uint64_t>(offset_s);
    const bool negative = (bits >> 63) != 0;
    const int exponent = static_cast<int>((bits >> 52) & 0x7ff);
    std::uint64_t significand = bits & 0x000fffffffffffffULL;
    if (exponent) significand |= 0x0010000000000000ULL;
    const int shift = exponent ? 1075 - exponent : 1074;
    const MotionUnsigned product = static_cast<MotionUnsigned>(significand) * 1000000000u;
    const MotionUnsigned whole_ns = shift >= 128 ? MotionUnsigned{0} : product >> shift;
    const MotionUnsigned remainder =
        shift >= 128 ? product : product & ((MotionUnsigned{1} << shift) - 1);

    MotionInstant result{};
    result.floor_ns =
        static_cast<MotionWide>(epoch.gps_ns) +
        (negative ? -static_cast<MotionWide>(whole_ns) : static_cast<MotionWide>(whole_ns));
    result.remainder = remainder;
    result.shift = remainder ? shift : 0;
    if (negative && remainder) {
      --result.floor_ns;
      result.complement = true;
    }

    if (result.floor_ns < std::numeric_limits<std::int64_t>::min() ||
        result.floor_ns > std::numeric_limits<std::int64_t>::max() ||
        (result.floor_ns == std::numeric_limits<std::int64_t>::max() && remainder))
      return invalid("sampled motion physical time exceeds Epoch range");
    out = result;
    return success();
  }

  // Bit `position` (1 = most significant) of an instant's fractional
  // nanosecond. A complemented negative fraction is read in two's complement,
  // which stays exact even when the denominator needs more than 128 bits.
  inline unsigned motion_fraction_bit(const MotionInstant& value, int position) noexcept {
    if (!value.remainder || position > value.shift) return 0;
    const int bit = value.shift - position;
    if (bit >= 128) return value.complement ? 1u : 0u;
    const MotionUnsigned numerator =
        value.complement ? MotionUnsigned{0} - value.remainder : value.remainder;
    return static_cast<unsigned>((numerator >> bit) & 1);
  }

  // Order two instants without rounding their fractions: -1, 0 or 1.
  inline int compare(const MotionInstant& a, const MotionInstant& b) noexcept {
    if (a.floor_ns != b.floor_ns) return a.floor_ns < b.floor_ns ? -1 : 1;
    const int bits = std::max(a.shift, b.shift);
    for (int position = 1; position <= bits; ++position) {
      const unsigned a_bit = motion_fraction_bit(a, position),
                     b_bit = motion_fraction_bit(b, position);
      if (a_bit != b_bit) return a_bit < b_bit ? -1 : 1;
    }
    return 0;
  }

  // Time from a knot to a query in seconds. Whole seconds are subtracted as
  // integer nanoseconds first, so a large GPS epoch does not swamp the
  // sub-second residual.
  inline long double local_seconds(Epoch query_epoch,
                                   double query_s,
                                   Epoch knot_epoch,
                                   double knot_s) noexcept {
    double query_whole = 0, knot_whole = 0;
    const double query_fraction = std::modf(query_s, &query_whole);
    const double knot_fraction = std::modf(knot_s, &knot_whole);
    const MotionWide whole_ns =
        static_cast<MotionWide>(query_epoch.gps_ns) - static_cast<MotionWide>(knot_epoch.gps_ns) +
        (static_cast<MotionWide>(query_whole) - static_cast<MotionWide>(knot_whole)) * 1000000000;
    return static_cast<long double>(whole_ns) * 1e-9L + static_cast<long double>(query_fraction) -
           static_cast<long double>(knot_fraction);
  }

  // Where a query falls among `count` valid knots: exactly at knot `left`, or inside the
  // interval from knot `left` to knot `left + 1`, of interval_s seconds, at the fraction
  // (t - t_left) / interval_s. Both are formed in long double and rounded to double.
  struct KnotLocation {
    bool exact = false;
    std::size_t left = 0;
    double fraction = 0, interval_s = 0;
  };

  // Locate query_epoch + offset_s among the knots at `times_s` seconds after `epoch`,
  // comparing exact physical instants, so a knot stays a knot after epoch rebasing. An
  // unrepresentable query returns motion_instant's refusal; one outside the first and
  // last knots returns not_supported "sampled motion query is outside coverage".
  inline Status locate_knot(Epoch epoch,
                            const double* times_s,
                            std::size_t count,
                            Epoch query_epoch,
                            double offset_s,
                            KnotLocation& out) noexcept {
    MotionInstant query{}, knot{};
    Status status = motion_instant(query_epoch, offset_s, query);
    if (!is_ok(status)) return status;

    // The knots were validated, so these conversions succeed.
    status = motion_instant(epoch, times_s[0], knot);
    if (!is_ok(status)) return status;
    if (compare(query, knot) < 0) return unsupported("sampled motion query is outside coverage");
    status = motion_instant(epoch, times_s[count - 1], knot);
    if (!is_ok(status)) return status;
    if (compare(query, knot) > 0) return unsupported("sampled motion query is outside coverage");

    // Binary search for the first knot after the query.
    std::size_t lower = 0, upper = count;
    while (lower < upper) {
      const std::size_t middle = lower + (upper - lower) / 2;
      status = motion_instant(epoch, times_s[middle], knot);
      if (!is_ok(status)) return status;
      const int order = compare(query, knot);
      if (order == 0) {
        out = {true, middle, 0, 0};
        return success();
      }
      if (order < 0)
        upper = middle;
      else
        lower = middle + 1;
    }
    if (!lower || lower == count) return unsupported("sampled motion query is outside coverage");

    // u = (t - t0) / h on the interval [t0, t1] of length h.
    const std::size_t start = lower - 1;
    const long double interval_long = static_cast<long double>(times_s[lower]) - times_s[start];
    out.exact = false;
    out.left = start;
    out.fraction = static_cast<double>(local_seconds(query_epoch, offset_s, epoch, times_s[start]) /
                                       interval_long);
    out.interval_s = static_cast<double>(interval_long);
    return success();
  }

  // Knot i of `times_s` (seconds after `epoch`): later than knot i - 1 and a
  // representable instant.
  inline Status check_knot_time(Epoch epoch, const double* times_s, std::size_t i) noexcept {
    if (i && !(times_s[i] > times_s[i - 1]))
      return invalid("sampled motion times must increase strictly");
    MotionInstant physical{};
    if (!is_ok(motion_instant(epoch, times_s[i], physical)))
      return invalid("sampled motion physical time is not representable");
    return success();
  }

  // Velocity of knot i of `count` >= 2 knots from its neighbors' positions: the centered
  // difference inside, one-sided at the ends. position(i, j) reads coordinate j of knot i.
  // False, with `out` unspecified, when a component is not finite.
  template <class Position>
  bool derived_knot_velocity(const double* times_s,
                             std::size_t count,
                             Position&& position,
                             std::size_t i,
                             double* out) noexcept {
    const std::size_t before = i ? i - 1 : 0, after = i + 1 < count ? i + 1 : count - 1;
    const double span_s = times_s[after] - times_s[before];
    for (int j = 0; j < 3; ++j) {
      out[j] = (position(after, j) - position(before, j)) / span_s;
      if (!std::isfinite(out[j])) return false;
    }
    return true;
  }

  // derived_knot_velocity of every knot; `count` >= 2. `out` may be null to check only.
  template <class Position>
  Status derive_knot_velocities(const double* times_s,
                                std::size_t count,
                                Position&& position,
                                std::array<double, 3>* out) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
      std::array<double, 3> velocity{};
      if (!derived_knot_velocity(times_s, count, position, i, velocity.data()))
        return invalid("sampled motion derived velocity overflows");
      if (out) out[i] = velocity;
    }
    return success();
  }

  // The largest knot magnitude the interpolation bound admits: DBL_MAX / 8.
  inline constexpr double kKnotBound = std::numeric_limits<double>::max() / 8;

  // Whether hermite_knot stays finite on the interval from the knot at t0 (position p0,
  // velocity v0, three values each) to the knot at t1 (p1, v1) for every fraction in
  // [0, 1]. With h the interval as locate_knot forms it (the long double difference
  // rounded to double), P the largest |position component| and V the largest |velocity
  // component| of the two knots, the bound is
  //   P <= DBL_MAX / 8,  P / h <= DBL_MAX / 8,  V <= DBL_MAX / 8  and  h V <= DBL_MAX / 8.
  // Then every intermediate is below DBL_MAX: the position terms sum to at most
  // P + 2P + 2 (4/27) h V, the velocity terms to at most 1.5 (2P / h) + 2V. The bound
  // only refuses positions above about 2e307 m, velocities above about 2e307 m/s, or
  // knots so close that a position over the interval exceeds that (P / h).
  inline bool knot_interpolation_bounded(double t0,
                                         double t1,
                                         const double* p0,
                                         const double* p1,
                                         const double* v0,
                                         const double* v1) noexcept {
    const auto h = static_cast<double>(static_cast<long double>(t1) - t0);
    double largest_position = 0, largest_velocity = 0;
    for (std::size_t j = 0; j < 3; ++j) {
      largest_position = std::max({largest_position, std::fabs(p0[j]), std::fabs(p1[j])});
      largest_velocity = std::max({largest_velocity, std::fabs(v0[j]), std::fabs(v1[j])});
    }
    return largest_position <= kKnotBound && largest_position / h <= kKnotBound &&
           largest_velocity <= kKnotBound && h * largest_velocity <= kKnotBound;
  }

  // An authored attitude [w,x,y,z]: a norm within 1e-3 of 1, rescaled to unit
  // norm unless already unit to 1e-12.
  inline Status knot_attitude(const double* value, std::array<double, 4>& out) noexcept {
    std::array<double, 4> result{};
    double norm_squared = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      result[i] = value[i];
      norm_squared += result[i] * result[i];
    }
    const double norm = std::sqrt(norm_squared);
    if (!(std::abs(norm - 1) <= 1e-3))
      return invalid("attitude quaternion norm must be within 1e-3 of 1");
    if (std::abs(norm_squared - 1) > 1e-12)
      for (double& component : result) component /= norm;
    out = result;
    return success();
  }

  // Whether the slerp angular velocity from attitude `start` to `end` (as knot_attitude
  // gives them) over interval_s stays finite with a factor of four to spare: the scale
  // slerp_rate applies to the rotation axis, and that scale times the turn's sine.
  inline bool knot_rate_bounded(std::array<double, 4> start,
                                std::array<double, 4> end,
                                double interval_s) noexcept {
    if (!(rigid::normalize(start) && rigid::normalize(end))) return false;
    const SlerpTurn turn = slerp_turn(start, end, interval_s);
    return std::isfinite(4 * turn.scale) && std::isfinite(4 * turn.scale * turn.sine);
  }
}  // namespace curf::scene::detail
