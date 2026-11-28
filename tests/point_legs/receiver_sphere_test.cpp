// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// clear_of_receivers may only accept a target when the exact f64 test of
// Points::evaluate passes for every receiver: each squared receive leg positive
// and finite. It should accept ordinary targets well away from the receivers.
#include "synthesis/receiver_sphere.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
  using Point = std::array<double, 3>;
  using curf::scene::detail::clear_of_receivers;
  using curf::scene::detail::ReceiverSphere;

  // The exact test of Points::evaluate, per receiver.
  bool exact_passes(const Point& position, const std::vector<Point>& receivers) {
    for (const Point& receiver : receivers) {
      double squared = 0;
      for (int j = 0; j < 3; ++j) {
        const double delta = position[j] - receiver[j];
        squared += delta * delta;
      }
      if (!std::isfinite(squared) || squared <= 0) return false;
    }
    return true;
  }

  ReceiverSphere sphere_of(const std::vector<Point>& receivers) {
    ReceiverSphere sphere{};
    for (std::size_t r = 0; r < receivers.size(); ++r) sphere.add(receivers[r], r == 0);
    return sphere;
  }

  int fail(const char* message) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    return 1;
  }

  // A 20 m mast with a 16-element array moving 10 m over the block, and
  // targets from 500 m to 6 km: every target is settled by the sphere.
  std::vector<Point> radar_receivers() {
    std::vector<Point> receivers;
    for (int window = 0; window < 256; ++window)
      for (int element = 0; element < 16; ++element)
        receivers.push_back({0.04 * window + 0.015 * element, -0.01 * element, 20.0});
    return receivers;
  }

  int far_targets_clear() {
    const std::vector<Point> receivers = radar_receivers();
    const ReceiverSphere sphere = sphere_of(receivers);
    std::mt19937_64 random(7);
    std::uniform_real_distribution<double> range(500.0, 6000.0), azimuth(-3.14159, 3.14159);
    for (int i = 0; i < 100000; ++i) {
      const double r = range(random), a = azimuth(random);
      const Point target{r * std::cos(a), r * std::sin(a), 0.0};
      if (!clear_of_receivers(target, sphere)) return fail("far target not settled");
      if (!exact_passes(target, receivers)) return fail("far target fails the exact test");
    }
    return 0;
  }

  int coincident_rejected() {
    const std::vector<Point> receivers = radar_receivers();
    const ReceiverSphere sphere = sphere_of(receivers);
    for (std::size_t r : {std::size_t{0}, receivers.size() / 2, receivers.size() - 1}) {
      if (clear_of_receivers(receivers[r], sphere)) return fail("coincident target accepted");
      if (exact_passes(receivers[r], receivers))
        return fail("exact test passed a coincident target");
    }
    return 0;
  }

  // A 1e-170 m offset squares to zero, so the exact test rejects it.
  int underflow_rejected() {
    const std::vector<Point> receivers{{1e-160, 0.0, 0.0}};
    const ReceiverSphere sphere = sphere_of(receivers);
    const Point target{1e-160 + 1e-170, 0.0, 0.0};
    if (exact_passes(target, receivers)) return fail("exact test passed an underflowing leg");
    if (clear_of_receivers(target, sphere)) return fail("underflowing leg accepted");
    return 0;
  }

  // Coordinates beyond 1e154 m overflow the squared leg; beyond 1e150 m the
  // fast path always defers to the exact test.
  int overflow_rejected() {
    const std::vector<Point> receivers{{0.0, 0.0, 0.0}};
    const ReceiverSphere sphere = sphere_of(receivers);
    const Point target{2e155, 0.0, 0.0};
    if (exact_passes(target, receivers)) return fail("exact test passed an overflowing leg");
    if (clear_of_receivers(target, sphere)) return fail("overflowing leg accepted");
    if (clear_of_receivers({2e150, 0.0, 0.0}, sphere))
      return fail("coordinate above 1e150 accepted");
    return 0;
  }

  // Random receiver clouds and targets over magnitudes from 1e-200 to 1e160 m,
  // targets placed at random distances from a receiver: never a fast accept
  // that the exact test rejects, and both outcomes occur.
  int never_accepts_a_rejected_target() {
    std::mt19937_64 random(11);
    std::uniform_real_distribution<double> unit(-1.0, 1.0), exponent(-200.0, 160.0);
    std::uniform_int_distribution<int> count(1, 64);
    long accepted = 0, deferred = 0, exact_rejected = 0;
    for (int trial = 0; trial < 20000; ++trial) {
      const double scale = std::pow(10.0, exponent(random));
      const double spread = scale * std::pow(10.0, exponent(random) / 20.0 - 4.0);
      const Point center{scale * unit(random), scale * unit(random), scale * unit(random)};
      std::vector<Point> receivers;
      for (int r = count(random); r > 0; --r)
        receivers.push_back({center[0] + spread * unit(random),
                             center[1] + spread * unit(random),
                             center[2] + spread * unit(random)});
      const ReceiverSphere sphere = sphere_of(receivers);
      for (int k = 0; k < 16; ++k) {
        const Point& base = receivers[static_cast<std::size_t>(k) % receivers.size()];
        const double offset = std::pow(10.0, exponent(random));
        const Point target{base[0] + offset * unit(random),
                           base[1] + offset * unit(random),
                           base[2] + offset * unit(random)};
        if (!std::isfinite(target[0]) || !std::isfinite(target[1]) || !std::isfinite(target[2]))
          continue;
        const bool exact = exact_passes(target, receivers);
        exact_rejected += !exact;
        if (clear_of_receivers(target, sphere)) {
          ++accepted;
          if (!exact) return fail("fast path accepted a target the exact test rejects");
        } else {
          ++deferred;
        }
      }
    }
    std::printf("accepted %ld, deferred %ld, exact rejections %ld\n",
                accepted,
                deferred,
                exact_rejected);
    if (!accepted || !deferred || !exact_rejected) return fail("sweep did not reach every outcome");
    return 0;
  }
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return fail("usage: curf_point_legs_test CHECK");
  const char* check = argv[1];
  if (!std::strcmp(check, "far_targets_clear")) return far_targets_clear();
  if (!std::strcmp(check, "coincident_rejected")) return coincident_rejected();
  if (!std::strcmp(check, "underflow_rejected")) return underflow_rejected();
  if (!std::strcmp(check, "overflow_rejected")) return overflow_rejected();
  if (!std::strcmp(check, "never_accepts_a_rejected_target"))
    return never_accepts_a_rejected_target();
  return fail("unknown check");
}
