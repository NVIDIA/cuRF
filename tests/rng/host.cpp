// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cmath>
#include <cstring>
#include <curf/core/rng.hpp>
#include <iostream>
#include <limits>
#include <utility>

#include "support.hpp"

namespace {
  using namespace curf;
  using namespace curf::rng;

  void known_answers() {
    for (const auto& answer : rng_test::kKnownAnswers)
      test::require(rng_test::equal(philox4x32_10(answer.counter, answer.key), answer.result),
                    "Philox does not match the primary Random123 known-answer vector");
    // The zero keyed tuple uses exactly the primary zero counter/key vector.
    for (std::uint64_t lane = 0; lane < 4; ++lane) {
      std::uint32_t word = 0;
      test::require(raw({0, 0}, {0, 0, lane}, word), "zero keyed tuple failed");
      test::require(word == rng_test::kKnownAnswers[0].result.v[lane],
                    "keyed output lane selection differs from the primary vector");
    }
  }
  void boundaries() {
    DrawIndex index{7, 8, 9};
    const auto old = index;
    test::require(!make_index(-1, 0, 0, index) && !make_index(0, kMaxCarrierIndex + 1, 0, index) &&
                      !make_index(0, 0, kMaxDrawIndex + 1, index),
                  "RNG identity overflow was accepted");
    test::require(index.transmission_id == old.transmission_id &&
                      index.carrier_index == old.carrier_index &&
                      index.draw_index == old.draw_index,
                  "failed index check changed the output");
    test::require(make_index(std::numeric_limits<std::int64_t>::max(),
                             kMaxCarrierIndex,
                             kMaxDrawIndex,
                             index),
                  "maximum supported RNG identity was rejected");
    Words counter{};
    std::uint32_t lane = 0;
    test::require(counter_for({0, 0x0123456789abcdefULL}, index, counter, lane),
                  "maximum counter failed");
    test::require(
        rng_test::equal(counter, {{0x76543210U, 0x7edcba98U, 0xffffffffU, 0xffffffffU}}) &&
            lane == 3,
        "counter boundary, whitening, or lane mapping is wrong");
    const auto saved_counter = counter;
    const auto saved_lane = lane;
    test::require(!counter_for({0, 0}, {-1, 0, 0}, counter, lane) &&
                      rng_test::equal(counter, saved_counter) && lane == saved_lane,
                  "invalid counter changed outputs");
    std::uint32_t word = 0x13579bdf;
    float value = 123.0f;
    test::require(!raw({0, 0}, {0, 0, kMaxDrawIndex + 1}, word) && word == 0x13579bdf,
                  "invalid raw draw changed output");
    test::require(!uniform({0, 0}, {-1, 0, 0}, value) && value == 123.0f &&
                      !normal({0, 0}, {0, 0, kMaxDrawIndex + 1}, value) && value == 123.0f,
                  "invalid floating draw changed output");
    test::require(uniform_from_word(0) == 0.0f && uniform_from_word(0xffffffffU) == 1.0f - 0x1p-24f,
                  "uniform endpoints are wrong");
    test::require(open_uniform_from_word(0) == 0x1p-24f &&
                      open_uniform_from_word(0xffffffffU) == 1.0f - 0x1p-24f,
                  "open uniform rounded to zero or one");
    const auto key = make_key(~std::uint64_t{0}, ~std::uint64_t{0}, ~std::uint64_t{0});
    for (std::uint64_t draw : {std::uint64_t{0}, std::uint64_t{2}, kMaxDrawIndex - 1}) {
      float even = 0.0f;
      float odd = 0.0f;
      index.draw_index = draw;
      test::require(normal_pair(key, index, even, odd) && std::isfinite(even) && std::isfinite(odd),
                    "normal pair failed at a draw boundary");
      test::require(normal(key, index, value) && value == even,
                    "even normal pair identity changed");
      ++index.draw_index;
      test::require(normal(key, index, value) && value == odd, "odd normal pair identity changed");
      even = 7.0f;
      odd = 8.0f;
      test::require(!normal_pair(key, index, even, odd) && even == 7.0f && odd == 8.0f,
                    "odd normal_pair input was accepted or changed outputs");
    }
  }
  void namespaces() {
    NamespaceRegistry registry;
    test::ok(NamespaceRegistry::create(3, registry));
    std::uint64_t a = 0;
    std::uint64_t b = 0;
    test::ok(registry.register_namespace("receiver/noise", 14, a));
    test::ok(registry.register_namespace("target/fluctuation", 18, b));
    auto first = make_key(7, a, 11);
    std::uint64_t rejected = 123;
    const auto duplicate = registry.register_namespace("receiver/noise", 14, rejected);
    test::require(duplicate.code == StatusCode::invalid_argument && rejected == 123 &&
                      std::strstr(duplicate.message, "already declared") != nullptr,
                  "duplicate namespace failed without a clear, atomic rejection");
    NamespaceRegistry reversed;
    test::ok(NamespaceRegistry::create(3, reversed));
    std::uint64_t reverse_b = 0;
    std::uint64_t reverse_a = 0;
    test::ok(reversed.register_namespace("target/fluctuation", 18, reverse_b));
    test::ok(reversed.register_namespace("receiver/noise", 14, reverse_a));
    test::require(a == reverse_a && b == reverse_b, "namespace IDs depend on registration order");
    std::uint64_t c = 0;
    test::ok(registry.register_namespace("unrelated/plugin", 16, c));
    auto second = make_key(7, a, 11);
    test::require(first.k0 == second.k0 && first.k1 == second.k1,
                  "a new namespace shifted an existing key");
    test::require(
        registry.register_namespace("fourth", 6, rejected).code == StatusCode::work_limit &&
            rejected == 123 && registry.size() == 3,
        "registry capacity was exceeded");
    test::require(
        NamespaceRegistry::create(kMaxNamespaces + 1, registry).code == StatusCode::work_limit &&
            registry.size() == 3 && registry.capacity() == 3,
        "invalid create changed an existing registry");
    const char embedded[] = {'a', 0, 'b'};
    test::require(
        registry.register_namespace(embedded, 3, rejected).code == StatusCode::invalid_argument &&
            registry.register_namespace(nullptr, 1, rejected).code ==
                StatusCode::invalid_argument &&
            registry.register_namespace("", 0, rejected).code == StatusCode::invalid_argument &&
            registry.register_namespace("a", kMaxNamespaceBytes + 1, rejected).code ==
                StatusCode::invalid_argument,
        "invalid namespace bytes were accepted");
    NamespaceRegistry moved = std::move(registry);
    test::require(moved.size() == 3 && registry.capacity() == 0 && registry.size() == 0,
                  "registry move lost records or kept stale state");
    test::require(
        registry.register_namespace("a", 1, rejected).code == StatusCode::invalid_argument,
        "empty moved-from registry accepted a declaration");
    NamespaceRegistry zero;
    test::ok(NamespaceRegistry::create(0, zero));
    test::require(zero.register_namespace("a", 1, rejected).code == StatusCode::work_limit,
                  "zero-capacity registry accepted a declaration");
    NamespaceRegistry maximum;
    test::ok(NamespaceRegistry::create(kMaxNamespaces, maximum));
    std::array<char, kMaxNamespaceBytes> longest{};
    longest.fill('x');
    test::ok(maximum.register_namespace(longest.data(), longest.size(), c));
    test::require(c == namespace_hash(longest.data(), longest.size()),
                  "maximum name was truncated");
  }
  void identity_order() {
    std::array<std::uint32_t, 1024> baseline{};
    for (std::size_t i = 0; i < baseline.size(); ++i) {
      const auto value = rng_test::sample(i);
      test::require(raw(value.key, value.index, baseline[i]), "semantic baseline draw failed");
    }
    for (std::size_t reverse = baseline.size(); reverse > 0; --reverse) {
      const auto i = reverse - 1;
      const auto value = rng_test::sample(i);
      std::uint32_t word = 0;
      test::require(raw(value.key, value.index, word) && word == baseline[i],
                    "reordered entity or transmission changed the draw");
      if (i + 193 < baseline.size())
        test::require(word == baseline[i + 193], "repeated halo identity changed the draw");
    }
    // Full-width key identities must not be truncated to 32 bits.
    const auto base = make_key(1, 2, 3);
    for (const auto changed : {make_key(1 + (std::uint64_t{1} << 32), 2, 3),
                               make_key(1, 2 + (std::uint64_t{1} << 32), 3),
                               make_key(1, 2, 3 + (std::uint64_t{1} << 32))})
      test::require(base.k0 != changed.k0 || base.k1 != changed.k1,
                    "key hash discarded high identity bits");
  }
  struct Moments {
    double sum = 0;
    double square = 0;
    void add(float value) {
      sum += value;
      square += static_cast<double>(value) * value;
    }
    double mean(std::size_t n) const { return sum / static_cast<double>(n); }
    double variance(std::size_t n) const {
      const auto average = mean(n);
      return square / static_cast<double>(n) - average * average;
    }
  };
  void statistics() {
    // Fixed bounds: N=262144; uniform mean error <=0.003,
    // variance error <=0.002; normal mean <=0.015, variance error <=0.025;
    // each namespace/entity/transmission/carrier cross correlation <=0.015.
    constexpr std::size_t count = 262144;
    const auto key = make_key(0x76543210fedcba98ULL, namespace_hash("statistical", 11), 100);
    const auto other_namespace =
        make_key(0x76543210fedcba98ULL, namespace_hash("independent", 11), 100);
    const auto other_entity =
        make_key(0x76543210fedcba98ULL, namespace_hash("statistical", 11), 101);
    Moments uniform_moments;
    Moments normal_moments;
    std::array<Moments, 4> independent_moments{};
    std::array<double, 4> products{};
    for (std::size_t i = 0; i < count; ++i) {
      const DrawIndex index{1234567890123LL, 19, i};
      float u = 0;
      float n = 0;
      test::require(
          uniform(key, index, u) && normal(key, index, n) && u >= 0 && u < 1 && std::isfinite(n),
          "statistical draw was invalid");
      uniform_moments.add(u);
      normal_moments.add(n);
      std::array<float, 4> values{};
      test::require(
          uniform(other_namespace, index, values[0]) && uniform(other_entity, index, values[1]) &&
              uniform(key, {index.transmission_id + 1, index.carrier_index, i}, values[2]) &&
              uniform(key, {index.transmission_id, index.carrier_index + 1, i}, values[3]),
          "independence draw was invalid");
      for (std::size_t j = 0; j < values.size(); ++j) {
        independent_moments[j].add(values[j]);
        products[j] += static_cast<double>(u) * values[j];
      }
    }
    const auto mean = uniform_moments.mean(count);
    const auto variance = uniform_moments.variance(count);
    test::require(std::abs(mean - 0.5) <= 0.003 && std::abs(variance - 1.0 / 12.0) <= 0.002,
                  "uniform moments exceed the predeclared bounds");
    test::require(std::abs(normal_moments.mean(count)) <= 0.015 &&
                      std::abs(normal_moments.variance(count) - 1.0) <= 0.025,
                  "normal moments exceed the predeclared bounds");
    for (std::size_t j = 0; j < products.size(); ++j) {
      const auto covariance = products[j] / count - mean * independent_moments[j].mean(count);
      const auto correlation =
          covariance / std::sqrt(variance * independent_moments[j].variance(count));
      test::require(std::abs(correlation) <= 0.015,
                    "semantic streams exceed the predeclared correlation bound");
    }
    std::cout << "uniform mean=" << mean << " variance=" << variance
              << "; normal mean=" << normal_moments.mean(count)
              << " variance=" << normal_moments.variance(count) << '\n';
  }
}  // namespace
int main() {
  return test::run([] {
    known_answers();
    boundaries();
    namespaces();
    identity_order();
    statistics();
  });
}
