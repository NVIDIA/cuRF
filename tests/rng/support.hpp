// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <curf/core/rng.hpp>

#include "../core/test_support.hpp"

namespace rng_test {
  struct KnownAnswer {
    curf::rng::Words counter;
    std::uint64_t key;
    curf::rng::Words result;
  };
  // Primary data: Random123 tests/kat_vectors, Philox4x32 with ten rounds.
  // https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors
  inline constexpr std::array<KnownAnswer, 3> kKnownAnswers{{
      {{{0, 0, 0, 0}}, 0, {{0x6627e8d5U, 0xe169c58dU, 0xbc57ac4cU, 0x9b00dbd8U}}},
      {{{0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU}},
       0xffffffffffffffffULL,
       {{0x408f276dU, 0x41c83b0eU, 0xa20bc7c6U, 0x6d5451fdU}}},
      {{{0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U}},
       0x299f31d0a4093822ULL,
       {{0xd16cfe09U, 0x94fdccebU, 0x5001e420U, 0x24126ea1U}}},
  }};
  inline bool equal(curf::rng::Words left, curf::rng::Words right) noexcept {
    for (int i = 0; i < 4; ++i)
      if (left.v[i] != right.v[i]) return false;
    return true;
  }
  inline curf::rng::Sample sample(std::size_t element) {
    using namespace curf::rng;
    const auto identity = static_cast<std::uint64_t>(element);
    // IDs include high bits and noncontiguous transmissions. Repeated entries
    // every 193 elements model repeated evaluation of one halo identity.
    const auto semantic = identity % 193;
    return {make_key(0x1020304050607080ULL,
                     namespace_hash("test/noise", 10),
                     0xfedcba9800000000ULL + semantic * 17),
            {static_cast<std::int64_t>((std::uint64_t{1} << 50) + semantic * 23),
             static_cast<std::uint32_t>(0x80000000ULL + semantic * 13),
             (std::uint64_t{1} << 33) + semantic * 11}};
  }
}  // namespace rng_test
