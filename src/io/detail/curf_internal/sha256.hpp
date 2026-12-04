// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Streaming SHA-256 shared by the raw writer and the scatterer-table format.
 */
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace curf::internal {
  // Streaming SHA-256 (FIPS 180-4) with fixed storage. Callers add bytes only
  // after they were written successfully.
  struct Sha256 {
    std::array<std::uint32_t, 8> state{0x6a09e667,
                                       0xbb67ae85,
                                       0x3c6ef372,
                                       0xa54ff53a,
                                       0x510e527f,
                                       0x9b05688c,
                                       0x1f83d9ab,
                                       0x5be0cd19};
    std::array<std::uint8_t, 64> pending{};
    std::uint64_t bytes = 0;
    std::size_t used = 0;

    // Compress one 64-byte block. Names follow the standard: k round
    // constants, w message schedule, a..h working variables.
    void block(const std::uint8_t* data) noexcept {
      static constexpr std::uint32_t k[] = {
          0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
          0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
          0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
          0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
          0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
          0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
          0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
          0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
          0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
          0xc67178f2};
      std::array<std::uint32_t, 64> w{};
      for (std::size_t i = 0; i < 16; ++i)
        w[i] = static_cast<std::uint32_t>(data[4 * i]) << 24 |
               static_cast<std::uint32_t>(data[4 * i + 1]) << 16 |
               static_cast<std::uint32_t>(data[4 * i + 2]) << 8 | data[4 * i + 3];
      for (std::size_t i = 16; i < 64; ++i) {
        const std::uint32_t w15 = w[i - 15], w2 = w[i - 2];
        const std::uint32_t s0 = std::rotr(w15, 7) ^ std::rotr(w15, 18) ^ (w15 >> 3);
        const std::uint32_t s1 = std::rotr(w2, 17) ^ std::rotr(w2, 19) ^ (w2 >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
      }
      std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
      std::uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
      for (std::size_t i = 0; i < 64; ++i) {
        const std::uint32_t s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        const std::uint32_t choose = (e & f) ^ (~e & g);
        const std::uint32_t t1 = h + s1 + choose + k[i] + w[i];
        const std::uint32_t s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t t2 = s0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
      }
      state[0] += a;
      state[1] += b;
      state[2] += c;
      state[3] += d;
      state[4] += e;
      state[5] += f;
      state[6] += g;
      state[7] += h;
    }

    void add(const void* value, std::size_t count) noexcept {
      const auto* data = static_cast<const std::uint8_t*>(value);
      bytes += count;
      while (count) {
        const std::size_t size = std::min(count, pending.size() - used);
        std::memcpy(pending.data() + used, data, size);
        used += size;
        data += size;
        count -= size;
        if (used == pending.size()) {
          block(pending.data());
          used = 0;
        }
      }
    }

    // Pad, finish and write the 32-byte digest. Finalizes the state, so call
    // digest() or hex() once.
    void digest(std::array<std::uint8_t, 32>& out) noexcept {
      const std::uint64_t bits = bytes * 8;
      pending[used++] = 0x80;
      if (used > 56) {
        std::fill(pending.begin() + used, pending.end(), 0);
        block(pending.data());
        used = 0;
      }
      std::fill(pending.begin() + used, pending.begin() + 56, 0);
      for (std::size_t i = 0; i < 8; ++i)
        pending[63 - i] = static_cast<std::uint8_t>(bits >> (8 * i));
      block(pending.data());
      for (std::size_t i = 0; i < 32; ++i)
        out[i] = static_cast<std::uint8_t>(state[i / 4] >> (24 - 8 * (i % 4)));
    }

    // The digest as lowercase hex with a terminating NUL; finalizes like digest().
    void hex(char (&out)[65]) noexcept {
      std::array<std::uint8_t, 32> value{};
      digest(value);
      static constexpr char digits[] = "0123456789abcdef";
      for (std::size_t i = 0; i < 32; ++i) {
        out[2 * i] = digits[value[i] >> 4];
        out[2 * i + 1] = digits[value[i] & 15];
      }
      out[64] = '\0';
    }
  };
}  // namespace curf::internal
