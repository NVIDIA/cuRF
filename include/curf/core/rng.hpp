// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Counter-based keyed random numbers (Philox4x32-10) for host and CUDA.
 *
 * A draw is a pure function of (RngKey, DrawIndex), so results do not depend
 * on launch shape or device. Keys come from a run seed, a hashed namespace
 * name and an entity ID.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/types.hpp>
#include <curf/sdk/version.hpp>
#include <memory>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define CURF_RNG_HD __host__ __device__
#else
#define CURF_RNG_HD
#endif

namespace curf::rng {

  /** Largest DrawIndex::draw_index. */
  inline constexpr std::uint64_t kMaxDrawIndex = (std::uint64_t{1} << 34) - 1;
  /** Largest carrier index make_index accepts. */
  inline constexpr std::uint64_t kMaxCarrierIndex = 0xffffffffULL;
  /** Largest NamespaceRegistry capacity. */
  inline constexpr std::size_t kMaxNamespaces = 4096;
  /** Longest namespace name, in bytes. */
  inline constexpr std::size_t kMaxNamespaceBytes = 255;

  /**
   * Position of one draw within a key's stream. Every field is a semantic
   * identity, not a launch index. A negative transmission is never valid.
   * Checked functions below leave their outputs unchanged when they return
   * false.
   */
  struct DrawIndex {
    std::int64_t transmission_id;
    std::uint32_t carrier_index;
    std::uint64_t draw_index;  ///< At most kMaxDrawIndex; bits 0-1 pick the Philox output lane.
  };

  /** One Philox4x32 counter or output block. */
  struct Words {
    std::uint32_t v[4];  ///< Counter or output lanes 0 to 3.
  };

  /** A key and draw index, naming one draw. */
  struct Sample {
    RngKey key;
    DrawIndex index;
  };

  /**
   * FNV-1a-64: offset 0xcbf29ce484222325, prime 0x100000001b3. Hashes each
   * unsigned name byte, without a terminator; arithmetic is modulo 2^64.
   */
  CURF_RNG_HD constexpr std::uint64_t namespace_hash(const char* name, std::size_t bytes) noexcept;

  /**
   * Derives a stream key. M(x): x ^= x>>30; x *= 0xbf58476d1ce4e5b9;
   * x ^= x>>27; x *= 0x94d049bb133111eb; x ^= x>>31, all modulo 2^64.
   * k0 = M(M(M(seed ^ 0x243f6a8885a308d3) ^ namespace_id) ^ entity_id).
   * k1 = M(M(M(seed ^ 0x13198a2e03707344) ^ namespace_id) ^ entity_id).
   * All three input identities are full-width unsigned 64-bit values.
   */
  CURF_RNG_HD constexpr RngKey make_key(std::uint64_t run_seed,
                                        std::uint64_t namespace_id,
                                        std::uint64_t entity_id) noexcept;

  /** True for a nonnegative transmission and a draw index <= kMaxDrawIndex. */
  CURF_RNG_HD constexpr bool valid(DrawIndex index) noexcept;
  /**
   * Builds a DrawIndex; false for a negative transmission, a carrier above
   * kMaxCarrierIndex or a draw above kMaxDrawIndex.
   */
  CURF_RNG_HD constexpr bool make_index(std::int64_t transmission_id,
                                        std::uint64_t carrier_index,
                                        std::uint64_t draw_index,
                                        DrawIndex& output) noexcept;

  /**
   * Raw Philox4x32-10 block. The key's low/high 32 bits are key lanes 0/1.
   * Every counter and key value is accepted.
   */
  CURF_RNG_HD inline Words philox4x32_10(Words counter, std::uint64_t key) noexcept;

  /**
   * Philox counter and output lane of one draw.
   * c0 = uint32(transmission) XOR uint32(key.k1).
   * c1 = uint32(uint64(transmission)>>32) XOR uint32(key.k1>>32).
   * c2 = carrier_index; c3 = uint32(draw_index>>2).
   * Philox uses key.k0; lane = draw_index & 3. Counter packing is injective
   * within one RngKey. Carrier <= 2^32-1; draw <= 2^34-1; tx in [0,2^63-1].
   * False for an invalid index.
   */
  CURF_RNG_HD constexpr bool counter_for(RngKey key,
                                         DrawIndex index,
                                         Words& counter,
                                         std::uint32_t& lane) noexcept;
  /** One raw 32-bit word; false for an invalid index. */
  CURF_RNG_HD inline bool raw(RngKey key, DrawIndex index, std::uint32_t& output) noexcept;

  /** Uniform: float(word>>8) * 2^-24, in [0,1), with 24 random bits. */
  CURF_RNG_HD inline float uniform_from_word(std::uint32_t word) noexcept;

  /**
   * Open uniform: (float(word>>9) + 0.5f) * 2^-23, in [2^-24,1-2^-24].
   * The 23-bit midpoint construction cannot round to either endpoint 0 or 1.
   */
  CURF_RNG_HD inline float open_uniform_from_word(std::uint32_t word) noexcept;
  /** uniform_from_word of the raw draw; false for an invalid index. */
  CURF_RNG_HD inline bool uniform(RngKey key, DrawIndex index, float& output) noexcept;

  /**
   * Box-Muller on open uniforms u0, u1 from raw draws 2*p and 2*p+1, with
   * radius = sqrt(-2 ln u0): normal draw 2*p is radius*cos(2*pi*u1) and draw
   * 2*p+1 is radius*sin(2*pi*u1). Normal and uniform draws share raw draw
   * indices, so use a separate namespace for independent distributions. Raw
   * words and uniforms are bit-exact across host and device; the float
   * transcendentals may differ slightly. normal_pair requires an even
   * draw_index and returns both members; false otherwise or for an invalid
   * index.
   */
  CURF_RNG_HD inline bool normal_pair(RngKey key,
                                      DrawIndex even_index,
                                      float& even,
                                      float& odd) noexcept;
  /** The member of normal_pair that `index` selects; false for an invalid index. */
  CURF_RNG_HD inline bool normal(RngKey key, DrawIndex index, float& output) noexcept;

  /**
   * Setup-time registry of namespace names (1..255 non-NUL bytes, up to 4096
   * entries). create() reserves all storage, so registering never allocates.
   * Duplicate names and distinct names with equal hashes are rejected.
   * Callers serialize mutations. Move-only.
   */
  class CURF_CORE_EXPORT NamespaceRegistry {
   public:
    NamespaceRegistry() noexcept;
    ~NamespaceRegistry();
    /// @{
    /** Moves the registered names; `other` becomes empty. Assignment releases the current one
     * first. */
    NamespaceRegistry(NamespaceRegistry&& other) noexcept;
    NamespaceRegistry& operator=(NamespaceRegistry&& other) noexcept;
    /// @}
    NamespaceRegistry(const NamespaceRegistry&) = delete;
    NamespaceRegistry& operator=(const NamespaceRegistry&) = delete;

    /** Reserves `capacity` entries; a capacity above kMaxNamespaces is work_limit. */
    static Status create(std::size_t capacity, NamespaceRegistry& output) noexcept;
    /**
     * Registers `bytes` bytes of `name` and returns its namespace_hash as the
     * ID. An uncreated registry, a null, empty, overlong or NUL-containing
     * name, a duplicate or a hash collision is invalid_argument; a full
     * registry is work_limit.
     */
    Status register_namespace(const char* name,
                              std::size_t bytes,
                              std::uint64_t& namespace_id) noexcept;
    /** Registered names. */
    std::size_t size() const noexcept;
    /** Reserved entries; 0 before create. */
    std::size_t capacity() const noexcept;

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
  };
}  // namespace curf::rng

namespace curf::rng {
  namespace detail {
    CURF_RNG_HD constexpr std::uint64_t mix64(std::uint64_t value) noexcept {
      value ^= value >> 30;
      value *= 0xbf58476d1ce4e5b9ULL;
      value ^= value >> 27;
      value *= 0x94d049bb133111ebULL;
      return value ^ (value >> 31);
    }

    // High 32 bits of the 64-bit product.
    CURF_RNG_HD inline std::uint32_t multiply_high(std::uint32_t left,
                                                   std::uint32_t right) noexcept {
#if defined(__CUDA_ARCH__)
      return __umulhi(left, right);
#else
      return static_cast<std::uint32_t>((static_cast<std::uint64_t>(left) * right) >> 32);
#endif
    }
  }  // namespace detail

  CURF_RNG_HD constexpr std::uint64_t namespace_hash(const char* name, std::size_t bytes) noexcept {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < bytes; ++i) {
      hash ^= static_cast<unsigned char>(name[i]);
      hash *= 0x100000001b3ULL;
    }
    return hash;
  }

  CURF_RNG_HD constexpr RngKey make_key(std::uint64_t run_seed,
                                        std::uint64_t namespace_id,
                                        std::uint64_t entity_id) noexcept {
    return {detail::mix64(
                detail::mix64(detail::mix64(run_seed ^ 0x243f6a8885a308d3ULL) ^ namespace_id) ^
                entity_id),
            detail::mix64(
                detail::mix64(detail::mix64(run_seed ^ 0x13198a2e03707344ULL) ^ namespace_id) ^
                entity_id)};
  }

  CURF_RNG_HD constexpr bool valid(DrawIndex index) noexcept {
    return index.transmission_id >= 0 && index.draw_index <= kMaxDrawIndex;
  }

  CURF_RNG_HD constexpr bool make_index(std::int64_t transmission_id,
                                        std::uint64_t carrier_index,
                                        std::uint64_t draw_index,
                                        DrawIndex& output) noexcept {
    if (transmission_id < 0 || carrier_index > kMaxCarrierIndex || draw_index > kMaxDrawIndex)
      return false;
    output = {transmission_id, static_cast<std::uint32_t>(carrier_index), draw_index};
    return true;
  }

  CURF_RNG_HD inline Words philox4x32_10(Words counter, std::uint64_t key) noexcept {
    auto key0 = static_cast<std::uint32_t>(key);
    auto key1 = static_cast<std::uint32_t>(key >> 32);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int round = 0; round < 10; ++round) {
      const std::uint32_t high0 = detail::multiply_high(0xd2511f53U, counter.v[0]);
      const std::uint32_t high1 = detail::multiply_high(0xcd9e8d57U, counter.v[2]);
      const std::uint32_t low0 = 0xd2511f53U * counter.v[0];
      const std::uint32_t low1 = 0xcd9e8d57U * counter.v[2];
      counter = {{high1 ^ counter.v[1] ^ key0, low1, high0 ^ counter.v[3] ^ key1, low0}};
      key0 += 0x9e3779b9U;
      key1 += 0xbb67ae85U;
    }
    return counter;
  }

  CURF_RNG_HD constexpr bool counter_for(RngKey key,
                                         DrawIndex index,
                                         Words& counter,
                                         std::uint32_t& lane) noexcept {
    if (!valid(index)) return false;
    const auto transmission = static_cast<std::uint64_t>(index.transmission_id);
    counter = {
        {static_cast<std::uint32_t>(transmission) ^ static_cast<std::uint32_t>(key.k1),
         static_cast<std::uint32_t>(transmission >> 32) ^ static_cast<std::uint32_t>(key.k1 >> 32),
         index.carrier_index,
         static_cast<std::uint32_t>(index.draw_index >> 2)}};
    lane = static_cast<std::uint32_t>(index.draw_index & 3);
    return true;
  }

  CURF_RNG_HD inline bool raw(RngKey key, DrawIndex index, std::uint32_t& output) noexcept {
    Words counter{};
    std::uint32_t lane = 0;
    if (!counter_for(key, index, counter, lane)) return false;
    output = philox4x32_10(counter, key.k0).v[lane];
    return true;
  }

  CURF_RNG_HD inline float uniform_from_word(std::uint32_t word) noexcept {
    return static_cast<float>(word >> 8) * 0x1p-24f;
  }

  CURF_RNG_HD inline float open_uniform_from_word(std::uint32_t word) noexcept {
    return (static_cast<float>(word >> 9) + 0.5f) * 0x1p-23f;
  }

  CURF_RNG_HD inline bool uniform(RngKey key, DrawIndex index, float& output) noexcept {
    std::uint32_t word = 0;
    if (!raw(key, index, word)) return false;
    output = uniform_from_word(word);
    return true;
  }

  CURF_RNG_HD inline bool normal_pair(RngKey key,
                                      DrawIndex even_index,
                                      float& even,
                                      float& odd) noexcept {
    if (!valid(even_index) || (even_index.draw_index & 1) != 0) return false;
    Words counter{};
    std::uint32_t lane = 0;
    // An even draw selects lanes 0/1 or 2/3. The pair never crosses a counter.
    if (!counter_for(key, even_index, counter, lane)) return false;
    const Words words = philox4x32_10(counter, key.k0);
    const float radial_uniform = open_uniform_from_word(words.v[lane]);
    const float angular_uniform = open_uniform_from_word(words.v[lane + 1]);
    constexpr float two_pi = 0x1.921fb6p+2f;
#if defined(__CUDA_ARCH__)
    const float radius = ::sqrtf(-2.0f * ::logf(radial_uniform));
    float sine = 0.0f;
    float cosine = 0.0f;
    ::sincosf(two_pi * angular_uniform, &sine, &cosine);
#else
    const float radius = std::sqrt(-2.0f * std::log(radial_uniform));
    const float angle = two_pi * angular_uniform;
    const float sine = std::sin(angle);
    const float cosine = std::cos(angle);
#endif
    even = radius * cosine;
    odd = radius * sine;
    return true;
  }

  CURF_RNG_HD inline bool normal(RngKey key, DrawIndex index, float& output) noexcept {
    if (!valid(index)) return false;
    const bool odd_lane = (index.draw_index & 1) != 0;
    index.draw_index &= ~std::uint64_t{1};
    float even = 0.0f;
    float odd = 0.0f;
    if (!normal_pair(key, index, even, odd)) return false;
    output = odd_lane ? odd : even;
    return true;
  }
}  // namespace curf::rng

#undef CURF_RNG_HD
