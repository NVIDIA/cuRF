// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Swerling RCS power law shared by host and CUDA callers.
 *
 * The host RCS model and the point-scattering kernels draw from the same RNG
 * keys. Logarithm results can differ between host and device math libraries
 * even when the raw random words agree.
 */
#pragma once

#include <cmath>
#include <curf/core/rng.hpp>

#if defined(__CUDACC__)
#define CURF_SCENE_HD __host__ __device__
#else
#define CURF_SCENE_HD
#endif

namespace curf::scene {
  /**
   * The stream key of one target's Swerling draws: root, point_set and
   * target_id, plus coherence_id for the slow models 1 and 3. Host and device
   * callers derive it once per target and draw per transmission with
   * swerling_draw.
   */
  CURF_SCENE_HD inline RngKey swerling_key(RngKey root,
                                           std::uint64_t point_set,
                                           std::uint64_t target_id,
                                           unsigned model,
                                           std::uint64_t coherence_id) noexcept {
    constexpr std::uint64_t kDomainId = 0xe7414f8ede29983aULL;
    // Mix the point namespace and both root words before choosing the
    // coherence or transmission identity. Scheduling indices are not keys.
    const RngKey domain = rng::make_key(point_set, kDomainId, target_id);
    const RngKey low_mix = rng::make_key(root.k0, domain.k0, domain.k1);
    const RngKey high_mix = rng::make_key(root.k1, domain.k1, domain.k0);
    RngKey key{low_mix.k0 ^ high_mix.k1, low_mix.k1 ^ high_mix.k0};
    if (model == 1 || model == 3) key = rng::make_key(key.k0, key.k1, coherence_id);
    return key;
  }

  /** The power factor of `model` (1 to 4) drawn from `key` at transmission_id. */
  CURF_SCENE_HD inline double swerling_draw(RngKey key,
                                            unsigned model,
                                            std::int64_t transmission_id) noexcept {
    if (model == 1 || model == 3) transmission_id = 0;
    // Draw indices zero and one select separate Philox lanes; they are fixed
    // so added queries do not advance another target's stream.
    std::uint32_t word = 0;
    rng::raw(key, {transmission_id, 0, 0}, word);
    const auto u0 = double(rng::open_uniform_from_word(word));
    double power = -::log(u0);
    if (model == 3 || model == 4) {
      rng::raw(key, {transmission_id, 0, 1}, word);
      power = -(::log(u0) + ::log(double(rng::open_uniform_from_word(word)))) / 2;
    }
    return power;
  }

  /**
   * Compute a dimensionless, unit-mean Swerling RCS power factor.
   *
   * Model 0 returns one. Models 1/2 use -log(U0), the exponential power law
   * with two chi-square degrees of freedom. Models 3/4 use
   * -(log(U0) + log(U1))/2, the normalized four-degree power law. Open uniforms
   * keep logarithm inputs away from zero. These are power factors: a complex
   * return uses sqrt(nominal_rcs_sqm * factor), not the factor as a voltage.
   *
   * root, point_set and target_id identify the random stream. Models 1/3 add
   * coherence_id to the key and use counter transmission zero, so every TX in
   * that interval shares one draw. Models 2/4 use transmission_id as the
   * counter and do not use coherence_id. Repeated queries have no draw
   * cursor or block-order dependence. Models 1/3 share their first uniform at
   * matching coherence IDs; models 2/4 share it at matching transmission IDs.
   * Changing between either pair does not create an independent stream.
   *
   * Callers must supply model in [0,4] and a nonnegative transmission_id;
   * coherence_id and nominal RCS are validated by the caller.
   */
  CURF_SCENE_HD inline double swerling_power(RngKey root,
                                             std::uint64_t point_set,
                                             std::uint64_t target_id,
                                             unsigned model,
                                             std::uint64_t coherence_id,
                                             std::int64_t transmission_id) noexcept {
    if (model == 0) return 1;
    return swerling_draw(swerling_key(root, point_set, target_id, model, coherence_id),
                         model,
                         transmission_id);
  }
}  // namespace curf::scene
#undef CURF_SCENE_HD
