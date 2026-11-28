// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Keyed random draws of the vegetation stage: Philox4x32-10 blocks keyed by the seed and
 * a stream, with counters made of semantic indices (bucket, dart, cell, parent, child), never
 * of launch indices, so every draw is independent of the launch configuration.
 */
#pragma once

#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf/core/rng.hpp>

namespace curf::terrain::vegetation {
  enum class RandomStream : std::uint64_t {
    height_field = 1,
    stand_darts = 2,
    edge_darts = 3,
    riparian_darts = 4,
    crown = 5,
    crown_edge = 6,
    hedgerow = 7,
    isolated = 8,
    canopy_gain_tree = 9,    // canopy_gain per-tree normal, keyed by the instance id
    canopy_gain_clump = 10,  // canopy_gain clump-lattice normals, by instance id and node
  };

  // Philox key of a stream: rng::make_key(seed, kNamespace, stream).
  inline std::uint64_t stream_key(std::uint64_t seed, RandomStream stream) noexcept {
    constexpr std::uint64_t kNamespace = 0x4b8f2bb652eaee2eULL;
    return rng::make_key(seed, kNamespace, static_cast<std::uint64_t>(stream)).k0;
  }

  __device__ inline rng::Words draw_block(std::uint64_t key,
                                          std::uint32_t c0,
                                          std::uint32_t c1,
                                          std::uint32_t c2,
                                          std::uint32_t c3) {
    return rng::philox4x32_10({{c0, c1, c2, c3}}, key);
  }

  // [0, 1) with 24 random bits.
  __device__ inline double uniform(std::uint32_t word) {
    return static_cast<double>(word >> 8) * 0x1p-24;
  }

  // (0, 1), never an endpoint.
  __device__ inline double open_uniform(std::uint32_t word) {
    return (static_cast<double>(word >> 9) + 0.5) * 0x1p-23;
  }

  // Box-Muller pair of standard normals from two words.
  __device__ inline void normal_pair(std::uint32_t first,
                                     std::uint32_t second,
                                     double& normal0,
                                     double& normal1) {
    const double radius = ::sqrt(-2.0 * ::log(open_uniform(first)));
    const double angle = 2.0 * kPi * uniform(second);
    normal0 = radius * ::cos(angle);
    normal1 = radius * ::sin(angle);
  }

  /**
   * Poisson count of `mean`, at most `cap`, from the blocks (c0, c1, c2, c3_first + k):
   * Knuth's product of uniforms below mean 30, a rounded normal above.
   */
  __device__ inline int poisson_count(double mean,
                                      int cap,
                                      std::uint64_t key,
                                      std::uint32_t c0,
                                      std::uint32_t c1,
                                      std::uint32_t c2,
                                      std::uint32_t c3_first) {
    if (!(mean > 0.0) || cap <= 0) return 0;
    if (mean > 30.0) {
      const rng::Words words = draw_block(key, c0, c1, c2, c3_first);
      double normal0 = 0.0;
      double normal1 = 0.0;
      normal_pair(words.v[0], words.v[1], normal0, normal1);
      const double count = ::floor(mean + ::sqrt(mean) * normal0 + 0.5);
      return count <= 0.0 ? 0 : (count >= cap ? cap : static_cast<int>(count));
    }
    const double limit = ::exp(-mean);
    double product = 1.0;
    int count = 0;
    for (std::uint32_t block = 0;; ++block) {
      const rng::Words words = draw_block(key, c0, c1, c2, c3_first + block);
      for (int lane = 0; lane < 4; ++lane) {
        product *= open_uniform(words.v[lane]);
        if (product <= limit || count == cap) return count;
        ++count;
      }
    }
  }
}  // namespace curf::terrain::vegetation
