// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief YOUR FILE: the scatterer model and its CUDA kernel. Write this file whole.
 *
 * It must define plugin_model::make_state(), destroy_state() and generate(),
 * as model.hpp declares them. The version here is the placeholder the
 * template ships with: a line of point scatterers with seeded random phase,
 * computed by a kernel, ported from original/model.py. Replace all of it with
 * your own kernel and the function that launches it.
 */
#include <cmath>
#include <stdexcept>

#include "model.hpp"

namespace plugin_model {
  namespace {
    // What the kernel needs, as plain numbers passed by value.
    struct LineArguments {
      double first_range_m, spacing_m, speed_m_s, magnitude;
      double block_offset_s;  // block epoch minus the reference epoch, s
      std::uint64_t seed;
      std::size_t count, capacity, transmission_count;
      bool follow_platform;
    };

    // SplitMix64: the same integer arithmetic as original/model.py.
    __device__ std::uint64_t splitmix64(std::uint64_t value) {
      value += 0x9e3779b97f4a7c15ull;
      value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
      value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
      return value ^ (value >> 31);
    }

    // One thread per (transmission, scatterer).
    __global__ void line_kernel(const Transmission* transmissions,
                                Scatterer* rows,
                                LineArguments arguments) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= arguments.transmission_count * arguments.count) return;
      const std::size_t t = index / arguments.count, i = index % arguments.count;
      const Transmission& transmission = transmissions[t];
      Scatterer& scatterer = rows[t * arguments.capacity + i];

      const double elapsed_s = arguments.block_offset_s + transmission.time_s;
      scatterer.position_m[0] = arguments.first_range_m +
                                static_cast<double>(i) * arguments.spacing_m +
                                arguments.speed_m_s * elapsed_s;
      scatterer.position_m[1] = 0;
      scatterer.position_m[2] = 0;
      scatterer.velocity_m_s[0] = arguments.speed_m_s;
      scatterer.velocity_m_s[1] = 0;
      scatterer.velocity_m_s[2] = 0;
      if (arguments.follow_platform)
        for (int axis = 0; axis < 3; ++axis) {
          scatterer.position_m[axis] += transmission.position_m[axis];
          scatterer.velocity_m_s[axis] += transmission.velocity_m_s[axis];
        }
      const double unit = static_cast<double>(splitmix64(arguments.seed + i) >> 11) * 0x1.0p-53;
      const double phase = 6.283185307179586476925286766559 * unit;
      scatterer.amplitude[0] = arguments.magnitude * cos(phase);
      scatterer.amplitude[1] = arguments.magnitude * sin(phase);
    }
  }  // namespace

  State make_state(const Parameters&) { return {}; }

  void destroy_state(State&) noexcept {}

  std::size_t generate(const Parameters& parameters,
                       const State&,
                       std::uint64_t seed,
                       const Block& block,
                       const Transmission* device_transmissions,
                       const Output& out,
                       cudaStream_t stream) {
    const std::size_t count = static_cast<std::size_t>(parameters.count);
    if (count > out.capacity) return count;
    const std::size_t threads = block.transmission_count * count;
    if (threads == 0) return count;

    LineArguments arguments{};
    arguments.first_range_m = parameters.first_range_m;
    arguments.spacing_m = parameters.spacing_m;
    arguments.speed_m_s = parameters.speed_m_s;
    arguments.magnitude = std::sqrt(parameters.rcs_sqm);
    // Time is counted from a fixed reference, not from the block, so a
    // transmission gets the same scatterers in every block it appears in.
    arguments.block_offset_s =
        static_cast<double>(block.epoch_gps_ns - parameters.reference_epoch_gps_ns) * 1.0e-9;
    arguments.seed = seed;
    arguments.count = count;
    arguments.capacity = out.capacity;
    arguments.transmission_count = block.transmission_count;
    arguments.follow_platform = parameters.follow_platform == 1;

    const unsigned blocks = static_cast<unsigned>((threads + 255) / 256);
    line_kernel<<<blocks, 256, 0, stream>>>(device_transmissions, out.rows, arguments);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return count;
  }
}  // namespace plugin_model
