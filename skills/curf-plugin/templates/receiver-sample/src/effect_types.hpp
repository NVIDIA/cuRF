// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Types shared by the effect model, the cuRF side and the check tool. DO NOT EDIT.
 *
 * Included by model.hpp.
 */
#pragma once

#include <cstdint>

#include "parameters.hpp"

// apply_sample() is compiled twice: for the GPU, inside the plug-in's kernel,
// and for the host, inside the check tool.
#ifdef __CUDACC__
#define PLUGIN_MODEL_DEVICE __host__ __device__
#else
#define PLUGIN_MODEL_DEVICE
#endif

namespace plugin_model {
  /** One complex receiver sample, in sqrt(W). */
  struct Sample {
    float re, im;
  };

  /** Where a sample sits. */
  struct SampleContext {
    std::int32_t channel;  ///< receive channel, from 0
    std::int64_t pulse;    ///< receive window (pulse) index on the receiver's timeline
    std::int32_t sample;   ///< fast-time sample within the window, from 0
    double time_s;         ///< time of this sample after the window's reference time
    std::uint64_t seed;    ///< the seed parameter
  };

  /**
   * What cuRF records about a signal stream and later effects rely on.
   * describe_output() returns the values that hold after the effect.
   */
  struct SignalStatistics {
    double noise_power;         ///< complex noise variance of one sample, W (sqrt(W) squared)
    double noise_bandwidth_hz;  ///< bandwidth that turns a noise density into noise_power
    double quantization_step;   ///< LSB per rail in sqrt(W); 0 for continuous samples
    double sample_rate_hz;      ///< input only: the sample rate; an effect cannot change it
    bool proper_noise;          ///< I and Q noise have equal variance and no correlation
    bool complex_linear;        ///< every map so far is a complex gain or phase
    bool dc_free;               ///< no deterministic DC offset has been added
  };
}  // namespace plugin_model
