// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief What the model source must define. DO NOT EDIT.
 *
 * The model is src/model.cu, with its parameters in src/parameters.def and
 * its State in src/state.hpp. Those three files are yours; this one, the
 * cuRF side (mechanism.cu) and the check tool (tests/model_dump.cu) are
 * not. The model may include CUDA, but not cuRF.
 */
#pragma once

#include <cuda_runtime.h>

#include "model_types.hpp"
#include "state.hpp"

namespace plugin_model {
  /**
   * Build the State once from the parameters. It runs with the run's CUDA
   * device current, so it may allocate device memory with cudaMalloc and
   * copy tables to it with cudaMemcpy. May throw std::exception.
   */
  State make_state(const Parameters& parameters);

  /** Free what make_state allocated. Called once, when the run ends. */
  void destroy_state(State& state) noexcept;

  /**
   * Queue, on `stream`, the kernels that fill the scatterers of every
   * transmission of one block, and return how many scatterers each
   * transmission has (the same number for all of them). The number must be
   * known here, on the host, before any kernel runs. Return a number above
   * out.capacity, without launching, when the model needs more rows than
   * max_scatterers allows; the run then stops with an error.
   *
   * `block` is on the host: use it for the count and for kernel arguments.
   * `device_transmissions` holds the same block.transmission_count rows in
   * device memory, and out.rows is device memory: only kernels may read or
   * write them. Scatterer i of transmission t is out.rows[t * out.capacity + i].
   *
   * Rules:
   * - Launch every kernel on `stream` and do not wait for it: no
   *   cudaStreamSynchronize, cudaDeviceSynchronize or blocking cudaMemcpy.
   * - Pass parameters to a kernel by value, in a struct of plain numbers.
   * - The same transmission must get the same scatterers whenever it appears:
   *   depend on the absolute time (epoch_gps_ns and time_s), not on the row.
   * - Scatterer i is the same physical scatterer in every transmission.
   * - Draw random numbers from `seed` only.
   * - May throw std::exception; the run then stops with the message.
   */
  std::size_t generate(const Parameters& parameters,
                       const State& state,
                       std::uint64_t seed,
                       const Block& block,
                       const Transmission* device_transmissions,
                       const Output& out,
                       cudaStream_t stream);
}  // namespace plugin_model
