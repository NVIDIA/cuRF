// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include "common/graph.hpp"
#include "common/sar_scene.hpp"

/// @brief Advance the ground region; fresh rows deliberately contain only post-scroll pulses.
int main(int argc, char** argv) {
  return curf_example::run(argc, argv, [](auto& scene) {
    curf_example::Accumulator owner(scene.grid(), scene.config, scene.stream.value);
    const auto old = scene.batch(0, 6), incoming = scene.batch(6, 6);
    scene.add(owner, old);
    scene.form(old, scene.grid(), scene.reference_image.data());
    owner.scroll_rows(2, scene.stream.value);
    const auto out = scene.matrix(scene.image.data(), scene.rows, scene.columns);
    curf_example::check(cudaStreamSynchronize(scene.stream.value));
    constexpr int replays = 2;
    {
      const curf_example::Graph graph(scene.stream.value, [&] {
        if (curf_backprojection_accumulator_reset(owner.native_handle(),
                                                  scene.stream.value,
                                                  nullptr) != CURF_ERROR_NOT_SUPPORTED)
          throw std::runtime_error("Captured reset changed post-scroll admission");
        try {
          scene.subtract(owner, old);
          throw std::runtime_error("Captured subtraction was admitted after scrolling");
        } catch (const curf::Error& error) {
          if (error.status() != CURF_ERROR_NOT_SUPPORTED) throw;
        }
        scene.add(owner, incoming);
        owner.copy_image(out.dl_tensor(), scene.stream.value);
      });
      for (int i = 0; i < replays; ++i) graph.launch(scene.stream.value);
      curf_example::check(cudaStreamSynchronize(scene.stream.value));
    }
    owner.wait_for_graph_retirement();
    curf_example::Buffer<curf_example::Complex> added(scene.rows * scene.columns,
                                                      scene.stream.value);
    scene.form(incoming, owner.grid(), added.data());
    curf_example::check(cudaStreamSynchronize(scene.stream.value));
    for (std::int64_t row = 0; row < scene.rows; ++row) {
      for (std::int64_t col = 0; col < scene.columns; ++col) {
        const auto retained = row + 2 < scene.rows
                                  ? scene.reference_image[(row + 2) * scene.columns + col]
                                  : curf_example::Complex{};
        if (std::abs(scene.image[row * scene.columns + col] -
                     (retained + static_cast<float>(replays) * added[row * scene.columns + col])) >
            2e-5f)
          throw std::runtime_error("Continuous strip lost physical overlap/new-row semantics");
      }
    }
    owner.close();
    std::puts("continuous strip preserves overlap; new rows contain only the incoming batch");
  });
}
