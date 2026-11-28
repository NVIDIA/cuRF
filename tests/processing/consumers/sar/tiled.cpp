// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include "common/sar_scene.hpp"

/// @brief Place separate images into a caller-owned canvas, explicitly replacing overlap.
int main(int argc, char** argv) {
  return curf_example::run(argc, argv, [](auto& scene) {
    constexpr std::int64_t canvas_columns = 9;
    curf_example::Buffer<curf_example::Complex> canvas(scene.rows * canvas_columns,
                                                       scene.stream.value);
    const curf::coordinates::ImageGrid canvas_grid(scene.frame,
                                                   {-1, -1, 0},
                                                   {.5, 0, 0},
                                                   {0, .5, 0},
                                                   scene.rows,
                                                   canvas_columns);
    curf_example::Buffer<curf_example::Complex> second_tile(scene.rows * scene.columns,
                                                            scene.stream.value);
    const auto full_aperture = scene.batch(0, scene.pulses);
    const auto tail_aperture = scene.batch(4, scene.pulses - 4);
    for (int tile = 0; tile < 2; ++tile) {
      const auto grid = scene.grid(tile * 4);
      auto* tile_image = tile ? second_tile.data() : scene.image.data();
      scene.form(tile ? tail_aperture : full_aperture, grid, tile_image);
      const auto offset = curf::coordinates::tile_offset(canvas_grid, grid, 1e-9);
      auto* destination = canvas.data() + offset.row * canvas_columns + offset.column;
      curf_example::check(cudaMemcpy2DAsync(destination,
                                            canvas_columns * sizeof(curf_example::Complex),
                                            tile_image,
                                            scene.columns * sizeof(curf_example::Complex),
                                            scene.columns * sizeof(curf_example::Complex),
                                            scene.rows,
                                            cudaMemcpyDeviceToDevice,
                                            scene.stream.value));
    }
    curf_example::check(cudaStreamSynchronize(scene.stream.value));
    const auto value = canvas[(scene.rows / 2) * canvas_columns + scene.columns / 2];
    const auto expected =
        curf_example::Complex(1, .25f) *
        (static_cast<float>(scene.pulses * scene.frequencies) / static_cast<float>(scene.bins));
    if (std::abs(value - expected) > 2e-5f)
      throw std::runtime_error("Mosaic misplaced the physical target");
    for (std::int64_t y = 0; y < scene.rows; ++y)
      for (std::int64_t x = 0; x < canvas_columns; ++x) {
        const auto index = y * canvas_columns + x;
        const auto reference =
            x < 4 ? scene.image[y * scene.columns + x] : second_tile[y * scene.columns + x - 4];
        if (canvas[index] != reference)
          throw std::runtime_error("Tile placement or overlap replacement changed a pixel");
      }
    if (scene.config.model == curf_example::Model::explicit_tx_rx) {
      // Re-form both apertures on the full grid to check physical alignment of the Tx/Rx tiles.
      curf_example::Buffer<curf_example::Complex> full(scene.rows * canvas_columns,
                                                       scene.stream.value),
          trailing(scene.rows * canvas_columns, scene.stream.value);
      scene.form(full_aperture, canvas_grid, full.data());
      scene.form(tail_aperture, canvas_grid, trailing.data());
      curf_example::check(cudaStreamSynchronize(scene.stream.value));
      for (std::int64_t y = 0; y < scene.rows; ++y)
        for (std::int64_t x = 0; x < canvas_columns; ++x) {
          const auto index = y * canvas_columns + x;
          const auto reference = x < 4 ? full[index] : trailing[index];
          if (std::abs(canvas[index] - reference) > 2e-5f)
            throw std::runtime_error("Tx/Rx tiles differ from full-canvas formation");
        }
    }
    std::puts("two contained tiles placed; overlap explicitly uses the last tile");
  });
}
