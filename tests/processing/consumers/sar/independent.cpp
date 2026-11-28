// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdio>

#include "common/sar_scene.hpp"

/// @brief Reuse one owner for independent images; reset/replacement never replays old pulses.
int main(int argc, char** argv) {
  return curf_example::run(argc, argv, [](auto& scene) {
    curf_example::Accumulator owner(scene.grid(), scene.config, scene.stream.value);
    const auto aperture = scene.batch(0, scene.pulses);
    for (int collection = 0; collection < 2; ++collection) {
      // Anchored Tx/Rx qualifies independent apertures on the creation grid via reset.
      if (scene.config.backend != curf_example::Backend::block_taylor_two_leg_fp64)
        owner.replace_grid(scene.grid(collection), scene.stream.value);
      scene.add(owner, aperture);
      const auto out = scene.matrix(scene.image.data(), scene.rows, scene.columns);
      owner.copy_image(out.dl_tensor(), scene.stream.value);
      scene.form(aperture, owner.grid(), scene.reference_image.data());
      scene.compare(scene.image.data(), scene.reference_image.data());
      owner.reset(scene.stream.value);
    }
    std::puts("independent images match fresh formation on their respective grids");
  });
}
