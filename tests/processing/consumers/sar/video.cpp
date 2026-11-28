// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "common/sar_scene.hpp"

/// @brief Slide a fixed-grid aperture with explicit original-data removal and new additions.
int main(int argc, char** argv) {
  return curf_example::run(argc, argv, [](auto& scene) {
    curf_example::Accumulator owner(scene.grid(), scene.config, scene.stream.value);
    const auto initial = scene.batch(0, 8);
    scene.add(owner, initial);
    // The application retains these original measurements; cuRF owns no FIFO or taper history.
    const auto outgoing = scene.batch(0, 4), incoming = scene.batch(8, 4);
    scene.subtract(owner, outgoing);
    scene.add(owner, incoming);
    const auto out = scene.matrix(scene.image.data(), scene.rows, scene.columns);
    owner.copy_image(out.dl_tensor(), scene.stream.value);
    scene.form(scene.batch(4, 8), scene.grid(), scene.reference_image.data());
    scene.compare(scene.image.data(), scene.reference_image.data());
    scene.report("video", 8);
  });
}
