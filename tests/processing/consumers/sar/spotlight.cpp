// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "common/sar_scene.hpp"

/// @brief Form one finite aperture; the caller selects collection bounds and completion.
int main(int argc, char** argv) {
  return curf_example::run(argc, argv, [](auto& scene) {
    scene.form(scene.batch(0, scene.pulses), scene.grid(), scene.image.data());
    scene.report("spotlight", scene.pulses);
  });
}
