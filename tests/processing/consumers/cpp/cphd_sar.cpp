// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <exception>
#include <iostream>
#include <stdexcept>

#include "common/cphd_scene.h"
#include "curf/coordinates/image_grid.hpp"
#include "curf/io/cphd.hpp"
#include "curf/io/cphd_device.hpp"
#include "curf/signal/sar_processing.hpp"

/** @brief Share application parsing/storage while calling the checked C++20 numerical interface. */
int main(int argc, char** argv) {
  CphdExampleScene scene{};
  CphdExampleGpu gpu{};
  int result = 1;
  try {
    if (argc < 2) throw std::invalid_argument("CPHD path is required");
    curf::io::cphd::File file(argv[1]);
    if (cphd_example_scene(file.native_handle(), argc, argv, &scene) ||
        cphd_example_allocate(&scene, &gpu))
      throw std::runtime_error("CPHD scene preparation failed");
    const curf::coordinates::ImageGrid grid(scene.grid);
    const auto sampling = curf::coordinates::derive_sar_range_sampling(scene.first_frequency,
                                                                       scene.frequency_step,
                                                                       scene.samples,
                                                                       scene.fft_length);
    curf::io::cphd::read_signal_device<float>(file,
                                              gpu.history_view,
                                              scene.channel,
                                              scene.first,
                                              scene.count,
                                              gpu.stream);
    curf::signal::sar_range_compress<float>(gpu.history_view,
                                            gpu.profile_view,
                                            curf::signal::WindowSpec{},
                                            scene.fft_length,
                                            curf::signal::FftNormalization::backward,
                                            gpu.stream);
    using curf::signal::BackprojectionBackend;
    using curf::signal::BackprojectionModel;
    const auto model = static_cast<BackprojectionModel>(scene.formation.model);
    const curf::TensorInput rx = model == BackprojectionModel::explicit_tx_rx
                                     ? curf::TensorInput(gpu.receive_view)
                                     : curf::TensorInput(nullptr);
    curf::signal::backproject<float, double>(
        gpu.profile_view,
        gpu.position_view,
        rx,
        gpu.reference_view,
        grid,
        gpu.image_view,
        sampling.range_spacing_m,
        sampling.range_origin_m,
        sampling.phase_reference_frequency_hz,
        {model,
         static_cast<BackprojectionBackend>(scene.formation.backend),
         scene.formation.minimum_leg_range_m},
        nullptr,
        gpu.stream);
    result = cphd_example_print(&scene, &gpu);
    file.close();
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    result = 1;
  }
  cphd_example_release(&scene, &gpu);
  return result;
}
