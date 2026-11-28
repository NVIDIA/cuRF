// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/autofocus.hpp"

#include <cstdio>
#include <exception>
#include <limits>

#include "common/graph.hpp"
#include "common/sar_backend.hpp"
#include "curf/coordinates/lattice.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/phase_mapping.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/window.hpp"
#include "curf/tensor.hpp"
#include "sar/autofocus_scene.hpp"

/// @brief Compose explicit polar estimation, PGA, phase transfer and a configurable final product.
int main(int argc, char** argv) {
  try {
    curf_example::AutofocusScene scene;
    const auto backend = curf_example::backend_argument(argc, argv);
    const auto stream = scene.stream.value;
    const auto& sampling = scene.sampling;
    const curf::signal::WindowSpec window(curf::signal::WindowType::none);
    const auto auxiliary_chain = [&] {
      curf::coordinates::generate_sample_points<double>(scene.auxiliary_grid,
                                                        scene.points.dl_tensor(),
                                                        stream);
      curf::signal::sar_range_compress<float>(scene.raw.dl_tensor(),
                                              scene.profiles.dl_tensor(),
                                              window,
                                              scene.bins,
                                              curf::signal::FftNormalization::backward,
                                              stream);
      // Accurate auxiliary phase and the chosen fast product backend are independent roles.
      curf::signal::backproject<float, double>(scene.profiles.dl_tensor(),
                                               scene.positions.dl_tensor(),
                                               scene.references.dl_tensor(),
                                               scene.points.dl_tensor(),
                                               scene.frame,
                                               scene.auxiliary.dl_tensor(),
                                               sampling.range_spacing_m,
                                               sampling.range_origin_m,
                                               sampling.phase_reference_frequency_hz,
                                               curf::signal::BackprojectionBackend::direct_fp64,
                                               stream);
    };
    // Functional formation overwrites its output, so warm-up cannot double-count an aperture.
    auxiliary_chain();
    curf_example::check(cudaStreamSynchronize(stream));
    curf_example::Graph before_pga(stream, auxiliary_chain);
    before_pga.launch(stream);
    curf_example::check(cudaStreamSynchronize(stream));

    // Host-driven PGA stays between the two captured numerical subchains.
    curf::signal::pga_autofocus<float>(scene.auxiliary.dl_tensor(),
                                       nullptr,
                                       &scene.phase.dl_tensor(),
                                       &scene.sharpness.dl_tensor(),
                                       &scene.termination.dl_tensor(),
                                       &scene.accepted.dl_tensor(),
                                       1,
                                       scene.max_iterations,
                                       0.5,
                                       5,
                                       std::numeric_limits<double>::infinity(),
                                       stream);

    const auto form_product = [&](const curf::TensorDescriptor& profiles,
                                  const curf::TensorDescriptor& image) {
      curf::signal::backproject<float, double>(profiles.dl_tensor(),
                                               scene.positions.dl_tensor(),
                                               scene.references.dl_tensor(),
                                               scene.product_grid,
                                               image.dl_tensor(),
                                               sampling.range_spacing_m,
                                               sampling.range_origin_m,
                                               sampling.phase_reference_frequency_hz,
                                               backend,
                                               stream);
    };
    const auto product_chain = [&] {
      // A*ds*dtheta=lambda/2 and the explicit centre establish this coordinate identity.
      // Equal lengths alone would not justify copying phase.
      curf::signal::map_pga_phase<float>(scene.phase.dl_tensor(),
                                         scene.pulse_phase.dl_tensor(),
                                         scene.pulse_origin,
                                         scene.pulse_step_m,
                                         scene.pulse_origin,
                                         scene.pulse_step_m,
                                         stream);
      curf::signal::apply_phase<float>(scene.profiles.dl_tensor(),
                                       scene.pulse_phase.dl_tensor(),
                                       scene.corrected_profiles.dl_tensor(),
                                       0,
                                       curf::signal::PhaseSign::subtract,
                                       stream);
      form_product(scene.corrected_profiles, scene.product);
    };
    product_chain();
    curf_example::check(cudaStreamSynchronize(stream));
    curf_example::Graph after_pga(stream, product_chain);
    after_pga.launch(stream);

    // Independent clean-history diagnostics also exercise eager work beside idle graphs.
    curf::signal::sar_range_compress<float>(scene.clean_raw.dl_tensor(),
                                            scene.clean_profiles.dl_tensor(),
                                            window,
                                            scene.bins,
                                            curf::signal::FftNormalization::backward,
                                            stream);
    form_product(scene.clean_profiles, scene.truth);
    form_product(scene.profiles, scene.dirty);
    scene.report();
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
