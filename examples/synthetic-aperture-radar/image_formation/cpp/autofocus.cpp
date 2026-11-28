// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/autofocus.hpp"

#include <matx.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "collection.hpp"
#include "config.hpp"
#include "cuda.hpp"
#include "curf/coordinates/lattice.hpp"
#include "curf/coordinates/polar.hpp"
#include "curf/coordinates/transform_device.hpp"
#include "curf/interop/matx.hpp"
#include "curf/io/cphd.hpp"
#include "curf/io/cphd_device.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/phase_mapping.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/sar_setup.hpp"
#include "curf/signal/window.hpp"
#include "output.hpp"
#include "product.hpp"

/// @brief Read one CPHD aperture, estimate its phase error and form one autofocused image.
int main(int argc, char** argv) {
  try {
    using namespace image_formation;  // NOLINT(build/namespaces)
    const auto config = parse(argc, argv, true);
    if (config.help) {
      usage(std::cout, true);
      return 0;
    }
    // Standard profiler ranges label host stages without adding synchronization or timing policy.
    const auto metadata_range = nvtxRangeStartA("CPHD metadata");
    curf_example::Stream stream;
    curf::io::cphd::File file(config.input);
    // Read native per-pulse metadata first. This helper chooses a bounded aperture and validates
    // the example's assumptions; it does not read the signal history or run GPU processing.
    auto data = read_aperture_metadata(file, config, true);
    nvtxRangeEnd(metadata_range);
    const auto setup_range = nvtxRangeStartA("Image setup and geometry");
    // Associate native host tensors directly; cuRF adapts their metadata after its
    // compatibility check. These bindings neither convert values nor allocate payload storage.
    const auto aperture = setup_inputs(data);

    // Request the output, rather than reconstructing SAR geometry mathematics in the application.
    // The helper composes independently usable aperture, surface, PGA and assessment functions.
    // It fills our effective-position array only after its checked approximation model is admitted.
    auto request = curf::signal::make_sar_image_request(config.size,
                                                           config.size,
                                                           config.spacing_m,
                                                           config.spacing_m);
    request.auxiliary_rows = config.auxiliary_rows;
    if (config.height_m) {
      request.flags |= CURF_SAR_IMAGE_HAS_HEIGHT;
      request.height_m = *config.height_m;
    }
    curf::signal::SarImageSetup setup{};
    curf::signal::SarSetupDiagnostics refusal{};
    try {
      setup = curf::signal::derive_sar_image_setup(aperture, data.positions, request, &refusal);
    } catch (const curf::Error& error) {
      if (error.status() == CURF_ERROR_NOT_SUPPORTED &&
          refusal.midpoint_phase_bound_rad > request.limits.approximation_phase_rad) {
        std::cerr << "Warning: midpoint backprojection accuracy could not be certified. "
                  << "Midpoint bound " << refusal.midpoint_phase_bound_rad << " rad, "
                  << refusal.midpoint_bin_bound << " range bins (phase limit "
                  << request.limits.approximation_phase_rad << " rad).\n";
        if (refusal.common_axis_phase_bound_rad <= request.limits.approximation_phase_rad)
          std::cerr
              << "Try curf_image_formation --propagation explicit_tx_rx for direct formation.\n";
      }
      throw;
    }
    const auto& sampling = setup.aperture.sampling;
    const auto& product_surface = setup.surface;
    const auto& mapping = setup.autofocus;
    const curf::coordinates::PolarAuxiliaryGrid auxiliary_grid(mapping.grid);
    // Define local axes once, keeping the curved surface and suitability assessment in ECEF.
    // This is a change of coordinates, not flattening, terrain correction or a datum conversion.
    const curf::coordinates::EcefEnuTransform transform(
        std::array<double, 3>{product_surface.center_m[0],
                              product_surface.center_m[1],
                              product_surface.center_m[2]});
    const auto frame = transform.frame();

    using Complex = cuda::std::complex<float>;
    const auto pulse_count = data.pulses;
    const auto auxiliary_rows = config.auxiliary_rows;

    // MatX owns managed payloads with named axes. cuRF only borrows their DLPack views.
    // Managed memory keeps the explicit host metadata copies and final export easy to inspect.
    auto history = matx::make_tensor<Complex>({pulse_count, data.samples});
    auto profiles = matx::make_tensor<Complex>({pulse_count, data.bins});
    auto corrected = matx::make_tensor<Complex>({pulse_count, data.bins});
    auto auxiliary = matx::make_tensor<Complex>({auxiliary_rows, pulse_count});
    auto image = matx::make_tensor<Complex>({config.size, config.size});
    auto ecef_positions = matx::make_tensor<double>({pulse_count, 3});
    auto ecef_references = matx::make_tensor<double>({pulse_count, 3});
    auto ecef_product_points = matx::make_tensor<double>({config.size, config.size, 3});
    auto ecef_auxiliary_points = matx::make_tensor<double>({auxiliary_rows, pulse_count, 3});
    auto transform_status = matx::make_tensor<std::uint32_t>({4});
    auto positions = matx::make_tensor<double>({pulse_count, 3});
    auto references = matx::make_tensor<double>({pulse_count, 3});
    auto product_points = matx::make_tensor<double>({config.size, config.size, 3});
    auto surface_status = matx::make_tensor<std::uint32_t>({1});
    auto points = matx::make_tensor<double>({auxiliary_rows, pulse_count, 3});
    auto sharpness = matx::make_tensor<double>({config.iterations + 1});
    auto phase = matx::make_tensor<float>({pulse_count});
    auto pulse_phase = matx::make_tensor<float>({pulse_count});
    auto termination = matx::make_tensor<std::int32_t>({1});
    auto accepted = matx::make_tensor<std::int32_t>({1});
    std::copy_n(data.positions.Data(), pulse_count * 3, ecef_positions.Data());
    std::copy_n(data.references.Data(), pulse_count * 3, ecef_references.Data());

    // Reverse destruction order makes completion precede tensor destruction, including
    // if a later cuRF call throws. Every tensor is written before its first read below.
    curf_example::Completion completion(stream.value);

    std::cerr << "Reading " << pulse_count << " pulses at " << data.first << "; forming one "
              << config.size << 'x' << config.size << " image\n";
    // Materialize the curved reference-height product surface. Check numerical status before
    // using its points; this is not a DEM or a terrain-accuracy claim. Allocations remain ours.
    curf::coordinates::generate_sample_points(product_surface,
                                                 ecef_product_points,
                                                 surface_status,
                                                 stream.value);
    curf_example::check(cudaStreamSynchronize(stream.value));
    if (surface_status(0) != 0)
      throw std::runtime_error("WGS84 surface point generation failed numerical validation");

    // Transform every geometric payload into the SAME ENU frame, subtracting the double ECEF
    // origin before any possible narrowing. Separate buffers make storage and access explicit.
    curf::coordinates::generate_sample_points<double>(auxiliary_grid,
                                                         ecef_auxiliary_points,
                                                         stream.value);
    auto antenna_status = transform_status.Slice<1>({0}, {1});
    auto reference_status = transform_status.Slice<1>({1}, {2});
    auto product_status = transform_status.Slice<1>({2}, {3});
    auto auxiliary_status = transform_status.Slice<1>({3}, {4});
    const auto forward = curf::coordinates::TransformDirection::ecef_to_enu;
    curf::coordinates::transform_positions<double, double>(transform,
                                                              ecef_positions,
                                                              positions,
                                                              antenna_status,
                                                              forward,
                                                              stream.value);
    curf::coordinates::transform_positions<double, double>(transform,
                                                              ecef_references,
                                                              references,
                                                              reference_status,
                                                              forward,
                                                              stream.value);
    curf::coordinates::transform_positions<double, double>(transform,
                                                              ecef_product_points,
                                                              product_points,
                                                              product_status,
                                                              forward,
                                                              stream.value);
    curf::coordinates::transform_positions<double, double>(transform,
                                                              ecef_auxiliary_points,
                                                              points,
                                                              auxiliary_status,
                                                              forward,
                                                              stream.value);
    curf_example::check(cudaStreamSynchronize(stream.value));
    for (int i = 0; i < 4; ++i)
      if (transform_status(i) != 0)
        throw std::runtime_error("ECEF/ENU geometry transformation failed numerical validation");

    nvtxRangeEnd(setup_range);

    // 1. Read native complex samples and range-compress each selected pulse.
    read_compressed(file, config, data, history, profiles, stream.value);

    // 2. Form a polar image whose bearing sampling supports the checked PGA-to-pulse mapping.
    const auto auxiliary_range = nvtxRangeStartA("Auxiliary formation");
    curf::signal::backproject<float, double>(
        profiles,
        positions,
        references,
        points,
        frame,
        auxiliary,
        sampling.range_spacing_m,
        sampling.range_origin_m,
        sampling.phase_reference_frequency_hz,
        static_cast<curf::signal::BackprojectionBackend>(config.backend),
        stream.value);

    nvtxRangeEnd(auxiliary_range);

    // 3. Request phase and diagnostics only: nullptr leaves the optional corrected image unused.
    // With no accepted iteration, the zero phase estimate preserves the original history.
    const auto pga_range = nvtxRangeStartA("PGA");
    curf::signal::pga_autofocus<float>(auxiliary,
                                          nullptr,
                                          &phase,
                                          &sharpness,
                                          &termination,
                                          &accepted,
                                          1,
                                          config.iterations,
                                          0.5,
                                          config.scatterers,
                                          std::numeric_limits<double>::infinity(),
                                          stream.value);

    nvtxRangeEnd(pga_range);

    // The explicitly checked uniform-aperture model and A*ds*dtheta=lambda/2 establish these units.
    // This is a first-order physical approximation, not a rule based on matching array lengths.
    // 4. Transfer the estimate into pulse coordinates and subtract it from the range profiles.
    const auto phase_range = nvtxRangeStartA("Phase transfer and application");
    curf::signal::map_pga_phase<float>(phase,
                                          pulse_phase,
                                          mapping.source_origin_m,
                                          mapping.source_step_m,
                                          mapping.pulse_origin_m,
                                          mapping.pulse_step_m,
                                          stream.value);
    curf::signal::apply_phase<float>(profiles,
                                        pulse_phase,
                                        corrected,
                                        0,
                                        curf::signal::PhaseSign::subtract,
                                        stream.value);

    nvtxRangeEnd(phase_range);

    // 5. Form the curved-surface product using the same backend as the auxiliary pass.
    const auto product_range = nvtxRangeStartA("Product formation");
    curf::signal::backproject<float, double>(
        corrected,
        positions,
        references,
        product_points,
        frame,
        image,
        sampling.range_spacing_m,
        sampling.range_origin_m,
        sampling.phase_reference_frequency_hz,
        static_cast<curf::signal::BackprojectionBackend>(config.backend),
        stream.value);

    nvtxRangeEnd(product_range);

    // 6. Complete GPU work before reading diagnostics and exporting host-visible output.
    completion.wait();
    file.close();
    const auto export_range = nvtxRangeStartA("Export");
    const AutofocusOutput autofocus{mapping,
                                    request.limits,
                                    pulse_phase.Data(),
                                    termination(0),
                                    accepted(0),
                                    sharpness(0),
                                    sharpness(accepted(0))};
    save(config, data, product_surface, setup.diagnostics, transform, image.Data(), &autofocus);
    nvtxRangeEnd(export_range);
    std::cerr << "PGA accepted " << accepted(0) << " iterations; termination=" << termination(0)
              << "; uniform-model error=" << setup.diagnostics.trajectory_error_samples
              << " samples; common-axis bound=" << setup.diagnostics.common_axis_phase_bound_rad
              << " rad; midpoint bound=" << setup.diagnostics.midpoint_phase_bound_rad << " rad\n"
              << "Wrote " << config.output << ".npy, .pgm and .json\n";
    if (!accepted(0))
      std::cerr << "PGA accepted no correction; the output retains the original phase.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "image_autofocus: " << error.what() << '\n';
    return 1;
  }
}
