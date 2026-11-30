// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <matx.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>

#include "cuda.hpp"
#include "curf/coordinates/lattice.hpp"
#include "curf/coordinates/transform_device.hpp"
#include "curf/interop/matx.hpp"
#include "output.hpp"
#include "product.hpp"
#if CURF_HAS_SICD
#include "sicd_product.hpp"
#endif

/// @brief Form a WGS84 image from one bounded CPHD aperture.
int main(int argc, char** argv) {
  try {
    using namespace image_formation;  // NOLINT(build/namespaces)
    const auto config = parse(argc, argv, false);
    if (config.help) {
      usage(std::cout, false);
      return 0;
    }

    curf_example::Stream stream;
    const auto metadata_range = nvtxRangeStartA("CPHD metadata");
    curf::io::cphd::File file(config.input);
    auto data = read_aperture_metadata(file, config, false);
    nvtxRangeEnd(metadata_range);
#if CURF_HAS_SICD
    if (config.sicd) {
      form_sicd(file, config, data, stream.value);
      return 0;
    }
#endif
    const auto aperture = setup_inputs(data);

    const auto setup_range = nvtxRangeStartA("Image setup and geometry");
    auto request = curf::signal::make_sar_product_request(config.image_rows(),
                                                             config.image_columns(),
                                                             config.spacing_m,
                                                             config.spacing_m);
    if (config.height_m) {
      request.flags = CURF_SAR_IMAGE_HAS_HEIGHT;
      request.height_m = *config.height_m;
    }
    const bool explicit_tx_rx = config.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX;
    const auto model = static_cast<curf::signal::BackprojectionModel>(config.model);
    const curf::TensorOutput effective =
        explicit_tx_rx ? curf::TensorOutput(nullptr) : curf::TensorOutput(data.positions);
    curf::signal::SarSetupDiagnostics diagnostics{};
    curf::signal::SarProductSetup setup{};
    try {
      setup = curf::signal::derive_sar_product_setup(aperture,
                                                        request,
                                                        model,
                                                        &diagnostics,
                                                        effective);
    } catch (const curf::Error&) {
      if (!explicit_tx_rx && diagnostics.refusal_flags &&
          diagnostics.common_axis_phase_bound_rad <= request.approximation_phase_rad) {
        std::cerr << "Midpoint accuracy could not be certified. Try --propagation explicit_tx_rx "
                     "for direct two-leg formation.\n";
      }
      throw;
    }

    const auto& surface = setup.surface;
    const curf::coordinates::EcefEnuTransform transform(
        std::array<double, 3>{surface.center_m[0], surface.center_m[1], surface.center_m[2]});
    const auto frame = transform.frame();
    using Complex = cuda::std::complex<float>;
    auto history = matx::make_tensor<Complex>({data.pulses, data.samples});
    auto profiles = matx::make_tensor<Complex>({data.pulses, data.bins});
    auto image = matx::make_tensor<Complex>({config.image_rows(), config.image_columns()});
    auto ecef_points = matx::make_tensor<double>({config.image_rows(), config.image_columns(), 3});
    auto points = matx::make_tensor<double>({config.image_rows(), config.image_columns(), 3});
    auto ecef_positions = matx::make_tensor<double>({data.pulses, 3});
    auto ecef_references = matx::make_tensor<double>({data.pulses, 3});
    auto positions = matx::make_tensor<double>({data.pulses, 3});
    auto references = matx::make_tensor<double>({data.pulses, 3});
    matx::tensor_t<double, 2> ecef_receivers, receivers;
    if (explicit_tx_rx) {
      matx::make_tensor(ecef_receivers, {data.pulses, 3});
      matx::make_tensor(receivers, {data.pulses, 3});
      std::copy_n(data.receive.Data(), data.pulses * 3, ecef_receivers.Data());
    }
    const auto& native_positions = explicit_tx_rx ? data.transmit : data.positions;
    std::copy_n(native_positions.Data(), data.pulses * 3, ecef_positions.Data());
    std::copy_n(data.references.Data(), data.pulses * 3, ecef_references.Data());
    auto status = matx::make_tensor<std::uint32_t>({5});
    curf_example::Completion completion(stream.value);

    // Queue the surface and all geometry transforms on one stream, then check their statuses.
    auto surface_status = status.Slice<1>({0}, {1});
    curf::coordinates::generate_sample_points(surface,
                                                 ecef_points,
                                                 surface_status,
                                                 stream.value);
    const auto to_enu = [&](const auto& ecef, const auto& local, std::int64_t index) {
      auto transform_status = status.Slice<1>({index}, {index + 1});
      curf::coordinates::transform_positions<double, double>(
          transform,
          ecef,
          local,
          transform_status,
          curf::coordinates::TransformDirection::ecef_to_enu,
          stream.value);
    };
    to_enu(ecef_points, points, 1);
    to_enu(ecef_positions, positions, 2);
    to_enu(ecef_references, references, 3);
    if (explicit_tx_rx) to_enu(ecef_receivers, receivers, 4);
    curf_example::check(cudaStreamSynchronize(stream.value));
    for (int i = 0; i < (explicit_tx_rx ? 5 : 4); ++i)
      if (status(i) != 0) throw std::runtime_error("Product geometry failed numerical validation");
    nvtxRangeEnd(setup_range);

    read_compressed(file, config, data, history, profiles, stream.value);
    const auto formation = nvtxRangeStartA("Product formation");
    const auto& sampling = setup.sampling;
    const curf::signal::BackprojectionConfig backprojection{
        model,
        static_cast<curf::signal::BackprojectionBackend>(config.backend)};
    const curf::TensorInput rx = explicit_tx_rx ? curf::TensorInput(receivers) : nullptr;
    curf::signal::backproject<float, double>(profiles,
                                                positions,
                                                rx,
                                                references,
                                                points,
                                                frame,
                                                image,
                                                sampling.range_spacing_m,
                                                sampling.range_origin_m,
                                                sampling.phase_reference_frequency_hz,
                                                backprojection,
                                                nullptr,
                                                stream.value);
    nvtxRangeEnd(formation);

    completion.wait();
    file.close();
    save(config, data, surface, setup.diagnostics, transform, image.Data());
    std::cerr << "Wrote " << config.output << ".npy, .pgm and .json\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "image_formation: " << error.what() << '\n';
    return 1;
  }
}
