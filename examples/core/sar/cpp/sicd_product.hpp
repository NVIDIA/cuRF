// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_EXAMPLES_SYNTHETIC_APERTURE_RADAR_IMAGE_FORMATION_CPP_SICD_PRODUCT_HPP_
#define CURF_EXAMPLES_SYNTHETIC_APERTURE_RADAR_IMAGE_FORMATION_CPP_SICD_PRODUCT_HPP_

#include <algorithm>
#include <string>

#include "cuda.hpp"
#include "curf/io/sicd_device.hpp"
#include "curf/io/sicd_slant_plane.hpp"
#include "curf/signal/sar_slant_plane.hpp"
#include "product.hpp"

namespace image_formation {
  inline void form_sicd(curf::io::cphd::File& file,
                        const Config& config,
                        const ApertureMetadata& data,
                        cudaStream_t stream) {
    namespace signal = curf::signal;
    namespace sicd = curf::io::sicd;
    const auto& aperture = data.spotlight;
    const auto field = [](curf_cphd_string value) -> std::string_view {
      return value.size ? std::string_view(value.data, value.size) : std::string_view{};
    };
    if (field(aperture.classification) != "UNCLASSIFIED")
      throw std::invalid_argument(
          "SICD example requires unclassified input for NITF security fields");
    const signal::BackprojectionConfig controls{
        static_cast<signal::BackprojectionModel>(config.model),
        static_cast<signal::BackprojectionBackend>(config.backend)};
    auto request = signal::make_slant_plane_request();
    std::copy_n(aperture.srp_m, 3, request.reference_m);
    request.rows = config.image_rows();
    request.columns = config.image_columns();
    request.row_spacing_m = config.row_spacing_m.value_or(config.spacing_m);
    request.column_spacing_m = config.column_spacing_m.value_or(config.spacing_m);
    request.model = config.model;
    const signal::SlantPlaneSetup owner(
        setup_inputs(data),
        {data.tx_time, data.rx_time, data.fx_min, data.fx_max, data.tx_velocity, data.rx_velocity},
        request);
    const curf_sar_slant_plane_view setup = owner.view();
    const curf::coordinates::ImageGrid grid(setup.formation_grid);
    const sicd::SlantPlaneCollection collection{.collector = field(aperture.collector),
                                                .core_name = field(aperture.core_name),
                                                .classification = field(aperture.classification),
                                                .collect_start = field(aperture.collect_start),
                                                .tx_polarization = field(aperture.tx_polarization),
                                                .rx_polarization = field(aperture.rx_polarization),
                                                .duration_s = aperture.collect_duration_s,
                                                .collected_min_hz = aperture.collected_min_hz,
                                                .collected_max_hz = aperture.collected_max_hz};
    const std::string processing =
        "cuRF slant-plane backprojection (" +
        std::string(setup.receive_m ? "explicit_tx_rx" : "effective_center") + ", " +
        std::string(backend_id(config.backend)) + ")";
    const sicd::SlantPlaneProvenance provenance{.nitf_station = "cuRF",
                                                .nitf_classification = "U",
                                                .processing = processing,
                                                .corner_height_m = config.height_m};
    const auto metadata = sicd::make_slant_plane_metadata(setup.product, collection, provenance);

    using Complex = cuda::std::complex<float>;
    auto history = matx::make_tensor<Complex>({data.pulses, data.samples});
    auto profiles = matx::make_tensor<Complex>({data.pulses, data.bins});
    auto image = matx::make_tensor<Complex>({grid.rows(), grid.columns()});
    auto valid = matx::make_tensor<std::int64_t>({data.pulses, 2});
    const auto upload = [&](const double* host) {
      auto tensor = matx::make_tensor<double>({data.pulses, 3});
      std::copy_n(host, 3 * data.pulses, tensor.Data());
      return tensor;
    };
    auto positions = upload(setup.tx_or_center_m);
    auto references = upload(setup.references_m);
    auto receivers = setup.receive_m ? upload(setup.receive_m) : matx::tensor_t<double, 2>{};
    std::copy_n(setup.valid_fx, 2 * data.pulses, valid.Data());

    curf_example::Completion completion(stream);
    curf::io::cphd::read_signal_device<float>(file,
                                                 history,
                                                 config.channel,
                                                 data.first,
                                                 data.pulses,
                                                 stream);
    signal::mask_sar_fx(history, valid, stream);
    compress(data, history, profiles, stream);
    const curf::TensorInput rx = setup.receive_m ? curf::TensorInput(receivers) : nullptr;
    const auto& sampling = setup.sampling;
    signal::backproject<float, double>(profiles,
                                       positions,
                                       rx,
                                       references,
                                       grid,
                                       image,
                                       sampling.range_spacing_m,
                                       sampling.range_origin_m,
                                       sampling.phase_reference_frequency_hz,
                                       controls,
                                       nullptr,
                                       stream);
    const auto* carrier = setup.carrier_cycles_per_sample;
    signal::center_sar_spatial_carrier(image,
                                       grid.rows() / 2,
                                       grid.columns() / 2,
                                       carrier[0],
                                       carrier[1],
                                       stream);
    auto output = config.output;
    output += ".nitf";
    if (output.has_parent_path()) std::filesystem::create_directories(output.parent_path());
    sicd::Writer writer(output,
                        metadata.view(),
                        config.overwrite ? sicd::CreateMode::replace : sicd::CreateMode::exclusive);
    sicd::write_device<float>(writer, image, 0, 0, sicd::Conversion::native, stream);
    writer.finalize();
    completion.wait();
    std::cerr << "Wrote " << output << " (ARP fit maximum residual "
              << setup.max_position_residual_m << " m, velocity residual "
              << setup.max_velocity_residual_mps << " m/s, sampled projection error "
              << setup.sampled_projection_error_pixels << " px)\n";
  }
}  // namespace image_formation
#endif  // CURF_EXAMPLES_SYNTHETIC_APERTURE_RADAR_IMAGE_FORMATION_CPP_SICD_PRODUCT_HPP_
