// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <iostream>
#include <string_view>

#include "curf/io/cphd.hpp"
#include "curf/io/sicd_slant_plane.hpp"
#include "curf/io/sicd_writer.hpp"
#include "curf/signal/sar_slant_plane.hpp"

int main(int argc, char** argv) {
  try {
    if (argc != 3) return 1;
    namespace io = curf::io;
    namespace signal = curf::signal;
    io::cphd::File input(argv[1]);
    constexpr std::int64_t pulses = 128;
    std::array<std::array<double, pulses * 3>, 5> xyz{};
    std::array<std::array<double, pulses>, 6> scalar{};
    std::array<DLTensor, 5> vectors{};
    std::array<DLTensor, 6> series{};
    std::int64_t shape[]{pulses, 3};
    for (std::size_t i = 0; i < xyz.size(); ++i)
      vectors[i] = {xyz[i].data(), {kDLCPU, 0}, 2, {kDLFloat, 64, 1}, shape, nullptr, 0};
    for (std::size_t i = 0; i < scalar.size(); ++i)
      series[i] = {scalar[i].data(), {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, shape, nullptr, 0};

    const auto source = io::cphd::read_spotlight(
        input,
        {&vectors[0], &vectors[1], &vectors[2], &series[0], &series[1], nullptr},
        {&series[2], &series[3], &series[4], &series[5], &vectors[3], &vectors[4]},
        0,
        0,
        pulses);
    const auto field = [](curf_cphd_string value) -> std::string_view {
      return {value.data, value.size};
    };
    if (field(source.classification) != "UNCLASSIFIED") return 1;

    auto request = signal::make_slant_plane_request();
    std::copy_n(source.srp_m, 3, request.reference_m);
    request.rows = 31;
    request.columns = 37;
    request.row_spacing_m = .85;
    request.column_spacing_m = 1;
    const signal::SlantPlaneSetup setup(
        {&vectors[0], &vectors[1], &vectors[2], &series[0], &series[1], 64, 65},
        {&series[2], &series[3], &series[4], &series[5], &vectors[3], &vectors[4]},
        request);
    const auto view = setup.view();
    const auto metadata =
        io::sicd::make_slant_plane_metadata(view.product,
                                            {field(source.collector),
                                             field(source.core_name),
                                             field(source.classification),
                                             field(source.collect_start),
                                             field(source.tx_polarization),
                                             field(source.rx_polarization),
                                             source.collect_duration_s,
                                             source.collected_min_hz,
                                             source.collected_max_hz},
                                            {.nitf_station = "Test",
                                             .nitf_classification = "U",
                                             .processing = "SDK test",
                                             .corner_height_m = view.product.reference_height_m});
    input.close();

    // Exercise metadata ownership and the ordinary writer with a caller-owned image.
    std::array<float, 31 * 37 * 2> pixels{};
    pixels[0] = 1.25f;
    pixels[1] = -.5f;
    std::int64_t image_shape[]{31, 37};
    const DLTensor
        image{pixels.data(), {kDLCPU, 0}, 2, {kDLComplex, 64, 1}, image_shape, nullptr, 0};
    io::sicd::Writer writer(argv[2], metadata.view(), io::sicd::CreateMode::replace);
    writer.write<float>(&image, 0, 0);
    writer.finalize();

    io::sicd::File output(argv[2]);
    const curf_sicd_info info = output.metadata().info();
    if (info.rows != 31 || info.columns != 37) return 1;
    image_shape[0] = image_shape[1] = 1;
    pixels[0] = pixels[1] = 0;
    output.read<float>(&image, 0, 0);
    return pixels[0] == 1.25f && pixels[1] == -.5f ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
