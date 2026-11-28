// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>  // NOLINT(build/c++17): standalone C++20 consumer.
#include <iostream>
#include <vector>

#include "curf/io/cphd.hpp"
#include "curf/tensor.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace cp = curf::io::cphd;
using curf_test::require;

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Supply fixture directory");
    const std::filesystem::path directory(argv[1]);
    cp::File product(directory / "author_CI2_TOA_1.cphd");
    require(cp::support_array_count(product) == 4, "Support descriptors were lost");
    const auto info = cp::support_array_info(product, 0);
    require(info.rows == 2 && info.columns == 3 && info.bytes_per_element == 8,
            "Support descriptor ignored native layout");
    std::array<std::byte, 24> row{};
    cp::read_support_array(product, row, 0, 1, 1);
    require(row[0] == std::byte{0x3f} && row[1] == std::byte{0xc0},
            "Selected support row differs from independently packed big-endian 1.5");
    const auto requirements = cp::signal_read_requirements<float>(product, 0, 3);
    require(requirements.stored_signal_bytes == 30 && requirements.pvp_bytes == 1080 &&
                requirements.output_bytes == 120 && requirements.pinned_host_bytes == 1136 &&
                requirements.encoded_device_bytes == 30 && requirements.scale_device_bytes == 24,
            "CI2 staging requirements disagree with independent byte arithmetic");
    auto metadata = cp::read_product_metadata(product);
    product.close();
    require(!metadata.entries.empty() && metadata.entries.front().name == "CPHD",
            "Structured metadata did not survive file close");
    bool scene = false, support = false;
    for (const auto& entry : metadata.entries) {
      scene |= entry.name == "SceneCoordinates";
      support |= entry.name == "AntGainPhase";
    }
    require(scene && support, "Structured metadata omitted scientific/support sections");
    cp::File file(directory / "valid.cphd");
    const auto schema = file.pvp_schema();
    file.close();
    std::array<std::uint64_t, 3> values{UINT64_MAX, UINT64_C(1) << 63, 0}, decoded{};
    auto input = curf::make_tensor_descriptor(values.data(),
                                              std::array<std::int64_t, 1>{3},
                                              DLDevice{kDLCPU, 0});
    auto output = curf::make_tensor_descriptor(decoded.data(),
                                               std::array<std::int64_t, 1>{3},
                                               DLDevice{kDLCPU, 0});
    std::vector<std::byte> records(schema.record_bytes * 3, std::byte{0xA5});
    cp::encode_pvp_field<std::uint64_t>(input.dl_tensor(), schema, records, "AddedPVP/Id", 3);
    cp::decode_pvp_field<std::uint64_t>(records, schema, output.dl_tensor(), "AddedPVP/Id", 3);
    require(values == decoded && records[0] == std::byte{0xA5} && records[16] == std::byte{0xA5},
            "Native encoding lost integer bits or modified unrelated fields");
    std::cout << "Structured CPHD metadata, support rows, staging and native encoding passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
