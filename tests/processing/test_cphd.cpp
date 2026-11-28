// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT(build/c++17): public native-path consumer.
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "curf/io/cphd.hpp"
#include "curf/tensor.hpp"

namespace cp = curf::io::cphd;

namespace {
  void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
  }

  /** @brief All error expectations use public machine-readable status, not message parsing. */
  template <typename Function>
  void refuses(Function call, curf_status status) {
    bool caught = false;
    try {
      call();
    } catch (const curf::Error& failure) {
      caught = failure.status() == status;
    }
    require(caught, "CPHD call did not return the expected error status");
  }

  /** @brief Make explicit CPU views, including offsets/permutations, through the installed helper.
   */
  template <typename T>
  auto vector(T* data, std::int64_t n) {
    return curf::make_tensor_descriptor(data, std::array<std::int64_t, 1>{n}, DLDevice{kDLCPU, 0});
  }

  void native_records(const std::filesystem::path& path) {
    cp::File file(path);
    auto schema = file.pvp_schema();
    const auto metadata = file.metadata();
    std::vector<std::byte> records(file.pvp_record_bytes(2));
    file.read_pvp_records(records, 1, 1, 2);
    std::array<std::uint64_t, 2> ids{};
    std::array<std::int64_t, 2> signed_ids{};
    const auto u = vector(ids.data(), 2), i = vector(signed_ids.data(), 2);
    cp::read_pvp_field<std::uint64_t>(file, u.dl_tensor(), 1, 1, 2, "AddedPVP/Id");
    cp::read_pvp_field<std::int64_t>(file, i.dl_tensor(), 1, 1, 2, "AddedPVP/Signed");
    require(ids[0] == UINT64_MAX - 11 && signed_ids[0] == INT64_MIN + 11,
            "Native integer field lost full-width bits");
    file.close();
    cp::decode_pvp_field<std::uint64_t>(records, schema, u.dl_tensor(), "AddedPVP/Id", 2);
    cp::decode_pvp_field<std::int64_t>(records, schema, i.dl_tensor(), "AddedPVP/Signed", 2);
    require(
        ids[1] == UINT64_MAX - 12 && signed_ids[1] == INT64_MIN + 12 && metadata.channel_count == 2,
        "Copied schema/metadata did not survive close");
    std::array<double, 8> pairs{};
    const auto view = curf::make_tensor_descriptor(pairs.data(),
                                                   std::array<std::int64_t, 2>{2, 2},
                                                   std::array<std::int64_t, 2>{1, 3},
                                                   DLDevice{kDLCPU, 0});
    cp::decode_pvp_field<double>(records, schema, view.dl_tensor(), "AddedPVP/Pair", 2);
    require(pairs[0] == 1.25 && pairs[1] == 2.25 && pairs[3] == 1.75 && pairs[4] == 1.75,
            "Native compound decode/strides changed values");
    refuses(
        [&] { cp::decode_pvp_field<double>(records, schema, view.dl_tensor(), "AddedPVP/Id", 2); },
        CURF_ERROR_INVALID_ARGUMENT);
    refuses([&] { file.metadata(); }, CURF_ERROR_INVALID_ARGUMENT);
  }

  /** @brief Verify native standard fields, schema-driven offsets, strided outputs and chunking. */
  void sar_metadata(const std::filesystem::path& directory) {
    constexpr std::int64_t count = 12000;
    cp::File file(directory / "sar_valid.cphd");
    std::vector<double> tx(3 * (count + 2) + 1, -99), rx(count * 3), srp(count * 3);
    std::vector<double> origin(count), step(count);
    std::vector<std::int64_t> signal(count);
    const auto transmit = curf::make_tensor_descriptor(tx.data(),
                                                       std::array<std::int64_t, 2>{count, 3},
                                                       std::array<std::int64_t, 2>{1, count + 2},
                                                       DLDevice{kDLCPU, 0},
                                                       8);
    const auto receive = curf::make_tensor_descriptor(rx.data(),
                                                      std::array<std::int64_t, 2>{count, 3},
                                                      DLDevice{kDLCPU, 0});
    const auto reference = curf::make_tensor_descriptor(srp.data(),
                                                        std::array<std::int64_t, 2>{count, 3},
                                                        DLDevice{kDLCPU, 0});
    const auto frequency_origin = vector(origin.data(), count),
               frequency_step = vector(step.data(), count);
    const auto flags = vector(signal.data(), count);
    cp::SarMetadataOutputs outputs{&transmit.dl_tensor(),
                                   &receive.dl_tensor(),
                                   &reference.dl_tensor(),
                                   &frequency_origin.dl_tensor(),
                                   &frequency_step.dl_tensor(),
                                   &flags.dl_tensor()};
    cp::read_sar_metadata(file, outputs, 0, 0, count);
    for (std::int64_t p = 0; p < count; ++p) {
      require(tx[1 + p] == 6378137.125 + p && tx[1 + count + 2 + p] == p + 0.25 &&
                  tx[1 + 2 * (count + 2) + p] == -p - 2.0,
              "Native ECF coordinates changed");
      require(rx[p * 3] == 6378237.125 + p && srp[p * 3 + 1] == p * 0.5,
              "Native transmit/receive/reference identity was lost");
      require(origin[p] == 9.6e9 + p * 7 && step[p] == 1e5 + p * 0.25 && signal[p] == p % 3,
              "Native axes or validity values were reduced, filtered or reordered");
    }
    require(tx[0] == -99 && tx[count + 1] == -99 && tx.back() == -99,
            "Metadata output padding was overwritten");

    // A nonzero range in an unequal second channel must select the same vectors for every field.
    std::array<double, 2> selected{};
    const auto selection = vector(selected.data(), 2);
    const cp::SarMetadataOutputs scalar_only{nullptr,
                                             nullptr,
                                             nullptr,
                                             &selection.dl_tensor(),
                                             nullptr,
                                             nullptr};
    cp::read_sar_metadata(file, scalar_only, 1, 2, 2);
    require(selected[0] == 9.601e9 + 14 && selected[1] == 9.601e9 + 21,
            "Native metadata channel or vector selection changed");

    // All argument/layout/format failures happen before an earlier output can be written.
    std::fill(tx.begin(), tx.end(), -99);
    auto bad = outputs;
    bad.receive_position_m = bad.transmit_position_m;
    refuses([&] { cp::read_sar_metadata(file, bad, 0, 0, count); }, CURF_ERROR_INVALID_ARGUMENT);
    bad = outputs;
    bad.frequency_step_hz = &flags.dl_tensor();
    refuses([&] { cp::read_sar_metadata(file, bad, 0, 0, count); }, CURF_ERROR_INVALID_ARGUMENT);
    refuses([&] { cp::read_sar_metadata(file, scalar_only, 1, 4, 2); },
            CURF_ERROR_INVALID_ARGUMENT);
    refuses([&] { cp::read_sar_metadata(file, {}, 0, 0, 0); }, CURF_ERROR_INVALID_ARGUMENT);
    for (const auto& value : tx)
      require(value == -99, "Invalid metadata request partially wrote an earlier output");
    const auto empty = vector(static_cast<double*>(nullptr), 0);
    const cp::SarMetadataOutputs empty_outputs{nullptr,
                                               nullptr,
                                               nullptr,
                                               &empty.dl_tensor(),
                                               nullptr,
                                               nullptr};
    cp::read_sar_metadata(file, empty_outputs, 1, 5, 0);

    for (const char* mode : {"wrong_order", "wrong_scalar", "missing_srp", "no_signal"}) {
      cp::File other(directory / (std::string("sar_") + mode + ".cphd"));
      const auto expected =
          std::string_view(mode).starts_with("wrong") ? CURF_ERROR_IO : CURF_ERROR_NOT_SUPPORTED;
      refuses([&] { cp::read_sar_metadata(other, outputs, 0, 0, count); }, expected);
      // Omitted fields need not be present; selective native reads remain useful independently.
      if (std::string_view(mode) != "wrong_scalar")
        cp::read_sar_metadata(other, scalar_only, 1, 2, 2);
    }
    for (const auto& value : tx)
      require(value == -99, "Malformed or missing later fields partially wrote an earlier output");
    cp::File nonfinite(directory / "sar_nonfinite.cphd");
    cp::read_sar_metadata(nonfinite, outputs, 0, 0, count);
    require(std::isnan(tx[2]), "Native metadata helper imposed a finite-value processing policy");

    cp::File wide(directory / "sar_wide_record.cphd");
    cp::read_sar_metadata(wide, scalar_only, 0, 0, 2);
    require(selected[0] == 9.6e9 && selected[1] == 9.6e9 + 7,
            "Record larger than the staging target failed to make progress");
    cp::File oversized(directory / "sar_large_record.cphd");
    const auto one = vector(selected.data(), 1);
    const cp::SarMetadataOutputs one_output{nullptr,
                                            nullptr,
                                            nullptr,
                                            &one.dl_tensor(),
                                            nullptr,
                                            nullptr};
    refuses([&] { cp::read_sar_metadata(oversized, one_output, 0, 0, 1); },
            CURF_ERROR_NOT_SUPPORTED);
    cp::read_sar_metadata(oversized, empty_outputs, 1, 1, 0);

    // A file shortened after open reports I/O failure after any already decoded prefix.
    const auto shortened =
        directory / ("sar_shortened_runtime_" + std::to_string(getpid()) + ".cphd");
    std::filesystem::copy_file(directory / "sar_valid.cphd",
                               shortened,
                               std::filesystem::copy_options::overwrite_existing);
    cp::File short_file(shortened);
    std::filesystem::resize_file(shortened, 4096 + (1 << 20) + 64);
    refuses([&] { cp::read_sar_metadata(short_file, outputs, 0, 0, count); }, CURF_ERROR_IO);
    short_file.close();
    std::filesystem::remove(shortened);
  }

  void decoded(const std::filesystem::path& path) {
    cp::File file(path);
    std::array<std::complex<double>, 10> output;
    output.fill({42, -17});
    const auto view = curf::make_tensor_descriptor(output.data(),
                                                   std::array<std::int64_t, 2>{2, 3},
                                                   std::array<std::int64_t, 2>{4, 1},
                                                   DLDevice{kDLCPU, 0},
                                                   sizeof(output[0]));
    cp::read_signal_host<double>(file, view.dl_tensor(), 0, 1, 2);
    for (int row = 0; row < 2; ++row)
      for (int column = 0; column < 3; ++column) {
        const auto scale = row == 0 ? 2.0 : -1.0;
        require(
            output[1 + row * 4 + column] == std::complex<double>{(row + 1 + column / 4.0) * scale,
                                                                 (-row - 1 - column / 2.0) * scale},
            "File-aware CF8 decode/AmpSF differs from independent fixture");
      }
    require(output[0] == std::complex<double>{42, -17} && output[4] == output[0] &&
                output[9] == output[0],
            "Decoded output padding was overwritten");
    refuses([&] { cp::read_signal_host<float>(file, view.dl_tensor(), 0, 0, 2); },
            CURF_ERROR_INVALID_ARGUMENT);
    auto device_output = view.dl_tensor();
    device_output.device = {kDLCUDA, 0};
    refuses([&] { cp::read_signal_host<double>(file, device_output, 0, 1, 2); },
            CURF_ERROR_INVALID_ARGUMENT);
    const auto meta = file.metadata();
    require(meta.fourier_sign == (path.filename().string().starts_with("positive") ? 1 : -1),
            "SGN was transformed");
    std::vector<std::byte> raw(file.stored_signal_bytes(1, 1));
    file.read_stored_signal(raw, 1, 2, 1);
    require(raw[0] == std::byte{0x41} && raw[1] == std::byte{0x40}, "Raw CF8 bytes were converted");
    auto moved = std::move(file);
    refuses([&] { file.metadata(); }, CURF_ERROR_INVALID_ARGUMENT);
    require(moved.channel(1).samples == 3, "Move lost native file ownership");
    std::array<std::future<void>, 4> readers;
    for (auto& job : readers)
      job = std::async(std::launch::async, [&] {
        std::vector<std::byte> values(24);
        moved.read_stored_signal(values, 1, 2, 1);
        require(values == raw, "Concurrent positional reads changed bytes");
      });
    for (auto& job : readers) job.get();
  }

  void decoder_boundaries(const std::filesystem::path& path) {
    cp::File file(path);
    std::vector<std::byte> raw(file.stored_signal_bytes(0, 1));
    file.read_stored_signal(raw, 0, 1, 1);
    std::array<std::complex<float>, 3> result{};
    const auto output = curf::make_tensor_descriptor(result.data(),
                                                     std::array<std::int64_t, 2>{1, 3},
                                                     DLDevice{kDLCPU, 0});
    std::array<double, 1> factor{2.0};
    const auto scale = vector(factor.data(), 1);
    cp::decode_signal_host<float>(raw,
                                  &scale.dl_tensor(),
                                  output.dl_tensor(),
                                  cp::SampleFormat::cf8,
                                  1,
                                  3,
                                  cp::AmplitudeScaling::amp_sf);
    require(result[0] == std::complex<float>{2, -2}, "Explicit CF8 scale changed values");
    refuses(
        [&] {
          cp::decode_signal_host<float>(raw,
                                        nullptr,
                                        output.dl_tensor(),
                                        cp::SampleFormat::cf8,
                                        1,
                                        3,
                                        cp::AmplitudeScaling::amp_sf);
        },
        CURF_ERROR_INVALID_ARGUMENT);
    factor[0] = std::numeric_limits<double>::infinity();
    refuses(
        [&] {
          cp::decode_signal_host<float>(raw,
                                        &scale.dl_tensor(),
                                        output.dl_tensor(),
                                        cp::SampleFormat::cf8,
                                        1,
                                        3,
                                        cp::AmplitudeScaling::amp_sf);
        },
        CURF_ERROR_INVALID_ARGUMENT);
    factor[0] = std::numeric_limits<double>::max();
    refuses(
        [&] {
          cp::decode_signal_host<float>(raw,
                                        &scale.dl_tensor(),
                                        output.dl_tensor(),
                                        cp::SampleFormat::cf8,
                                        1,
                                        3,
                                        cp::AmplitudeScaling::amp_sf);
        },
        CURF_ERROR_INVALID_ARGUMENT);
    refuses(
        [&] {
          cp::decode_signal_host<float>(std::span<const std::byte>(raw).first(23),
                                        nullptr,
                                        output.dl_tensor(),
                                        cp::SampleFormat::cf8,
                                        1,
                                        3,
                                        cp::AmplitudeScaling::none);
        },
        CURF_ERROR_INVALID_ARGUMENT);
    const auto overlap =
        curf::make_tensor_descriptor(reinterpret_cast<std::complex<float>*>(raw.data()),
                                     std::array<std::int64_t, 2>{1, 3},
                                     DLDevice{kDLCPU, 0});
    refuses(
        [&] {
          cp::decode_signal_host<float>(raw,
                                        nullptr,
                                        overlap.dl_tensor(),
                                        cp::SampleFormat::cf8,
                                        1,
                                        3,
                                        cp::AmplitudeScaling::none);
        },
        CURF_ERROR_INVALID_ARGUMENT);
    cp::File unknown(path.parent_path() / "unknown.cphd");
    std::array<double, 2> pair{};
    const auto pair_view = curf::make_tensor_descriptor(pair.data(),
                                                        std::array<std::int64_t, 2>{1, 2},
                                                        DLDevice{kDLCPU, 0});
    unknown.read_stored_signal(raw, 0, 0, 1);
    refuses(
        [&] {
          cp::read_pvp_field<double>(unknown, pair_view.dl_tensor(), 0, 0, 1, "AddedPVP/Pair");
        },
        CURF_ERROR_NOT_SUPPORTED);
    const std::array<std::byte, 8> special{std::byte{0x7f},
                                           std::byte{0xa1},
                                           std::byte{0x23},
                                           std::byte{0x45},
                                           std::byte{0x80},
                                           std::byte{0},
                                           std::byte{0},
                                           std::byte{0}};
    const auto special_view = curf::make_tensor_descriptor(result.data(),
                                                           std::array<std::int64_t, 2>{1, 1},
                                                           DLDevice{kDLCPU, 0});
    cp::decode_signal_host<float>(special,
                                  nullptr,
                                  special_view.dl_tensor(),
                                  cp::SampleFormat::cf8,
                                  1,
                                  1,
                                  cp::AmplitudeScaling::none);
    require(std::bit_cast<std::uint32_t>(result[0].real()) == UINT32_C(0x7fa12345) &&
                std::bit_cast<std::uint32_t>(result[0].imag()) == UINT32_C(0x80000000),
            "Unscaled CF8 changed stored float bit patterns");
    cp::File shadow(path.parent_path() / "shadow_amp.cphd");
    require(!shadow.metadata().has_amp_sf, "Added field name was mistaken for declared AmpSF");
    cp::read_signal_host<float>(shadow, output.dl_tensor(), 0, 1, 1);
    require(result[0] == std::complex<float>{1, -1}, "Undeclared scale changed decoded samples");
    auto schema = file.pvp_schema();
    std::vector<std::byte> records(file.pvp_record_bytes(1));
    file.read_pvp_records(records, 0, 0, 1);
    schema.fields[0].format = "F4";
    const auto destination = vector(factor.data(), 1);
    refuses(
        [&] { cp::decode_pvp_field<double>(records, schema, destination.dl_tensor(), "AmpSF", 1); },
        CURF_ERROR_NOT_SUPPORTED);
    curf_error error = CURF_ERROR_INIT;
    auto* preserved = reinterpret_cast<curf_cphd_file*>(std::uintptr_t{1});
    const char absent[] = "/does-not-exist/curf-cphd";
    require(curf_cphd_open(absent, sizeof(absent) - 1, &preserved, &error) == CURF_ERROR_IO &&
                preserved == reinterpret_cast<curf_cphd_file*>(std::uintptr_t{1}) &&
                error.domain == CURF_ERROR_DOMAIN_SYSTEM && error.native_code != 0,
            "Open failure overwrote its output or lost native I/O diagnostics");
  }

  void nested_schema(const std::filesystem::path& directory) {
    cp::File file(directory / "nested.cphd");
    const auto schema = file.pvp_schema();
    const auto offset = [&](std::string_view name) {
      for (const auto& field : schema.fields)
        if (field.name == name) return field.offset_bytes;
      throw std::runtime_error("Missing qualified PVP field");
    };
    require(offset("TxAntenna/uACX") == 40 && offset("RcvAntenna/uACX") == 64 &&
                offset("AddedPVP/TxAntenna%2FuACX") == 88 && offset("AddedPVP/AmpSF") == 96,
            "Native nested/custom field identity was flattened");
    std::array<double, 3> values{};
    const auto output = curf::make_tensor_descriptor(values.data(),
                                                     std::array<std::int64_t, 2>{1, 3},
                                                     DLDevice{kDLCPU, 0});
    cp::read_pvp_field<double>(file, output.dl_tensor(), 0, 0, 1, "RcvAntenna/uACX");
    require(values == std::array<double, 3>{4, 5, 6}, "Nested native PVP values changed");
    cp::File unequal(directory / "unequal.cphd");
    require(unequal.channel(0).vectors == 3 && unequal.channel(1).vectors == 2 &&
                unequal.channel(1).samples == 4 && unequal.stored_signal_bytes(1, 2) == 64,
            "Unequal CPHD channel extents were conflated");
  }

  /** @brief Oversized XML character references must neither abort nor wrap to valid text. */
  void character_references(const std::filesystem::path& directory) {
    for (const auto& [name, expected] : {
             std::pair{"hex_padded", "channel-A"},
             std::pair{"decimal_padded", "channel-A"},
             std::pair{"hex_range", "channel-&#xffffffff;"},
             std::pair{"decimal_range", "channel-&#5000000000;"},
             std::pair{"decimal_wrap", "channel-&#4294967361;"},
         }) {
      cp::File file(directory / (std::string("charref_") + name + ".cphd"));
      require(file.channel(0).identifier == expected,
              "CPHD character reference overflowed or lost its literal fallback");
    }
  }

  void failures(const std::filesystem::path& directory) {
    for (const char* name : {"version.cphd"})
      refuses([&] { cp::File file(directory / name); }, CURF_ERROR_NOT_SUPPORTED);
    for (const char* name : {"namespace.cphd",
                             "duplicate.cphd",
                             "field.cphd",
                             "extent.cphd",
                             "truncated.cphd",
                             "absent.cphd",
                             "negative.cphd",
                             "overflow.cphd",
                             "channel_overlap.cphd",
                             "missing_offset.cphd",
                             "missing_size.cphd",
                             "missing_format.cphd",
                             "empty_field.cphd",
                             "empty_container.cphd",
                             "nested_missing_offset.cphd"})
      refuses([&] { cp::File file(directory / name); }, CURF_ERROR_IO);
    const auto truncated = directory / "truncated-after-open.cphd";
    std::filesystem::copy_file(directory / "valid.cphd",
                               truncated,
                               std::filesystem::copy_options::overwrite_existing);
    cp::File file(truncated);
    std::filesystem::resize_file(truncated, 8200);
    std::array<std::byte, 72> raw{};
    refuses([&] { file.read_stored_signal(raw, 0, 0, 3); }, CURF_ERROR_IO);
    refuses([&] { file.read_stored_signal(raw, 0, INT64_MAX, 1); }, CURF_ERROR_INVALID_ARGUMENT);
    file.read_stored_signal({}, 1, 3, 0);
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Expected fixture directory");
    require(cuInit(0) == CUDA_SUCCESS, "CUDA GPU/driver is required");
    CUcontext before = nullptr, after = nullptr;
    require(cuCtxGetCurrent(&before) == CUDA_SUCCESS && !before, "Host test began with a context");
    const std::filesystem::path directory(argv[1]);
    native_records(directory / "valid.cphd");
    sar_metadata(directory);
    decoder_boundaries(directory / "valid.cphd");
    for (const char* name :
         {"valid.cphd", "positive.cphd", "positive_lexical.cphd", "prefixed.cphd"})
      decoded(directory / name);
    nested_schema(directory);
    character_references(directory);
    failures(directory);
    require(cuCtxGetCurrent(&after) == CUDA_SUCCESS && !after,
            "Host CPHD operations initialized CUDA");
    std::cout << "CPHD native precision, decode, ownership, concurrent reads and failures passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
