// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cfenv>  // NOLINT(build/c++11): verify caller rounding-mode preservation.
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>  // NOLINT(build/c++17): installed C++20 consumer.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "curf/io/cphd_device.hpp"
#include "curf/io/cphd_writer.hpp"
#include "curf/tensor.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace cp = curf::io::cphd;
using curf_test::check;
using curf_test::require;

namespace {
  std::atomic<int> write_fault{0};
}

/** @brief Inject a short write followed by ENOSPC in the actual DSO's positional-write path. */
extern "C" ssize_t pwrite64(int fd, const void* bytes, size_t size, off64_t offset) {
  if (write_fault == 1) {
    write_fault = 2;
    size = std::min<std::size_t>(size, 1);
  } else if (write_fault == 2) {
    write_fault = 0;
    errno = ENOSPC;
    return -1;
  }
  return static_cast<ssize_t>(syscall(SYS_pwrite64, fd, bytes, size, offset));
}

namespace {
  /** @brief Assert public machine-readable failures rather than matching prose diagnostics. */
  template <typename Function>
  void refuses(Function function, curf_status status = CURF_ERROR_INVALID_ARGUMENT) {
    bool caught = false;
    try {
      function();
    } catch (const curf::Error& error) {
      caught = error.status() == status;
      if (!caught)
        std::cerr << "Expected status " << status << ", got " << error.status() << ": "
                  << error.what() << "\n";
    }
    if (!caught) std::cerr << "Missing expected status: " << status << "\n";
    require(caught, "CPHD authoring did not report the expected failure");
  }

  /** @brief Construct product metadata from independently authored plain values, without a File. */
  cp::ProductMetadata load_metadata(const std::filesystem::path& path) {
    std::ifstream input(path);
    std::uint64_t count = 0;
    input >> count;
    require(input.good() && count < 1000000, "Invalid authoring metadata fixture");
    cp::ProductMetadata result;
    for (std::uint64_t i = 0; i < count; ++i) {
      cp::MetadataEntry entry{};
      input >> entry.parent >> entry.kind >> std::quoted(entry.name) >> std::quoted(entry.value);
      require(!input.fail(), "Truncated authoring metadata fixture");
      result.entries.push_back(std::move(entry));
    }
    return result;
  }

  /** @brief Populate native PVP/support bytes in reverse order to exercise bounded merged coverage.
   */
  void copy_auxiliary(cp::File& input,
                      cp::Writer& output,
                      const std::uint64_t* amp_bits = nullptr) {
    for (std::uint64_t channel = 0; channel < input.metadata().channel_count; ++channel) {
      const auto info = input.channel(channel);
      std::vector<std::byte> record(input.pvp_record_bytes(1));
      for (auto row = info.vectors; row-- > 0;) {
        input.read_pvp_records(record, channel, row, 1);
        if (amp_bits && channel == 0 && row == 0) {
          const auto& fields = input.pvp_schema().fields;
          const auto field = std::find_if(fields.begin(), fields.end(), [](const auto& item) {
            return item.name == "AmpSF";
          });
          require(field != fields.end(), "Fixture AmpSF is absent");
          for (int i = 0; i < 8; ++i)
            record[field->offset_bytes + i] = static_cast<std::byte>(*amp_bits >> ((7 - i) * 8));
        }
        output.write_pvp_records(record, channel, row, 1);
      }
    }
    for (std::uint64_t index = 0; index < cp::support_array_count(input); ++index) {
      const auto info = cp::support_array_info(input, index);
      std::vector<std::byte> row(info.columns * info.bytes_per_element);
      for (auto first = info.rows; first-- > 0;) {
        cp::read_support_array(input, row, index, first, 1);
        output.write_support_array(row, index, first, 1);
      }
    }
  }

  /** @brief Check byte identity independently for all payloads after any raw/numerical write path.
   */
  void equal_payloads(cp::File& expected, const std::filesystem::path& result) {
    cp::File actual(result);
    require(actual.metadata().sample_format == expected.metadata().sample_format &&
                actual.metadata().sample_domain == expected.metadata().sample_domain &&
                actual.metadata().fourier_sign == expected.metadata().fourier_sign,
            "Writer changed encoding/domain/sign");
    for (std::uint64_t channel = 0; channel < expected.metadata().channel_count; ++channel) {
      const auto count = expected.channel(channel).vectors;
      std::vector<std::byte> a(expected.stored_signal_bytes(channel, count)), b(a.size());
      expected.read_stored_signal(a, channel, 0, count);
      actual.read_stored_signal(b, channel, 0, count);
      require(a == b, "Writer failed native signal preservation");
      a.resize(expected.pvp_record_bytes(count));
      b.resize(a.size());
      expected.read_pvp_records(a, channel, 0, count);
      actual.read_pvp_records(b, channel, 0, count);
      require(a == b, "Writer failed native PVP preservation");
    }
    for (std::uint64_t index = 0; index < cp::support_array_count(expected); ++index) {
      const auto info = cp::support_array_info(expected, index);
      std::vector<std::byte> a(info.rows * info.columns * info.bytes_per_element), b(a.size());
      cp::read_support_array(expected, a, index, 0, info.rows);
      cp::read_support_array(actual, b, index, 0, info.rows);
      require(a == b, "Writer failed support payload preservation");
    }
  }

  /** @brief Preserve a required but empty ReleaseInfo element and its empty native header value. */
  void empty_release_info(const std::filesystem::path& base) {
    cp::File source(base.string() + ".cphd");
    const auto original = cp::read_product_metadata(source);
    const auto found =
        std::find_if(original.entries.begin(), original.entries.end(), [](const auto& e) {
          return e.kind == CURF_CPHD_METADATA_ELEMENT && e.name == "ReleaseInfo";
        });
    require(found != original.entries.end(), "Fixture has no ReleaseInfo element");
    const auto index = static_cast<std::uint64_t>(found - original.entries.begin());
    for (const bool omit_text : {false, true}) {
      cp::ProductMetadata metadata;
      std::vector<std::uint64_t> remap(original.entries.size());
      for (std::size_t i = 0; i < original.entries.size(); ++i) {
        auto entry = original.entries[i];
        if (entry.parent == index && entry.kind == CURF_CPHD_METADATA_TEXT) {
          if (omit_text) continue;
          entry.value.clear();
        }
        if (entry.parent != CURF_CPHD_METADATA_ROOT) entry.parent = remap[entry.parent];
        remap[i] = metadata.entries.size();
        metadata.entries.push_back(std::move(entry));
      }
      const auto output =
          base.string() + (omit_text ? ".release-no-text.cphd" : ".release-empty.cphd");
      std::filesystem::remove(output);
      cp::Writer writer(output, metadata);
      copy_auxiliary(source, writer);
      for (std::uint64_t channel = 0; channel < source.metadata().channel_count; ++channel) {
        const auto count = source.channel(channel).vectors;
        std::vector<std::byte> bytes(source.stored_signal_bytes(channel, count));
        source.read_stored_signal(bytes, channel, 0, count);
        writer.write_stored_signal(bytes, channel, 0, count);
      }
      writer.finalize();
      writer.close();
      equal_payloads(source, output);
      std::ifstream stream(output, std::ios::binary);
      std::string actual(4096, '\0');
      stream.read(actual.data(), actual.size());
      require(actual.find("\nRELEASE_INFO := \n") != std::string::npos,
              "Empty ReleaseInfo did not produce an empty native header value");
      cp::File result(output);
      const auto roundtrip = cp::read_product_metadata(result);
      bool element_present = false;
      for (std::size_t i = 0; i < roundtrip.entries.size(); ++i) {
        const auto& entry = roundtrip.entries[i];
        if (entry.kind != CURF_CPHD_METADATA_ELEMENT || entry.name != "ReleaseInfo") continue;
        element_present = true;
        for (const auto& child : roundtrip.entries)
          if (child.parent == i && child.kind == CURF_CPHD_METADATA_TEXT)
            require(child.value.empty(), "Writer manufactured release guidance");
      }
      require(element_present, "Writer dropped required empty ReleaseInfo");
    }
    auto missing = original;
    missing.entries[index].name = "MissingReleaseInfo";
    const auto invalid = base.string() + ".invalid-release.cphd";
    std::filesystem::remove(invalid);
    refuses([&] { cp::Writer writer(invalid, missing); }, CURF_ERROR_IO);
    auto nested = original;
    nested.add_element(index, "UnexpectedChild");
    refuses([&] { cp::Writer writer(invalid, nested); }, CURF_ERROR_IO);
    auto multiline = original;
    for (auto& entry : multiline.entries)
      if (entry.parent == index && entry.kind == CURF_CPHD_METADATA_TEXT)
        entry.value = "first line\nsecond line";
    refuses([&] { cp::Writer writer(invalid, multiline); });
  }

  /** @brief Exercise original-data preservation, structured edits and creation without input
   * owners.
   */
  template <typename T>
  void profile(const std::filesystem::path& base, bool host_only = false) {
    cp::File file(base.string() + ".cphd");
    const auto output = base.string() + (sizeof(T) == 4 ? ".written-float.cphd" : ".written.cphd");
    std::filesystem::remove(output);
    auto metadata = load_metadata(base.string() + ".metadata");
    cp::Writer writer(output, metadata);
    require(!std::filesystem::exists(output), "Unfinalized product became visible");
    const auto pending = writer.status();
    require(pending.pending_signal_vectors == 5 && pending.pending_pvp_vectors == 5 &&
                pending.pending_support_rows == 8,
            "Initial coverage ignored declared payloads");
    refuses([&] { writer.finalize(); });
    // Native metadata is copied at creation, not retained through borrowed caller values.
    metadata.entries.clear();
    copy_auxiliary(file, writer);
    for (int channel = 0; channel < 2; ++channel) {
      const auto info = file.channel(channel);
      std::vector<std::complex<T>> samples(info.vectors * info.samples);
      auto view =
          curf::make_tensor_descriptor(samples.data(),
                                       std::array<std::int64_t, 2>{info.vectors, info.samples},
                                       DLDevice{kDLCPU, 0});
      cp::read_signal_host<T>(file, view.dl_tensor(), channel, 0, info.vectors);
      if (channel == 0 || host_only) {
        cp::write_signal_host<T>(writer,
                                 view.dl_tensor(),
                                 channel,
                                 0,
                                 info.vectors,
                                 cp::WriteConversion::float_narrowing);
      } else {
        curf_test::Stream stream;
        curf_test::Buffer<std::complex<T>> gpu(samples.size() * 2);
        for (std::size_t i = 0; i < samples.size(); ++i) gpu.data[i * 2] = samples[i];
        auto strided = curf_test::matrix(gpu, info.vectors, info.samples, info.samples * 2, 2);
        curf_test::Buffer<double> factors(info.vectors * 2);
        for (std::int64_t row = 0; row < info.vectors; ++row)
          factors.data[row * 2] = std::array<double, 3>{0.5, 2, -1}[row];
        auto scale_view = curf::make_tensor_descriptor(factors.data,
                                                       std::array<std::int64_t, 1>{info.vectors},
                                                       std::array<std::int64_t, 1>{2},
                                                       DLDevice{kDLCUDAManaged, 0});
        check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
        refuses(
            [&] {
              cp::write_signal_device<T>(writer,
                                         strided.dl_tensor(),
                                         &scale_view.dl_tensor(),
                                         channel,
                                         0,
                                         info.vectors,
                                         cp::WriteConversion::float_narrowing,
                                         stream.value);
            },
            CURF_ERROR_NOT_SUPPORTED);
        cudaGraph_t graph = nullptr;
        check(cudaStreamEndCapture(stream.value, &graph));
        check(cudaGraphDestroy(graph));
        cp::write_signal_device<T>(writer,
                                   strided.dl_tensor(),
                                   &scale_view.dl_tensor(),
                                   channel,
                                   0,
                                   info.vectors,
                                   cp::WriteConversion::float_narrowing,
                                   stream.value);
      }
    }
    require(writer.status().coverage_intervals == 8,
            "Adjacent writes did not merge their coverage");
    writer.finalize();
    writer.finalize();
    require(writer.status().finalized && !writer.status().poisoned, "Final state is incorrect");
    writer.close();
    equal_payloads(file, output);
    refuses([&] { cp::Writer duplicate(output, cp::read_product_metadata(file)); }, CURF_ERROR_IO);
    // A metadata-preserving raw copy remains exact without decoding/re-encoding signal or PVPs.
    const auto copied = base.string() + ".copied.cphd";
    std::filesystem::remove(copied);
    auto edited = cp::read_product_metadata(file);
    for (std::size_t i = 0; i < edited.entries.size(); ++i)
      if (edited.entries[i].name == "CoreName")
        for (auto& entry : edited.entries)
          if (entry.parent == i && entry.kind == CURF_CPHD_METADATA_TEXT)
            entry.value += " cuRF edit";
    edited.entries.push_back({0, CURF_CPHD_METADATA_HEADER, "REVIEW_BLOCK_NOTE", "native copy"});
    cp::Writer raw(copied, edited);
    copy_auxiliary(file, raw);
    for (int channel = 0; channel < 2; ++channel) {
      const auto count = file.channel(channel).vectors;
      std::vector<std::byte> bytes(file.stored_signal_bytes(channel, count));
      file.read_stored_signal(bytes, channel, 0, count);
      raw.write_stored_signal(bytes, channel, 0, count);
    }
    raw.finalize();
    equal_payloads(file, copied);
    cp::File edited_file(copied);
    const auto snapshot = cp::read_product_metadata(edited_file);
    bool preserved_header = false;
    for (const auto& entry : snapshot.entries)
      if (entry.kind == CURF_CPHD_METADATA_HEADER && entry.name == "REVIEW_BLOCK_NOTE")
        preserved_header = entry.value == "native copy";
    require(preserved_header && edited_file.metadata().xml.find("cuRF edit") != std::string::npos,
            "Structured metadata edits or additional headers were lost");
    const auto requirements = cp::signal_read_requirements<float>(file, 0, 3);
    require(requirements.stored_signal_bytes == file.stored_signal_bytes(0, 3) &&
                requirements.output_bytes == 3 * 5 * 8 && requirements.pinned_host_bytes % 8 == 0,
            "Staging estimates ignored encoding/alignment/output precision");
  }

  /** @brief Reject lossy/invalid writes transactionally and leave incomplete products repairable.
   */
  void failures(const std::filesystem::path& base) {
    cp::File file(base.string() + ".cphd");
    const auto path = base.string() + ".failure.cphd";
    std::filesystem::remove(path);
    std::vector<std::complex<double>> values(15, {1, 2});
    auto view = curf::make_tensor_descriptor(values.data(),
                                             std::array<std::int64_t, 2>{3, 5},
                                             DLDevice{kDLCPU, 0});
    {
      cp::Writer writer(path, cp::read_product_metadata(file));
      refuses([&] {
        cp::write_signal_host<double>(writer,
                                      view.dl_tensor(),
                                      0,
                                      0,
                                      3,
                                      cp::WriteConversion::float_narrowing);
      });
      copy_auxiliary(file, writer);
      std::array<double, 3> wrong_factors{0.5, 2, -0.5};
      auto factors = curf::make_tensor_descriptor(wrong_factors.data(),
                                                  std::array<std::int64_t, 1>{3},
                                                  DLDevice{kDLCPU, 0});
      refuses([&] {
        cp::write_signal_host<double>(writer,
                                      view.dl_tensor(),
                                      &factors.dl_tensor(),
                                      0,
                                      0,
                                      3,
                                      cp::WriteConversion::float_narrowing);
      });
      require(writer.status().pending_signal_vectors == 5 && !writer.status().poisoned,
              "Conflicting supplied factors changed coverage or poisoned the writer");
      values.back() = {std::numeric_limits<double>::quiet_NaN(), 0};
      refuses([&] {
        cp::write_signal_host<double>(writer,
                                      view.dl_tensor(),
                                      0,
                                      0,
                                      3,
                                      cp::WriteConversion::float_narrowing);
      });
      require(writer.status().pending_signal_vectors == 5 && !writer.status().poisoned,
              "Invalid numerical data changed file coverage");
      values.back() = {1, 2};
      cp::write_signal_host<double>(writer,
                                    view.dl_tensor(),
                                    0,
                                    0,
                                    3,
                                    cp::WriteConversion::float_narrowing);
      refuses([&] {
        cp::write_signal_host<double>(writer,
                                      view.dl_tensor(),
                                      0,
                                      0,
                                      3,
                                      cp::WriteConversion::float_narrowing);
      });
      std::vector<std::byte> record(file.pvp_record_bytes(1));
      file.read_pvp_records(record, 0, 0, 1);
      refuses([&] { writer.write_pvp_records(record, 0, 0, 1); });
      refuses([&] { writer.finalize(); });
    }
    require(!std::filesystem::exists(path), "Destructor published an incomplete product");
    {
      cp::Writer writer(path, cp::read_product_metadata(file));
      copy_auxiliary(file, writer);
      write_fault = 1;
      refuses(
          [&] {
            cp::write_signal_host<double>(writer,
                                          view.dl_tensor(),
                                          0,
                                          0,
                                          3,
                                          cp::WriteConversion::float_narrowing);
          },
          CURF_ERROR_IO);
      require(writer.status().poisoned, "Partial disk write did not poison writer");
      refuses([&] { writer.finalize(); });
    }
    require(!std::filesystem::exists(path), "Disk failure published an incomplete product");
    {
      cp::Writer writer(path, cp::read_product_metadata(file));
      copy_auxiliary(file, writer);
      for (int channel = 0; channel < 2; ++channel) {
        const auto count = file.channel(channel).vectors;
        std::vector<std::byte> bytes(file.stored_signal_bytes(channel, count));
        file.read_stored_signal(bytes, channel, 0, count);
        writer.write_stored_signal(bytes, channel, 0, count);
      }
      {
        std::ofstream sentinel(path);
        sentinel << "preserve me";
      }
      refuses([&] { writer.finalize(); }, CURF_ERROR_IO);
      require(writer.status().poisoned, "Failed publication did not poison writer");
      std::ifstream sentinel(path);
      std::string line;
      std::getline(sentinel, line);
      require(line == "preserve me", "Exclusive publication replaced the destination");
    }
    std::filesystem::remove(path);
  }

  /** @brief Invalid native scales refuse numerical writes, while raw preservation stays available.
   */
  void scale_failures(const std::filesystem::path& directory) {
    cp::File source(directory / "author_CF8_FX_-1.cphd");
    std::array<std::complex<double>, 15> values{};
    values.fill({1, 2});
    auto view = curf::make_tensor_descriptor(values.data(),
                                             std::array<std::int64_t, 2>{3, 5},
                                             DLDevice{kDLCPU, 0});
    const std::array<std::uint64_t, 4> invalid{0,
                                               UINT64_C(0x7ff0000000000000),
                                               UINT64_C(0x7ff8000000000000),
                                               1};
    for (std::size_t index = 0; index < invalid.size(); ++index) {
      const auto path = directory / ("scale-refusal-" + std::to_string(index) + ".cphd");
      cp::Writer writer(path, cp::read_product_metadata(source), cp::CreateMode::replace);
      copy_auxiliary(source, writer, &invalid[index]);
      refuses([&] {
        cp::write_signal_host<double>(writer,
                                      view.dl_tensor(),
                                      0,
                                      0,
                                      3,
                                      cp::WriteConversion::float_narrowing);
      });
      require(writer.status().pending_signal_vectors == 5 && !writer.status().poisoned,
              "Invalid scale modified coverage or poisoned a recoverable writer");
      for (int channel = 0; channel < 2; ++channel) {
        const auto count = source.channel(channel).vectors;
        std::vector<std::byte> raw(source.stored_signal_bytes(channel, count));
        source.read_stored_signal(raw, channel, 0, count);
        writer.write_stored_signal(raw, channel, 0, count);
      }
      writer.finalize();
    }
    // Removing optional AmpSF is a structured edit. Original bytes become uninterpreted record
    // padding; no collection facts or numerical scale are fabricated by the writer.
    auto metadata = cp::read_product_metadata(source);
    std::vector<std::uint64_t> mapping(metadata.entries.size(), UINT64_MAX);
    cp::ProductMetadata unscaled;
    for (std::size_t i = 0; i < metadata.entries.size(); ++i) {
      auto entry = metadata.entries[i];
      if (entry.name == "AmpSF" ||
          (entry.parent != CURF_CPHD_METADATA_ROOT && mapping[entry.parent] == UINT64_MAX))
        continue;
      mapping[i] = unscaled.entries.size();
      if (entry.parent != CURF_CPHD_METADATA_ROOT) entry.parent = mapping[entry.parent];
      unscaled.entries.push_back(std::move(entry));
    }
    cp::Writer writer(directory / "unscaled.cphd", unscaled, cp::CreateMode::replace);
    std::array<double, 3> factors{1, 1, 1};
    auto scale = curf::make_tensor_descriptor(factors.data(),
                                              std::array<std::int64_t, 1>{3},
                                              DLDevice{kDLCPU, 0});
    refuses([&] {
      cp::write_signal_host<double>(writer,
                                    view.dl_tensor(),
                                    &scale.dl_tensor(),
                                    0,
                                    0,
                                    3,
                                    cp::WriteConversion::float_narrowing);
    });
    cp::write_signal_host<double>(writer,
                                  view.dl_tensor(),
                                  0,
                                  0,
                                  3,
                                  cp::WriteConversion::float_narrowing);
    copy_auxiliary(source, writer);
    std::vector<std::byte> second(source.stored_signal_bytes(1, 2));
    source.read_stored_signal(second, 1, 0, 2);
    writer.write_stored_signal(second, 1, 0, 2);
    writer.finalize();
    cp::File result(directory / "unscaled.cphd");
    require(!result.metadata().has_amp_sf, "Structured AmpSF removal was ignored");
    std::array<std::complex<double>, 15> decoded{};
    auto output = curf::make_tensor_descriptor(decoded.data(),
                                               std::array<std::int64_t, 2>{3, 5},
                                               DLDevice{kDLCPU, 0});
    cp::read_signal_host<double>(result, output.dl_tensor(), 0, 0, 3);
    require(decoded == values, "Unscaled writing applied an undeclared AmpSF");
  }

  /** @brief Quantization is ties-to-even under every caller rounding mode, without saturation. */
  void rounding(const std::filesystem::path& directory) {
    cp::File file(directory / "author_CI2_FX_-1.cphd");
    const std::array<double, 5> real{0.5, 1.5, 2.5, -1.5, -2.5};
    const std::array<double, 5> imag{126.5, -127.5, -0.5, 125.5, -126.5};
    const std::array<int, 5> expected_real{0, 2, 2, -2, -2}, expected_imag{126, -128, 0, 126, -126};
    const auto previous = std::fegetround();
    for (int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
      const auto path = directory / ("quantized_" + std::to_string(mode) + ".cphd");
      std::filesystem::remove(path);
      cp::Writer writer(path, cp::read_product_metadata(file));
      copy_auxiliary(file, writer);
      std::array<std::complex<double>, 15> values{};
      for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 5; ++column) {
          const auto factor = std::array<double, 3>{0.5, 2, -1}[row];
          values[row * 5 + column] = {real[column] * factor, imag[column] * factor};
        }
      auto view = curf::make_tensor_descriptor(values.data(),
                                               std::array<std::int64_t, 2>{3, 5},
                                               DLDevice{kDLCPU, 0});
      require(std::fesetround(mode) == 0, "Cannot select test rounding mode");
      refuses([&] { cp::write_signal_host<double>(writer, view.dl_tensor(), 0, 0, 3); });
      require(writer.status().pending_signal_vectors == 5,
              "Rejected quantization changed coverage");
      const auto saved = values.back();
      values.back() = {1e20, 0};
      refuses([&] {
        cp::write_signal_host<double>(writer,
                                      view.dl_tensor(),
                                      0,
                                      0,
                                      3,
                                      cp::WriteConversion::integer_rounding);
      });
      values.back() = saved;
      cp::write_signal_host<double>(writer,
                                    view.dl_tensor(),
                                    0,
                                    0,
                                    3,
                                    cp::WriteConversion::integer_rounding);
      require(std::fegetround() == mode, "Writer changed caller rounding mode");
      const auto count = file.channel(1).vectors;
      std::vector<std::byte> second(file.stored_signal_bytes(1, count));
      file.read_stored_signal(second, 1, 0, count);
      writer.write_stored_signal(second, 1, 0, count);
      writer.finalize();
      cp::File result(path);
      std::array<std::byte, 30> raw{};
      result.read_stored_signal(raw, 0, 0, 3);
      for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 5; ++col) {
          require(std::to_integer<unsigned int>(raw[(row * 5 + col) * 2]) ==
                          static_cast<unsigned int>(expected_real[col] & 255) &&
                      std::to_integer<unsigned int>(raw[(row * 5 + col) * 2 + 1]) ==
                          static_cast<unsigned int>(expected_imag[col] & 255),
                  "Integer quantization depended on caller rounding or clipped a value");
        }
    }
    static_cast<void>(std::fesetround(previous));
  }

  /** @brief Native field encoding preserves integer bits, other fields and caller padding. */
  void encode_native(cp::File& file) {
    const auto& schema = file.pvp_schema();
    std::vector<std::byte> records(schema.record_bytes * 3, std::byte{0xA5});
    std::array<double, 3> values{0.5, 2, -1}, decoded{};
    auto input = curf::make_tensor_descriptor(values.data(),
                                              std::array<std::int64_t, 1>{3},
                                              DLDevice{kDLCPU, 0});
    auto output = curf::make_tensor_descriptor(decoded.data(),
                                               std::array<std::int64_t, 1>{3},
                                               DLDevice{kDLCPU, 0});
    cp::encode_pvp_field<double>(input.dl_tensor(), schema, records, "AmpSF", 3);
    cp::decode_pvp_field<double>(records, schema, output.dl_tensor(), "AmpSF", 3);
    require(values == decoded && records[0] == std::byte{0xA5},
            "Native encoding changed other fields");
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2 || argc == 3, "Supply authoring fixture directory and optional --external");
    const std::filesystem::path directory(argv[1]);
    const bool host_only = argc == 3 && std::string(argv[2]) == "--host-only";
    if (argc == 3 && !host_only) {
      require(std::string(argv[2]) == "--external", "Unknown test mode");
      for (const auto* encoding : {"CF8", "CI4", "CI2"})
        for (const auto* domain : {"FX", "TOA"})
          for (int sign : {-1, 1}) {
            const auto base = directory / (std::string("author_") + encoding + "_" + domain + "_" +
                                           std::to_string(sign));
            cp::File input(base.string() + ".cphd");
            equal_payloads(input, base.string() + ".external.cphd");
          }
      return 0;
    }
    for (const auto* encoding : {"CF8", "CI4", "CI2"})
      for (const auto* domain : {"FX", "TOA"})
        for (int sign : {-1, 1}) {
          const auto base = directory / (std::string("author_") + encoding + "_" + domain + "_" +
                                         std::to_string(sign));
          profile<float>(base, host_only);
          profile<double>(base, host_only);
        }
    const auto base = directory / "author_CF8_FX_-1";
    empty_release_info(base);
    failures(base);
    rounding(directory);
    scale_failures(directory);
    cp::File file(base.string() + ".cphd");
    encode_native(file);
    std::cout << "CPHD authoring profiles, native preservation and failure boundaries passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
