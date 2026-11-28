// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <barrier>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>  // NOLINT(build/c++17): installed C++20 consumer.
#include <iostream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "curf/io/cphd.hpp"
#include "curf/io/cphd_device.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace cp = curf::io::cphd;
using curf_test::Buffer;
using curf_test::check;
using curf_test::matrix;
using curf_test::require;
using curf_test::Stream;
using curf_test::vector_view;

namespace {

  /** @brief Refusals retain public status semantics without matching diagnostic prose. */
  template <typename Function>
  void refuses(Function call, curf_status status = CURF_ERROR_INVALID_ARGUMENT) {
    bool caught = false;
    try {
      call();
    } catch (const curf::Error& error) {
      caught = error.status() == status;
    }
    require(caught, "CPHD device call did not return the expected status");
  }

  /** @brief Independent fixture values, not values calculated by the host decoder. */
  template <typename T>
  std::complex<T> expected(int channel, int vector, int sample, bool scaled) {
    const T factor = scaled ? static_cast<T>(std::array<double, 3>{0.5, 2, -1}[vector]) : T{1};
    return {static_cast<T>(10 * channel + vector + sample / 4.0) * factor,
            static_cast<T>(-10 * channel - vector - sample / 2.0) * factor};
  }

  /** @brief Decode unaligned serialized bytes, strided scales and transposed/padded outputs. */
  template <typename T>
  void decode_cases(const std::filesystem::path& path, cudaStream_t stream) {
    cp::File file(path);
    std::vector<std::byte> bytes(file.stored_signal_bytes(1, 3));
    file.read_stored_signal(bytes, 1, 0, 3);
    Buffer<std::uint8_t> encoded(bytes.size() + 1);
    Buffer<double> factors(7);
    for (int i = 0; i < 3; ++i) factors[1 + 2 * i] = std::array<double, 3>{0.5, 2, -1}[i];
    const auto input = curf::make_tensor_descriptor(
        encoded.data,
        std::array<std::int64_t, 1>{static_cast<std::int64_t>(bytes.size())},
        DLDevice{kDLCUDAManaged, 0},
        1);
    const auto amp = curf::make_tensor_descriptor(factors.data,
                                                  std::array<std::int64_t, 1>{3},
                                                  std::array<std::int64_t, 1>{2},
                                                  DLDevice{kDLCUDAManaged, 0},
                                                  sizeof(double));
    check(cudaMemcpyAsync(encoded.data + 1,
                          bytes.data(),
                          bytes.size(),
                          cudaMemcpyHostToDevice,
                          stream));
    for (bool scaled : {false, true}) {
      Buffer<std::complex<T>> output(18);
      const std::complex<T> sentinel{42, -17};
      for (std::size_t i = 0; i < output.size; ++i) output[i] = sentinel;
      const auto out = matrix(output, 3, 3, 1, 5, 1);
      cp::decode_signal_device<T>(
          input.dl_tensor(),
          scaled ? &amp.dl_tensor() : nullptr,
          out.dl_tensor(),
          cp::SampleFormat::cf8,
          3,
          3,
          scaled ? cp::AmplitudeScaling::amp_sf : cp::AmplitudeScaling::none,
          stream);
      check(cudaStreamSynchronize(stream));
      for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
          require(output[1 + row + 5 * column] == expected<T>(1, row, column, scaled),
                  "Device CF8 values differ from independently packed fixtures");
      require(output[0] == sentinel && output[4] == sentinel && output[17] == sentinel,
              "Device CF8 decoder changed surrounding padding");
    }
  }

  /** @brief Span byte boundaries and launch tiles with independent finite IEEE bit patterns. */
  template <typename T>
  void bit_patterns(cudaStream_t stream) {
    constexpr int rows = 5, columns = 257;
    Buffer<std::uint8_t> encoded(rows * columns * 8);
    Buffer<std::complex<T>> result(rows * columns);
    Buffer<double> factors(rows);
    std::vector<std::complex<T>> truth(rows * columns);
    for (int row = 0; row < rows; ++row) {
      factors[row] = std::array<double, rows>{0.5, -1, 2, 0.125, 1}[row];
      for (int column = 0; column < columns; ++column) {
        T components[2];
        for (int part = 0; part < 2; ++part) {
          const auto i = static_cast<std::uint32_t>((row * columns + column) * 2 + part);
          // Clear the highest exponent bit: scaling by two remains finite; retain signs/mantissas.
          const std::uint32_t bits = (i * UINT32_C(2654435761)) & UINT32_C(0xbfffffff);
          const float value = std::bit_cast<float>(bits);
          components[part] = static_cast<T>(value) * static_cast<T>(factors[row]);
          for (int byte = 0; byte < 4; ++byte)
            encoded[(row * columns + column) * 8 + part * 4 + byte] =
                static_cast<std::uint8_t>(bits >> (24 - 8 * byte));
        }
        truth[row * columns + column] = {components[0], components[1]};
      }
    }
    const auto input = vector_view(encoded, rows * columns * 8);
    const auto amp = vector_view(factors, rows);
    const auto output = matrix(result, rows, columns, columns, 1);
    cp::decode_signal_device<T>(input.dl_tensor(),
                                &amp.dl_tensor(),
                                output.dl_tensor(),
                                cp::SampleFormat::cf8,
                                rows,
                                columns,
                                cp::AmplitudeScaling::amp_sf,
                                stream);
    check(cudaStreamSynchronize(stream));
    for (int i = 0; i < rows * columns; ++i)
      require(result[i] == truth[i], "CF8 device endian/scaling bit-pattern fixture differs");
  }

  /** @brief Qualify exact in-place float decoding and reject every wider/partial overlap. */
  void aliases_and_failures(const std::filesystem::path& path, cudaStream_t stream) {
    cp::File file(path);
    std::vector<std::byte> bytes(file.stored_signal_bytes(0, 3));
    file.read_stored_signal(bytes, 0, 0, 3);
    Buffer<std::uint8_t> storage(160);
    Buffer<std::complex<float>> output(10);
    Buffer<double> factors(3);
    const auto raw = vector_view(storage, 72);
    const auto in_place =
        curf::make_tensor_descriptor(reinterpret_cast<std::complex<float>*>(storage.data),
                                     std::array<std::int64_t, 2>{3, 3},
                                     DLDevice{kDLCUDAManaged, 0});
    check(
        cudaMemcpyAsync(storage.data, bytes.data(), bytes.size(), cudaMemcpyHostToDevice, stream));
    cp::decode_signal_device<float>(raw.dl_tensor(),
                                    nullptr,
                                    in_place.dl_tensor(),
                                    cp::SampleFormat::cf8,
                                    3,
                                    3,
                                    cp::AmplitudeScaling::none,
                                    stream);
    check(cudaStreamSynchronize(stream));
    const auto* decoded = reinterpret_cast<const std::complex<float>*>(storage.data);
    for (int i = 0; i < 9; ++i)
      require(decoded[i] == expected<float>(0, i / 3, i % 3, false), "In-place CF8 changed values");
    auto partial = in_place.dl_tensor();
    partial.byte_offset = 8;
    refuses([&] {
      cp::decode_signal_device<float>(raw.dl_tensor(),
                                      nullptr,
                                      partial,
                                      cp::SampleFormat::cf8,
                                      3,
                                      3,
                                      cp::AmplitudeScaling::none,
                                      stream);
    });
    auto wider = in_place.dl_tensor();
    wider.dtype.bits = 128;
    refuses([&] {
      cp::decode_signal_device<double>(raw.dl_tensor(),
                                       nullptr,
                                       wider,
                                       cp::SampleFormat::cf8,
                                       3,
                                       3,
                                       cp::AmplitudeScaling::none,
                                       stream);
    });
    const auto out = matrix(output, 3, 3, 3, 1);
    const auto scale = vector_view(factors, 3);
    refuses([&] {
      cp::decode_signal_device<float>(raw.dl_tensor(),
                                      nullptr,
                                      out.dl_tensor(),
                                      cp::SampleFormat::cf8,
                                      3,
                                      3,
                                      cp::AmplitudeScaling::amp_sf,
                                      stream);
    });
    refuses([&] {
      cp::decode_signal_device<float>(raw.dl_tensor(),
                                      &scale.dl_tensor(),
                                      out.dl_tensor(),
                                      cp::SampleFormat::cf8,
                                      3,
                                      3,
                                      cp::AmplitudeScaling::none,
                                      stream);
    });
    refuses([&] {
      cp::decode_signal_device<double>(raw.dl_tensor(),
                                       nullptr,
                                       out.dl_tensor(),
                                       cp::SampleFormat::cf8,
                                       3,
                                       3,
                                       cp::AmplitudeScaling::none,
                                       stream);
    });
    refuses(
        [&] {
          cp::decode_signal_device<float>(raw.dl_tensor(),
                                          nullptr,
                                          out.dl_tensor(),
                                          static_cast<cp::SampleFormat>(3),
                                          3,
                                          3,
                                          cp::AmplitudeScaling::none,
                                          stream);
        },
        CURF_ERROR_NOT_SUPPORTED);
    auto short_bytes = raw.dl_tensor();
    std::int64_t short_size = 71;
    short_bytes.shape = &short_size;
    refuses([&] {
      cp::decode_signal_device<float>(short_bytes,
                                      nullptr,
                                      out.dl_tensor(),
                                      cp::SampleFormat::cf8,
                                      3,
                                      3,
                                      cp::AmplitudeScaling::none,
                                      stream);
    });
    auto strided_bytes = raw.dl_tensor();
    std::int64_t stride = 2;
    strided_bytes.strides = &stride;
    refuses([&] {
      cp::decode_signal_device<float>(strided_bytes,
                                      nullptr,
                                      out.dl_tensor(),
                                      cp::SampleFormat::cf8,
                                      3,
                                      3,
                                      cp::AmplitudeScaling::none,
                                      stream);
    });
    auto host = out.dl_tensor();
    host.device = {kDLCPU, 0};
    refuses([&] {
      cp::decode_signal_device<float>(raw.dl_tensor(),
                                      nullptr,
                                      host,
                                      cp::SampleFormat::cf8,
                                      3,
                                      3,
                                      cp::AmplitudeScaling::none,
                                      stream);
    });
    const auto no_bytes = vector_view(storage, 0);
    const auto no_samples = matrix(output, 0, 3, 3, 1);
    cp::decode_signal_device<float>(no_bytes.dl_tensor(),
                                    nullptr,
                                    no_samples.dl_tensor(),
                                    cp::SampleFormat::cf8,
                                    0,
                                    3,
                                    cp::AmplitudeScaling::none,
                                    stream);
    // Capture refusal must neither mutate output nor invalidate the caller's empty capture.
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    refuses(
        [&] {
          cp::decode_signal_device<float>(raw.dl_tensor(),
                                          nullptr,
                                          out.dl_tensor(),
                                          cp::SampleFormat::cf8,
                                          3,
                                          3,
                                          cp::AmplitudeScaling::none,
                                          stream);
        },
        CURF_ERROR_NOT_SUPPORTED);
    refuses([&] { cp::read_signal_device<float>(file, out.dl_tensor(), 0, 0, 3, stream); },
            CURF_ERROR_NOT_SUPPORTED);
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphDestroy(graph));
    // Unscaled float decoding is a bit-preserving endian operation, including signed zero/NaN.
    const std::array<std::uint8_t, 8> special{0x7f, 0xa1, 0x23, 0x45, 0x80, 0, 0, 0};
    check(cudaMemcpyAsync(storage.data, special.data(), 8, cudaMemcpyHostToDevice, stream));
    const auto one_raw = vector_view(storage, 8);
    const auto one_out = matrix(output, 1, 1, 1, 1);
    cp::decode_signal_device<float>(one_raw.dl_tensor(),
                                    nullptr,
                                    one_out.dl_tensor(),
                                    cp::SampleFormat::cf8,
                                    1,
                                    1,
                                    cp::AmplitudeScaling::none,
                                    stream);
    check(cudaStreamSynchronize(stream));
    require(std::bit_cast<std::uint32_t>(output[0].real()) == UINT32_C(0x7fa12345) &&
                std::bit_cast<std::uint32_t>(output[0].imag()) == UINT32_C(0x80000000),
            "Unscaled device CF8 changed stored float bits");
  }

  /** @brief Reuse/grow private staging across streams, moves, file failures and close-before-wait.
   */
  void retained_reads(const std::filesystem::path& path) {
    Stream first, second;
    Buffer<std::complex<float>> a(3), b(9);
    Buffer<std::complex<double>> c(3);
    const auto av = matrix(a, 1, 3, 3, 1), bv = matrix(b, 3, 3, 3, 1);
    const auto cv = matrix(c, 1, 3, 3, 1);
    cp::File file(path);
    cp::read_signal_device<float>(file, av.dl_tensor(), 0, 0, 1, first.value);
    cp::read_signal_device<float>(file, bv.dl_tensor(), 1, 0, 3, second.value);
    cp::read_signal_device<double>(file, cv.dl_tensor(), 0, 2, 1, first.value);
    refuses([&] { cp::read_signal_device<float>(file, av.dl_tensor(), 0, 3, 1, first.value); });
    cp::File moved = std::move(file);
    moved.close();
    // Close drains the tracked private use without requiring a prior user stream synchronization.
    for (int i = 0; i < 3; ++i) {
      require(a[i] == expected<float>(0, 0, i, true),
              "Earlier upload changed during staging reuse");
      require(c[i] == expected<double>(0, 2, i, true), "Double decode/close changed values");
    }
    for (int i = 0; i < 9; ++i)
      require(b[i] == expected<float>(1, i / 3, i % 3, true), "Cross-stream/growth changed values");
    cp::File unscaled(path.parent_path() / "shadow_amp.cphd");
    cp::read_signal_device<float>(unscaled, av.dl_tensor(), 0, 1, 1, second.value);
    unscaled.close();
    for (int i = 0; i < 3; ++i)
      require(a[i] == expected<float>(0, 1, i, false), "Undeclared scale affected device read");
  }

  /** @brief Reject invalid host-observed scales before upload, then reuse the same staging safely.
   */
  void factor_failures(const std::filesystem::path& path, cudaStream_t stream) {
    Buffer<std::complex<float>> output(3);
    const auto out = matrix(output, 1, 3, 3, 1);
    for (const auto* name : {"nan_amp.cphd", "huge_amp.cphd"}) {
      cp::File file(path.parent_path() / name);
      for (int i = 0; i < 3; ++i) output[i] = {42, -17};
      refuses([&] { cp::read_signal_device<float>(file, out.dl_tensor(), 0, 0, 1, stream); });
      check(cudaStreamSynchronize(stream));
      for (int i = 0; i < 3; ++i)
        require(output[i] == std::complex<float>{42, -17}, "Invalid factor mutated device output");
      cp::read_signal_device<float>(file, out.dl_tensor(), 0, 1, 1, stream);
      file.close();
      for (int i = 0; i < 3; ++i)
        require(output[i] == expected<float>(0, 1, i, true), "Staging failed after scale refusal");
    }
  }

  /** @brief Concurrent calls share staging safely while retaining independent strided outputs. */
  void concurrent_reads(const std::filesystem::path& path) {
    cp::File file(path);
    std::barrier start(2);
    std::array<std::exception_ptr, 2> failures{};
    std::array<std::thread, 2> workers;
    for (int channel = 0; channel < 2; ++channel) {
      workers[channel] = std::thread([&, channel] {
        bool arrived = false;
        try {
          check(cudaSetDevice(0));
          Stream stream;
          Buffer<std::complex<float>> values(24);
          const auto output = matrix(values, 2, 3, 9, 2, 1);
          arrived = true;
          start.arrive_and_wait();
          for (int iteration = 0; iteration < 20; ++iteration) {
            const int first = iteration % 2;
            cp::read_signal_device<float>(file,
                                          output.dl_tensor(),
                                          channel,
                                          first,
                                          2,
                                          stream.value);
            check(cudaStreamSynchronize(stream.value));
            for (int row = 0; row < 2; ++row)
              for (int sample = 0; sample < 3; ++sample)
                require(values[1 + row * 9 + sample * 2] ==
                            expected<float>(channel, first + row, sample, true),
                        "Concurrent strided read corrupted another request's staging");
          }
        } catch (...) {
          if (!arrived) start.arrive_and_drop();
          failures[channel] = std::current_exception();
        }
      });
    }
    for (auto& worker : workers) worker.join();
    for (const auto& failure : failures)
      if (failure) std::rethrow_exception(failure);
  }

  /** @brief Exercise the host-reader boundary using a genuinely pinned, offset/strided tensor. */
  void pinned_read(const std::filesystem::path& path) {
    void* pinned{};
    check(cudaMallocHost(&pinned, 20 * sizeof(std::complex<double>)));
    auto* values = static_cast<std::complex<double>*>(pinned);
    try {
      for (int i = 0; i < 20; ++i) values[i] = {42, -17};
      const auto output = curf::make_tensor_descriptor(values,
                                                       std::array<std::int64_t, 2>{2, 3},
                                                       std::array<std::int64_t, 2>{8, 2},
                                                       DLDevice{kDLCUDAHost, 0},
                                                       sizeof(*values));
      cp::File file(path);
      cp::read_signal_host<double>(file, output.dl_tensor(), 1, 1, 2);
      for (int row = 0; row < 2; ++row)
        for (int sample = 0; sample < 3; ++sample)
          require(values[1 + row * 8 + sample * 2] == expected<double>(1, row + 1, sample, true),
                  "Pinned host read changed values or layout");
    } catch (...) {
      static_cast<void>(cudaFreeHost(values));
      throw;
    }
    check(cudaFreeHost(values));
  }

  /** @brief Reject a different live context and restore it when closing the bound owner. */
  void context_lifetime(const std::filesystem::path& path) {
    CUcontext previous = nullptr, other = nullptr;
    require(cuCtxGetCurrent(&previous) == CUDA_SUCCESS, "Cannot query initial context");
    CUdevice device = 0;
    require(cuCtxGetDevice(&device) == CUDA_SUCCESS &&
                cuCtxCreate(&other, nullptr, 0, device) == CUDA_SUCCESS,
            "Cannot create independent context");
    require(cuCtxSetCurrent(previous) == CUDA_SUCCESS, "Cannot restore initial context");
    {
      Stream stream;
      Buffer<std::complex<float>> output(3);
      const auto out = matrix(output, 1, 3, 3, 1);
      cp::File file(path);
      cp::read_signal_device<float>(file, out.dl_tensor(), 0, 0, 1, stream.value);
      require(cuCtxPushCurrent(other) == CUDA_SUCCESS, "Cannot enter independent context");
      {
        Stream alternate;
        Buffer<std::complex<float>> other_output(3);
        const auto other_view = matrix(other_output, 1, 3, 3, 1);
        refuses([&] {
          cp::read_signal_device<float>(file, other_view.dl_tensor(), 0, 0, 1, alternate.value);
        });
        file.close();
        CUcontext current = nullptr;
        require(cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == other,
                "Close did not restore the caller context");
      }
      CUcontext popped = nullptr;
      require(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == other,
              "Cannot restore context stack");
    }
    require(cuCtxDestroy(other) == CUDA_SUCCESS, "Cannot destroy independent context");
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Expected independent fixture directory");
    check(cudaSetDevice(0));
    const std::filesystem::path path = std::filesystem::path(argv[1]) / "valid.cphd";
    Stream stream;
    decode_cases<float>(path, stream.value);
    decode_cases<double>(path, stream.value);
    bit_patterns<float>(stream.value);
    bit_patterns<double>(stream.value);
    aliases_and_failures(path, stream.value);
    retained_reads(path);
    factor_failures(path, stream.value);
    concurrent_reads(path);
    pinned_read(path);
    context_lifetime(path);
    std::cout << "CPHD MatX device values, aliasing, staging, contexts and retirement passed\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
