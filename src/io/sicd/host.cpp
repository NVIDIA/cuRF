// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "io/sicd/host.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <vector>

#include "io/sicd/pixels.hpp"

namespace curf::io::sicd::detail {
  namespace {
    std::uint64_t multiply(std::uint64_t left, std::uint64_t right) {
      if (right && left > UINT64_MAX / right)
        throw std::invalid_argument("SICD tensor stride or byte offset overflows");
      return left * right;
    }

    std::uint64_t add(std::uint64_t left, std::uint64_t right) {
      if (left > UINT64_MAX - right)
        throw std::invalid_argument("SICD tensor stride or byte offset overflows");
      return left + right;
    }

    template <typename T>
    std::array<T, 2> load(const std::byte* source) {
      std::array<T, 2> pixel;
      std::memcpy(pixel.data(), source, sizeof(pixel));
      return pixel;
    }

    template <typename T>
    void store(std::byte* destination, float real, float imag) {
      const std::array pixel{static_cast<T>(real), static_cast<T>(imag)};
      std::memcpy(destination, pixel.data(), sizeof(pixel));
    }

    template <typename Span, typename Transfer>
    void transfer(Span bytes, std::uint64_t offset, Transfer next, const char* operation) {
      while (!bytes.empty()) {
        const auto count = next(bytes, static_cast<off_t>(offset));
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) throw std::system_error(errno, std::generic_category(), operation);
        if (count == 0) throw std::runtime_error("Short SICD file transfer");
        offset += static_cast<std::uint64_t>(count);
        bytes = bytes.subspan(static_cast<std::size_t>(count));
      }
    }

    template <typename Run>
    void rows(ImageLayout layout, std::uint64_t offset, Window window, Run run) {
      if (window.rows == 0 || window.columns == 0) return;
      constexpr std::uint64_t chunk_pixels = chunk_bytes / pixel_bytes;
      std::vector<std::byte> staging(std::min(window.columns, chunk_pixels) * pixel_bytes);
      for (std::uint64_t y = 0; y < window.rows; ++y) {
        for (std::uint64_t x = 0; x < window.columns;) {
          const auto count = std::min(window.columns - x, chunk_pixels);
          const std::uint64_t first = (window.row + y) * layout.columns + window.column + x;
          run(std::span(staging).first(count * pixel_bytes), offset + first * pixel_bytes, y, x);
          x += count;
        }
      }
    }
  }  // namespace

  TensorView tensor_view(const DLTensor& tensor,
                         ImageLayout layout,
                         std::int64_t row,
                         std::int64_t column,
                         bool device) {
    const auto type = tensor.device.device_type;
    if (device ? (type != kDLCUDA && type != kDLCUDAManaged)
               : (type != kDLCPU && type != kDLCUDAHost))
      throw std::invalid_argument("SICD tensor device does not match the I/O entry point");
    if (tensor.ndim != 2 || !tensor.shape || tensor.dtype.code != kDLComplex ||
        tensor.dtype.lanes != 1 || (tensor.dtype.bits != 64 && tensor.dtype.bits != 128))
      throw std::invalid_argument("SICD expects a rank-two complex64 or complex128 tensor");
    if (row < 0 || column < 0 || tensor.shape[0] < 0 || tensor.shape[1] < 0)
      throw std::invalid_argument("SICD request has a negative offset or extent");
    const Window window{static_cast<std::uint64_t>(row),
                        static_cast<std::uint64_t>(column),
                        static_cast<std::uint64_t>(tensor.shape[0]),
                        static_cast<std::uint64_t>(tensor.shape[1])};
    window.validate(layout);
    const std::uint64_t bytes = tensor.dtype.bits / 8;
    if (window.rows == 0 || window.columns == 0) return {window, nullptr, 0, 0, bytes};
    if (!tensor.data || (tensor.strides && (tensor.strides[0] <= 0 || tensor.strides[1] <= 0)))
      throw std::invalid_argument("SICD tensor requires data and positive strides");
    const std::uint64_t y_stride = tensor.strides ? tensor.strides[0] : window.columns;
    const std::uint64_t x_stride = tensor.strides ? tensor.strides[1] : 1;
    const std::uint64_t gcd = std::gcd(y_stride, x_stride);
    if (window.rows > x_stride / gcd && window.columns > y_stride / gcd)
      throw std::invalid_argument("SICD tensor elements overlap");
    const std::uint64_t last =
        add(multiply(window.rows - 1, y_stride), multiply(window.columns - 1, x_stride));
    const std::uint64_t base =
        add(reinterpret_cast<std::uintptr_t>(tensor.data), tensor.byte_offset);
    if (base % (bytes / 2) != 0 || add(base, multiply(add(last, 1), bytes)) > UINTPTR_MAX)
      throw std::invalid_argument("SICD tensor address is unaligned or out of range");
    auto* data = reinterpret_cast<std::byte*>(static_cast<std::uintptr_t>(base));
    return {window, data, y_stride, x_stride, bytes};
  }

  void read_bytes(int fd, std::span<std::byte> bytes, std::uint64_t offset) {
    transfer(
        bytes,
        offset,
        [fd](auto rest, off_t at) { return ::pread(fd, rest.data(), rest.size(), at); },
        "read SICD");
  }

  void write_bytes(int fd, std::span<const std::byte> bytes, std::uint64_t offset) {
    transfer(
        bytes,
        offset,
        [fd](auto rest, off_t at) { return ::pwrite(fd, rest.data(), rest.size(), at); },
        "write SICD");
  }

  void read_host(int fd, ImageLayout layout, std::uint64_t offset, TensorView output) {
    rows(layout, offset, output.window, [&](auto data, auto at, auto y, auto x) {
      read_bytes(fd, data, at);
      for (std::size_t i = 0; i < data.size(); i += pixel_bytes, ++x) {
        const float real = decode_component(data.data() + i);
        const float imag = decode_component(data.data() + i + 4);
        if (output.sample_bytes == pixel_bytes)
          store<float>(output.pixel(y, x), real, imag);
        else
          store<double>(output.pixel(y, x), real, imag);
      }
    });
  }

  void validate_write(TensorView input, bool narrow) {
    if (narrow != (input.sample_bytes == 2 * pixel_bytes))
      throw std::invalid_argument("Select native complex64 or explicit complex128 narrowing");
    if (!narrow) return;
    const NearestEven rounding;
    for (std::uint64_t y = 0; y < input.window.rows; ++y)
      for (std::uint64_t x = 0; x < input.window.columns; ++x)
        for (const auto component : load<double>(input.pixel(y, x)))
          static_cast<void>(rounding.narrow(component));
  }

  void write_host(int fd, ImageLayout layout, std::uint64_t offset, TensorView input, bool narrow) {
    std::optional<NearestEven> rounding;
    if (narrow) rounding.emplace();
    rows(layout, offset, input.window, [&](auto data, auto at, auto y, auto x) {
      for (std::size_t i = 0; i < data.size(); i += pixel_bytes, ++x) {
        StoredPixel pixel;
        if (narrow) {
          const auto source = load<double>(input.pixel(y, x));
          pixel = encode_pixel(rounding->narrow(source[0]), rounding->narrow(source[1]));
        } else {
          const auto source = load<float>(input.pixel(y, x));
          pixel = encode_pixel(source[0], source[1]);
        }
        std::memcpy(data.data() + i, pixel.data(), pixel.size());
      }
      write_bytes(fd, data, at);
    });
  }
}  // namespace curf::io::sicd::detail
