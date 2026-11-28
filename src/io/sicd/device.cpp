// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "io/sicd/device.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <utility>

#include "common/processing/diagnostics.hpp"
#include "common/processing/driver_api.hpp"
#include "curf/error.hpp"
#include "io/sicd/pixels.hpp"

namespace curf::io::sicd::detail {
  namespace {
    void check(cudaError_t status) {
      if (status == cudaSuccess) return;
      curf_error error = CURF_ERROR_INIT;
      curf::detail::write_error(&error,
                                CURF_ERROR_DOMAIN_CUDA_RUNTIME,
                                status,
                                {},
                                cudaGetErrorString(status));
      throw Error(CURF_ERROR_CUDA, error);
    }

    void check(CUresult status) {
      if (status == CUDA_SUCCESS) return;
      const char* message = nullptr;
      static_cast<void>(curf::detail::driver::error_string(status, &message));
      curf_error error = CURF_ERROR_INIT;
      curf::detail::write_error(&error,
                                CURF_ERROR_DOMAIN_CUDA_DRIVER,
                                status,
                                {},
                                message ? message : "CUDA context operation failed");
      throw Error(CURF_ERROR_CUDA, error);
    }

    class ContextScope {
     public:
      explicit ContextScope(CUcontext context) {
        check(curf::detail::driver::context_push(context));
      }
      ~ContextScope() {
        CUcontext former = nullptr;
        curf::detail::driver::context_pop(&former);
      }
    };

    bool linear(ImageLayout layout, TensorView view) {
      return view.window.columns == layout.columns &&
             view.window.columns <= UINT64_MAX / view.column_stride &&
             view.row_stride == view.window.columns * view.column_stride;
    }

    template <typename Run>
    void chunks(ImageLayout layout, std::uint64_t offset, TensorView view, Run run) {
      const Window window = view.window;
      const std::uint64_t capacity = chunk_bytes / view.sample_bytes;
      if (linear(layout, view)) {
        const std::uint64_t pixels = window.rows * window.columns;
        for (std::uint64_t first = 0; first < pixels;) {
          const std::uint64_t count = std::min(pixels - first, capacity);
          run(view.pixel(first / window.columns, first % window.columns),
              count,
              offset + (window.row * layout.columns + first) * pixel_bytes);
          first += count;
        }
        return;
      }
      for (std::uint64_t y = 0; y < window.rows; ++y) {
        for (std::uint64_t x = 0; x < window.columns;) {
          const std::uint64_t count = std::min(window.columns - x, capacity);
          const std::uint64_t first = (window.row + y) * layout.columns + window.column + x;
          run(view.pixel(y, x), count, offset + first * pixel_bytes);
          x += count;
        }
      }
    }

    void copy_async(void* destination,
                    std::size_t dest_pitch,
                    const void* source,
                    std::size_t source_pitch,
                    std::size_t width,
                    std::size_t samples,
                    cudaMemcpyKind kind,
                    cudaStream_t stream,
                    std::size_t max_pitch) {
      if (dest_pitch == width && source_pitch == width) {
        check(cudaMemcpyAsync(destination, source, samples * width, kind, stream));
        return;
      }
      if (dest_pitch <= max_pitch && source_pitch <= max_pitch) {
        check(cudaMemcpy2DAsync(destination,
                                dest_pitch,
                                source,
                                source_pitch,
                                width,
                                samples,
                                kind,
                                stream));
        return;
      }
      // DLPack permits pitches larger than cudaMemcpy2DAsync supports.
      for (std::size_t i = 0; i < samples; ++i) {
        auto* dest = static_cast<std::byte*>(destination) + i * dest_pitch;
        const auto* src = static_cast<const std::byte*>(source) + i * source_pitch;
        check(cudaMemcpyAsync(dest, src, width, kind, stream));
      }
    }
  }  // namespace

  void admit_stream(cudaStream_t stream) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
      curf_error error = CURF_ERROR_INIT;
      curf::detail::write_error(&error,
                                CURF_ERROR_DOMAIN_NONE,
                                0,
                                {},
                                "SICD file I/O does not support CUDA graph capture");
      throw Error(CURF_ERROR_NOT_SUPPORTED, error);
    }
  }

  DeviceStaging::~DeviceStaging() {
    try {
      close();
    } catch (...) {
    }
  }

  void DeviceStaging::admit(const DLTensor& tensor, TensorView view) {
    check(uncertain_);
    int device = 0;
    check(cudaGetDevice(&device));
    if (tensor.device.device_id != device)
      throw std::invalid_argument("SICD tensor must be on the current CUDA device");
    CUcontext context = nullptr;
    check(curf::detail::driver::context_current(&context));
    if (context_ && context != context_)
      throw std::invalid_argument("SICD staging belongs to a different CUDA context");
    if (!view.data) return;

    cudaPointerAttributes attributes{};
    check(cudaPointerGetAttributes(&attributes, view.data));
    if ((attributes.type != cudaMemoryTypeDevice && attributes.type != cudaMemoryTypeManaged) ||
        (attributes.type == cudaMemoryTypeDevice && attributes.device != device))
      throw std::invalid_argument("SICD CUDA tensor has incompatible pointer attributes");
    if (attributes.type == cudaMemoryTypeDevice) {
      CUcontext allocation_context = nullptr;
      check(curf::detail::driver::pointer_attribute(&allocation_context,
                                                    CU_POINTER_ATTRIBUTE_CONTEXT,
                                                    reinterpret_cast<CUdeviceptr>(view.data)));
      if (allocation_context != context)
        throw std::invalid_argument("SICD device tensor belongs to a different CUDA context");
    }
    if (pinned_) return;
    void* buffer = nullptr;
    cudaEvent_t event = nullptr;
    check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    try {
      if (!context) check(curf::detail::driver::context_current(&context));
      int pitch = 0;
      check(cudaDeviceGetAttribute(&pitch, cudaDevAttrMaxPitch, device));
      max_pitch_ = static_cast<std::size_t>(pitch);
      check(cudaMallocHost(&buffer, chunk_bytes));
    } catch (...) {
      cudaEventDestroy(event);
      throw;
    }
    pinned_ = static_cast<std::byte*>(buffer);
    done_ = event;
    context_ = context;
  }

  void DeviceStaging::wait() {
    check(uncertain_);
    if (pending_) {
      uncertain_ = cudaEventSynchronize(done_);
      check(uncertain_);
      pending_ = false;
    }
  }

  void DeviceStaging::record(cudaStream_t stream) {
    const cudaError_t status = cudaEventRecord(done_, stream);
    if (status != cudaSuccess) {
      recover(stream);
      check(status);
    }
    pending_ = true;
  }

  void DeviceStaging::recover(cudaStream_t stream) noexcept {
    uncertain_ = cudaStreamSynchronize(stream);
  }

  void DeviceStaging::close() {
    if (!context_) return;
    const ContextScope scope(context_);
    // If DMA completion is unproven, retain pinned memory until process exit.
    wait();
    if (done_) check(cudaEventDestroy(std::exchange(done_, nullptr)));
    if (pinned_) check(cudaFreeHost(std::exchange(pinned_, nullptr)));
    context_ = nullptr;
  }

  void DeviceStaging::read(int fd,
                           ImageLayout layout,
                           std::uint64_t offset,
                           TensorView output,
                           cudaStream_t stream) {
    chunks(layout, offset, output, [&](auto* destination, auto count, auto at) {
      wait();
      read_bytes(fd, {pinned_, count * pixel_bytes}, at);
      for (auto i = count; i != 0; --i) {
        const auto* encoded = pinned_ + (i - 1) * pixel_bytes;
        auto* native = pinned_ + (i - 1) * output.sample_bytes;
        const float real = decode_component(encoded);
        const float imag = decode_component(encoded + 4);
        if (output.sample_bytes == pixel_bytes) {
          const std::array pair{real, imag};
          std::memcpy(native, pair.data(), sizeof(pair));
        } else {
          const std::array pair{static_cast<double>(real), static_cast<double>(imag)};
          std::memcpy(native, pair.data(), sizeof(pair));
        }
      }
      try {
        copy_async(destination,
                   output.column_stride * output.sample_bytes,
                   pinned_,
                   output.sample_bytes,
                   output.sample_bytes,
                   count,
                   cudaMemcpyHostToDevice,
                   stream,
                   max_pitch_);
      } catch (...) {
        recover(stream);
        throw;
      }
      record(stream);
    });
  }

  void DeviceStaging::write(int fd,
                            ImageLayout layout,
                            std::uint64_t offset,
                            TensorView input,
                            bool narrow,
                            bool& wrote,
                            cudaStream_t stream) {
    std::optional<NearestEven> rounding;
    if (narrow) rounding.emplace();
    const std::uint64_t pixels = input.window.rows * input.window.columns;
    const auto encode = [&](std::uint64_t count, bool preflight) {
      for (std::uint64_t i = 0; i < count; ++i) {
        const auto* native = pinned_ + i * input.sample_bytes;
        StoredPixel encoded;
        if (narrow) {
          std::array<double, 2> pair;
          std::memcpy(pair.data(), native, sizeof(pair));
          encoded = encode_pixel(rounding->narrow(pair[0]), rounding->narrow(pair[1]));
        } else {
          std::array<float, 2> pair;
          std::memcpy(pair.data(), native, sizeof(pair));
          encoded = encode_pixel(pair[0], pair[1]);
        }
        if (!preflight) std::memcpy(pinned_ + i * pixel_bytes, encoded.data(), encoded.size());
      }
    };
    if (narrow && pixels <= chunk_bytes / input.sample_bytes) {
      const std::uint64_t columns = input.window.columns;
      try {
        for (std::uint64_t y = 0; y < input.window.rows; ++y)
          copy_async(pinned_ + y * columns * input.sample_bytes,
                     input.sample_bytes,
                     input.pixel(y, 0),
                     input.column_stride * input.sample_bytes,
                     input.sample_bytes,
                     columns,
                     cudaMemcpyDeviceToHost,
                     stream,
                     max_pitch_);
      } catch (...) {
        recover(stream);
        throw;
      }
      record(stream);
      wait();
      encode(pixels, false);
      chunks(layout, offset, input, [&](const std::byte*, std::uint64_t count, std::uint64_t at) {
        const std::uint64_t file_pixel = (at - offset) / pixel_bytes;
        const std::uint64_t local = (file_pixel / layout.columns - input.window.row) * columns +
                                    file_pixel % layout.columns - input.window.column;
        wrote = true;
        write_bytes(fd, {pinned_ + local * pixel_bytes, count * pixel_bytes}, at);
      });
      return;
    }
    const auto transfer = [&](bool preflight) {
      chunks(layout, offset, input, [&](auto* source, std::uint64_t count, std::uint64_t at) {
        try {
          copy_async(pinned_,
                     input.sample_bytes,
                     source,
                     input.column_stride * input.sample_bytes,
                     input.sample_bytes,
                     count,
                     cudaMemcpyDeviceToHost,
                     stream,
                     max_pitch_);
        } catch (...) {
          recover(stream);
          throw;
        }
        record(stream);
        wait();
        encode(count, preflight);
        if (!preflight) {
          wrote = true;
          write_bytes(fd, {pinned_, count * pixel_bytes}, at);
        }
      });
    };
    if (narrow) transfer(true);
    transfer(false);
  }
}  // namespace curf::io::sicd::detail
