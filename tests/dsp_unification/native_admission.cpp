// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdio>
#include <curf/core/allocator.hpp>
#include <curf_internal/dl_cuda_tensor.hpp>
#include <curf_internal/native_stream.hpp>
#include <curf_internal/native_tensor.hpp>
#include <curf_internal/processing_status.hpp>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
  using namespace curf;
  using namespace curf::internal;

  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }

  void check(Status status) {
    if (!is_ok(status)) throw std::runtime_error(status.message);
  }

  void host_cases() {
    constexpr char context[] = "test processing status";
    const std::array mappings{
        std::pair{CURF_SUCCESS, StatusCode::ok},
        std::pair{CURF_ERROR_INVALID_ARGUMENT, StatusCode::invalid_argument},
        std::pair{CURF_ERROR_NOT_SUPPORTED, StatusCode::not_supported},
        std::pair{CURF_ERROR_OUT_OF_MEMORY, StatusCode::out_of_memory},
        std::pair{CURF_ERROR_CUDA, StatusCode::cuda_error},
        std::pair{CURF_ERROR_BACKEND, StatusCode::cuda_error},
        std::pair{CURF_ERROR_IO, StatusCode::io_error},
        std::pair{CURF_ERROR_INTERNAL, StatusCode::internal},
    };
    for (const auto& [code, expected] : mappings) {
      const Status status = processing_status(code, context);
      require(status.code == expected && (is_ok(status) || status.message == context),
              "Processing error mapping differs");
    }
    constexpr DLDataType wide = dl_data_type(DType::c128);
    constexpr DLDataType unsigned_word = dl_data_type(DType::u32);
    require(wide.code == kDLComplex && wide.bits == 128 && wide.lanes == 1 &&
                unsigned_word.code == kDLUInt && unsigned_word.bits == 32 &&
                unsigned_word.lanes == 1,
            "DLPack dtype encoding differs");
    constexpr std::uintptr_t highest = std::numeric_limits<std::uintptr_t>::max();
    require(overlap({highest - 3, 4}, {highest, 1}) && !overlap({highest - 3, 3}, {highest, 1}) &&
                !overlap({highest, 1}, {highest, 0}),
            "Byte overlap differs near UINTPTR_MAX");
    std::size_t product = 42;
    require(!checked_size_product(kMaxSignedSize, 2, product) && product == 42 &&
                checked_size_product(kMaxSignedSize, 0, product) && product == 0,
            "Byte product overflow or zero handling differs");

    MemoryPool pool;
    check(MemoryPool::create({Device::host, -1, 4096}, pool));
    Tensor owner, empty, strided, singleton;
    check(Tensor::allocate(pool, DType::f32, std::array<std::int64_t, 1>{16}, owner));
    check(Tensor::allocate(pool, DType::f32, std::array<std::int64_t, 1>{0}, empty));
    check(owner.view(std::array<std::int64_t, 1>{3}, std::array<std::int64_t, 1>{2}, 4, strided));
    check(owner.view(std::array<std::int64_t, 1>{1},
                     std::array{std::numeric_limits<std::int64_t>::max()},
                     60,
                     singleton));
    ByteSpan span{};
    check(native_tensor_span(empty, 4, span));
    require(span.bytes == 0, "Empty tensor has a nonempty span");
    check(native_tensor_span(strided, 4, span));
    require(span.begin == reinterpret_cast<std::uintptr_t>(owner.data()) + 4 &&
                span.bytes == 5 * sizeof(float),
            "Strided span must include the view offset and stride gaps");
    require(native_tensor_span(strided, 8, span).code == StatusCode::invalid_argument,
            "Strided view accepted misaligned storage");
    check(native_tensor_span(singleton, 4, span));
    require(span.bytes == sizeof(float), "Singleton stride must not enlarge the span");
    require(native_tensor_span(Tensor{}, 4, span).code == StatusCode::invalid_argument,
            "Invalid tensor accepted");

    const DLTensor managed = dl_cuda_tensor(owner.data(),
                                            Device::cuda_managed,
                                            7,
                                            dl_data_type(owner.dtype()),
                                            1,
                                            owner.layout().shape.data(),
                                            owner.layout().strides.data());
    require(managed.device.device_type == kDLCUDAManaged && managed.device.device_id == 0 &&
                managed.dtype.code == kDLFloat && managed.dtype.bits == 32,
            "Managed DLPack descriptor differs");
    require(dl_data_type(DType::ci16).lanes == 0, "Complex integer DLPack dtype was encoded");
    require(native_tensor_span(owner, 0, span).code == StatusCode::invalid_argument,
            "Tensor admission accepted zero alignment");
  }

  void gpu_cases() {
    check(cuda_status(cudaSetDevice(0)));
    Stream stream, borrowed;
    check(Stream::create(0, stream));
    check(Stream::borrow(stream.handle(), 0, borrowed));
    check(require_owning_stream(stream, 0));
    check(require_current_device(0));
    check(require_current_stream_device(stream));
    require(require_current_stream_device(Stream{}).code == StatusCode::invalid_argument,
            "Current stream device check accepted an empty stream");
    MemoryPool pool;
    check(MemoryPool::create({Device::cuda, 0, 4096}, pool));
    Tensor device;
    check(Tensor::allocate(pool, DType::f32, std::array<std::int64_t, 1>{1}, stream, device));
    const DLTensor scalar = dl_cuda_tensor(device, dl_data_type(device.dtype()), true);
    require(scalar.ndim == 0 && !scalar.shape && !scalar.strides && scalar.byte_offset == 0 &&
                scalar.device.device_type == kDLCUDA && scalar.device.device_id == 0,
            "CUDA scalar DLPack descriptor differs");
    require(require_owning_stream(borrowed, 0).code == StatusCode::invalid_argument &&
                require_owning_stream(stream, 1).code == StatusCode::invalid_argument &&
                require_current_device(1).code == StatusCode::invalid_argument,
            "Stream admission accepted borrowed or mismatched CUDA ownership");

    bool active = true;
    require(refuse_capture(Stream{}, active).code == StatusCode::invalid_argument && !active,
            "Capture admission accepted an empty stream");
    check(refuse_capture(stream, active));
    require(!active, "Idle stream reported active capture");
    check(cuda_status(cudaStreamBeginCapture(stream.handle(), cudaStreamCaptureModeThreadLocal)));
    const Status refused = refuse_capture(stream, active);
    cudaGraph_t graph = nullptr;
    check(cuda_status(cudaStreamEndCapture(stream.handle(), &graph)));
    check(cuda_status(cudaGraphDestroy(graph)));
    require(active && refused.code == StatusCode::not_supported,
            "An active CUDA capture must be a retryable refusal");
    check(refuse_capture(stream, active));
    require(!active, "Ended capture remained active");

    check(cuda_status(cudaStreamBeginCapture(stream.handle(), cudaStreamCaptureModeThreadLocal)));
    const cudaError_t interrupted = cudaStreamSynchronize(stream.handle());
    const Status invalidated = refuse_capture(stream, active);
    graph = nullptr;
    const cudaError_t ended = cudaStreamEndCapture(stream.handle(), &graph);
    require(interrupted == cudaErrorStreamCaptureUnsupported &&
                invalidated.code == StatusCode::cuda_error && !active &&
                ended == cudaErrorStreamCaptureInvalidated && !graph,
            "Invalidated capture must be a CUDA error");
    (void)cudaGetLastError();
    check(refuse_capture(stream, active));
    require(!active, "Stream did not recover after invalidated capture ended");
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "gpu")
      gpu_cases();
    else
      host_cases();
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
