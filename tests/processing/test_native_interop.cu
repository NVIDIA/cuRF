// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <curf/core/matx.hpp>
#include <curf/interop/matx.hpp>
#include <curf/signal/conditioning.hpp>
#include <iostream>
#include <stdexcept>
#include <type_traits>

namespace {
  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }

  void native_ok(curf::Status status) {
    if (!curf::is_ok(status)) throw std::runtime_error(status.message);
  }

  void cuda_ok(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  template <typename T>
  T value(int n) {
    if constexpr (std::is_same_v<T, float>)
      return static_cast<float>(n);
    else
      return T{static_cast<float>(n), static_cast<float>(-n)};
  }

  // Exercise both native strided views and the dense TensorView-plus-lease adapter.
  template <typename T>
  void native_to_checked() {
    using namespace curf;
    constexpr DType dtype = std::is_same_v<T, float> ? DType::f32 : DType::c64;
    Stream stream;
    native_ok(Stream::create(0, stream));
    MemoryPool pool;
    native_ok(MemoryPool::create({Device::cuda, 0, 768}, pool));
    Tensor input, output, coefficients, input_rows, output_rows;
    native_ok(Tensor::allocate(pool, dtype, std::array<std::int64_t, 1>{16}, stream, input));
    native_ok(Tensor::allocate(pool, dtype, std::array<std::int64_t, 1>{16}, stream, output));
    native_ok(
        Tensor::allocate(pool, DType::f32, std::array<std::int64_t, 1>{8}, stream, coefficients));
    native_ok(input.view(std::array<std::int64_t, 1>{8},
                         std::array<std::int64_t, 1>{2},
                         sizeof(T),
                         input_rows));
    native_ok(output.view(std::array<std::int64_t, 1>{8},
                          std::array<std::int64_t, 1>{2},
                          sizeof(T),
                          output_rows));
    native_ok(input.wait_ready(stream));
    native_ok(output.wait_ready(stream));
    native_ok(coefficients.wait_ready(stream));

    MatXView<T, 1> input_view, output_view;
    MatXView<float, 1> coefficient_view;
    native_ok(input_rows.matx<T, 1>(input_view));
    native_ok(output_rows.matx<T, 1>(output_view));
    TensorView dense{};
    AllocationLease lease;
    native_ok(coefficients.dense_view(dense, lease));
    native_ok(make_matx_view(dense, lease, coefficient_view));
    native_ok(input_view.lease().record_use(stream));
    native_ok(output_view.lease().record_use(stream));
    native_ok(coefficient_view.lease().record_use(stream));

    MatXView<double, 1> wrong_type;
    require(make_matx_view(input_rows, wrong_type).code == StatusCode::invalid_argument,
            "Native bridge accepted the wrong element type");
    require(!wrong_type.valid(), "Failed native adaptation initialized the output");
    bool refused = false;
    try {
      signal::apply_window<double>(input_view.tensor(),
                                   coefficient_view.tensor(),
                                   output_view.tensor(),
                                   0,
                                   stream.handle());
    } catch (const Error& error) {
      refused = error.status() == CURF_ERROR_INVALID_ARGUMENT;
    }
    require(refused, "Checked call accepted the wrong explicit precision");

    std::array<T, 16> host_input{}, host_output{};
    std::array<float, 8> taps{};
    for (int i = 0; i < 16; ++i) {
      host_input[i] = value<T>(i + 1);
      host_output[i] = value<T>(-100);
    }
    for (int i = 0; i < 8; ++i) taps[i] = static_cast<float>(i + 1);
    cuda_ok(cudaMemcpyAsync(input.data(),
                            host_input.data(),
                            sizeof(host_input),
                            cudaMemcpyHostToDevice,
                            stream.handle()));
    cuda_ok(cudaMemcpyAsync(output.data(),
                            host_output.data(),
                            sizeof(host_output),
                            cudaMemcpyHostToDevice,
                            stream.handle()));
    cuda_ok(cudaMemcpyAsync(coefficients.data(),
                            taps.data(),
                            sizeof(taps),
                            cudaMemcpyHostToDevice,
                            stream.handle()));

    auto* output_data = static_cast<T*>(output.data());
    // Only the MatX views retain native storage before the checked call is submitted.
    input.reset();
    output.reset();
    coefficients.reset();
    input_rows.reset();
    output_rows.reset();
    lease.reset();
    require(pool.stats().leased_bytes == 768, "MatX views lost a native storage lease");
    signal::apply_window<float>(input_view.tensor(),
                                coefficient_view.tensor(),
                                output_view.tensor(),
                                0,
                                stream.handle());
    cuda_ok(cudaMemcpyAsync(host_output.data(),
                            output_data,
                            sizeof(host_output),
                            cudaMemcpyDeviceToHost,
                            stream.handle()));
    input_view.reset();
    output_view.reset();
    coefficient_view.reset();
    native_ok(stream.synchronize());
    native_ok(pool.drain());
    for (int i = 0; i < 8; ++i) {
      require(host_output[2 * i] == value<T>(-100), "Checked call overwrote a stride guard");
      require(host_output[2 * i + 1] == host_input[2 * i + 1] * taps[i],
              "Native-to-checked window result differs from the independent scalar result");
    }
    require(pool.stats().leased_bytes == 0, "MatX view release leaked a native storage lease");
    native_ok(pool.trim());
  }
}  // namespace

int main() {
  try {
    native_to_checked<float>();
    native_to_checked<curf::c64>();
    std::cout << "Native-to-checked real/complex views, dtype refusal and lease lifetime passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
