// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <matx.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <thrust/version.h>

#include <array>
#include <cstdlib>
#include <cub/version.cuh>
#include <cuda/std/version>
#include <iostream>
#include <stdexcept>
#include <string>

static_assert(OPTIX_VERSION == 90000, "OptiX headers must match the image pin");
static_assert(CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 3 && CCCL_PATCH_VERSION == 4,
              "Public libcu++ headers must be CCCL 3.3.4");
static_assert(CUB_VERSION == 300304 && THRUST_VERSION == 300304,
              "Public CUB/Thrust headers must be CCCL 3.3.4");

namespace {
  void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
  __global__ void fill(float* values) { values[threadIdx.x] = static_cast<float>(threadIdx.x + 1); }
}  // namespace

int main() {
  try {
    const char* mask = std::getenv("CUDA_VISIBLE_DEVICES");
    if (!mask || !*mask || std::string(mask).find(',') != std::string::npos)
      throw std::runtime_error("Set CUDA_VISIBLE_DEVICES to one GPU");
    int count = 0;
    check(cudaGetDeviceCount(&count));
    if (count != 1) throw std::runtime_error("Expected one visible logical CUDA device");
    check(cudaSetDevice(0));
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    std::cout << "logical_device=0 model=" << device.name << " pci=" << device.pciBusID << ':'
              << device.pciDeviceID << " cc=" << device.major << '.' << device.minor << '\n';
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
      auto tensor = matx::make_tensor<float>({4});
      (tensor = 2.5F).run(matx::cudaExecutor{stream});
      check(cudaStreamSynchronize(stream));
      if (tensor(0) != 2.5F || tensor(3) != 2.5F)
        throw std::runtime_error("MatX execution mismatch");
    }
    float* values = nullptr;
    check(cudaMallocAsync(&values, 4 * sizeof(float), stream));
    fill<<<1, 4, 0, stream>>>(values);
    check(cudaGetLastError());
    std::array<float, 4> host{};
    check(cudaMemcpyAsync(host.data(), values, sizeof(host), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < host.size(); ++i)
      if (host[i] != static_cast<float>(i + 1)) throw std::runtime_error("kernel output mismatch");
    check(cudaFreeAsync(values, stream));

    // cuFFT: the FFT of a unit impulse is all ones.
    cufftComplex* signal = nullptr;
    check(cudaMallocAsync(&signal, 8 * sizeof(cufftComplex), stream));
    check(cudaMemsetAsync(signal, 0, 8 * sizeof(cufftComplex), stream));
    const cufftComplex one{1.0F, 0.0F};
    check(cudaMemcpyAsync(signal, &one, sizeof(one), cudaMemcpyHostToDevice, stream));
    cufftHandle plan{};
    if (cufftPlan1d(&plan, 8, CUFFT_C2C, 1) != CUFFT_SUCCESS ||
        cufftSetStream(plan, stream) != CUFFT_SUCCESS ||
        cufftExecC2C(plan, signal, signal, CUFFT_FORWARD) != CUFFT_SUCCESS)
      throw std::runtime_error("cuFFT failed");
    std::array<cufftComplex, 8> spectrum{};
    check(
        cudaMemcpyAsync(spectrum.data(), signal, sizeof(spectrum), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (const cufftComplex& bin : spectrum)
      if (bin.x != 1.0F || bin.y != 0.0F) throw std::runtime_error("cuFFT impulse mismatch");
    cufftDestroy(plan);
    check(cudaFreeAsync(signal, stream));

    // Check the driver's OptiX ABI and device support, not just the installed headers.
    OptixResult optix_status = optixInit();
    if (optix_status != OPTIX_SUCCESS)
      throw std::runtime_error("OptiX initialization failed: " +
                               std::to_string(static_cast<int>(optix_status)));
    OptixDeviceContext optix_context = nullptr;
    optix_status = optixDeviceContextCreate(nullptr, nullptr, &optix_context);
    if (optix_status != OPTIX_SUCCESS)
      throw std::runtime_error("OptiX device context creation failed: " +
                               std::to_string(static_cast<int>(optix_status)));
    optix_status = optixDeviceContextDestroy(optix_context);
    if (optix_status != OPTIX_SUCCESS)
      throw std::runtime_error("OptiX device context destruction failed: " +
                               std::to_string(static_cast<int>(optix_status)));

    // cuBLAS: a handle on the stream.
    cublasHandle_t blas{};
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasDestroy(blas) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("cuBLAS handle failed");

    check(cudaStreamSynchronize(stream));
    check(cudaStreamDestroy(stream));
    std::cout << "CUDA/MatX/CCCL/cuFFT/cuBLAS/OptiX checks passed; OptiX header version="
              << OPTIX_VERSION << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
