// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cufftXt.h>

#include <algorithm>
#include <cuda/std/complex>
#include <curf_internal/spectrum_output.cuh>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>

#include "common/processing/fft.hpp"
#include "common/processing/resources.hpp"

namespace curf::detail {
  PlanEntry::PlanEntry(PlanKey value) : key(value) {
    if (key.length < 1 || key.batch < 1 ||
        (key.type != CUFFT_C2C && key.type != CUFFT_Z2Z && key.type != CUFFT_R2C &&
         key.type != CUFFT_D2Z)) {
      throw std::invalid_argument("Unsupported private FFT signature");
    }
    try {
      const FftPlanResult result = plan.prepare(key.length, key.batch, key.type, work_bytes);
      cufft_check(result.code, result.operation);
    } catch (...) {
      static_cast<void>(plan.close());
      throw;
    }
  }

  PlanEntry::~PlanEntry() {
    if (!capture.live() && done.ready_nothrow()) static_cast<void>(plan.close());
  }

  void PlanEntry::execute(void* samples, void* workspace, int direction, cudaStream_t stream) {
    execute_to(samples, samples, workspace, direction, stream);
  }

  void PlanEntry::execute_to(void* input,
                             void* output,
                             void* workspace,
                             int direction,
                             cudaStream_t stream) {
    // Bind the context-isolated plan to this call's stream and workspace.
    const FftPlanResult binding = plan.bind(stream, workspace);
    cufft_check(binding.code, binding.operation);
    const FftPlanResult execution = plan.submit(input, output, direction);
    cufft_check(execution.code, execution.operation);
  }

  /// @brief Reuse the checked plan owner for PGA's full-length complex transforms.
  template <typename T>
  void fft_matrix(cuda::std::complex<T>* input,
                  cuda::std::complex<T>* output,
                  std::int64_t rows,
                  std::int64_t length,
                  bool inverse,
                  cudaStream_t stream) {
    reject_capture(stream);
    if (rows < 1 || length < 1 || rows > std::numeric_limits<int>::max() ||
        length > std::numeric_limits<int>::max())
      throw std::invalid_argument("Private FFT dimensions are outside the compact profile");
    auto& device = resource_cache().device();
    std::lock_guard lock(device.mutex);
    device.prepare();
    constexpr auto type = std::is_same_v<T, float> ? CUFFT_C2C : CUFFT_Z2Z;
    auto& plan = device.plan({static_cast<int>(length), static_cast<int>(rows), type}, stream);
    ResourceUse use{&plan.done, nullptr, stream};
    AsyncMemory workspace(std::max<std::size_t>(plan.work_bytes, 1), device.pool, stream);
    plan.execute_to(input, output, workspace.data, inverse ? CUFFT_INVERSE : CUFFT_FORWARD, stream);
    if (inverse)
      launch_spectrum_output<T>(output,
                                CompactSpectrumOutput{output},
                                length,
                                rows * length,
                                false,
                                T{1} / static_cast<T>(length),
                                stream);
    cuda_check(cudaGetLastError());
    workspace.release();
    use.finish();
    plan.prepared = true;
  }

  template void fft_matrix<float>(cuda::std::complex<float>*,
                                  cuda::std::complex<float>*,
                                  std::int64_t,
                                  std::int64_t,
                                  bool,
                                  cudaStream_t);
  template void fft_matrix<double>(cuda::std::complex<double>*,
                                   cuda::std::complex<double>*,
                                   std::int64_t,
                                   std::int64_t,
                                   bool,
                                   cudaStream_t);
}  // namespace curf::detail
