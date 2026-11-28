// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <curf/signal/pulse_compression.hpp>

namespace {
  template <typename T>
  concept HasRvalueRecord = requires(T&& value) { static_cast<T&&>(value).c_record(); };

  static_assert(!HasRvalueRecord<curf::signal::PulseWeighting>);
  static_assert(!HasRvalueRecord<const curf::signal::PulseWeighting>);
}  // namespace

int main() {
  using namespace curf::signal;
  std::int64_t samples = 5, taps = 3, bins = 7;
  const DLDevice device{kDLCUDAManaged, 0};
  const DLDataType complex{kDLComplex, 64, 1};
  struct Storage {
    void* data = nullptr;
    ~Storage() {
      if (data) cudaFree(data);
    }
  } storage;
  if (cudaMallocManaged(&storage.data, 31 * sizeof(float)) != cudaSuccess) return 1;
  auto* values = static_cast<float*>(storage.data);
  for (int i = 0; i < 30; ++i) values[i] = 0;
  values[4] = 1;

  DLTensor input{values, device, 1, complex, &samples, nullptr, 0};
  DLTensor output{values + 16, device, 1, complex, &bins, nullptr, 0};
  DLTensor status{values + 30, device, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};
  DLTensor reference{values + 10, device, 1, complex, &taps, nullptr, 0};
  values[10] = 1;
  const auto requirements =
      pulse_compress_requirements<float>(input, reference, -1, CompressionOutput::full);
  if (requirements.output.shape != std::vector<std::int64_t>{bins} ||
      !requirements.validation_status->shape.empty())
    return 1;
  pulse_compress<float>(input,
                        reference,
                        output,
                        status,
                        -1,
                        CompressionOutput::full,
                        CompressionNormalization::none);
  if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return 1;
  const auto* flag = static_cast<const std::uint32_t*>(status.data);
  if (*flag != CURF_REFERENCE_SUCCESS || std::abs(values[24] - 1) >= 1e-6f) return 1;

  values[24] = 0;
  const WindowSpec rectangular;
  const PulseWeighting weighting(taps, rectangular, 1., -.5, .5);
  const auto weighted_requirements =
      pulse_compress_requirements<float>(input, reference, weighting, -1, CompressionOutput::full);
  if (weighted_requirements.first_lag != -2 ||
      weighted_requirements.tensors.output.shape != std::vector<std::int64_t>{bins})
    return 1;
  pulse_compress<float>(input,
                        reference,
                        weighting,
                        output,
                        status,
                        -1,
                        CompressionOutput::full,
                        CompressionNormalization::none);
  if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return 1;
  if (*flag != CURF_REFERENCE_SUCCESS || std::abs(values[24] - 1) >= 1e-6f) return 1;

  std::int64_t batch_shape[]{1, samples};
  input.ndim = output.ndim = 2;
  input.shape = output.shape = batch_shape;
  values[12] = 2;
  values[18] = 0;
  pulse_compress<float>(input, reference, weighting, output, status, 0);
  if (cudaDeviceSynchronize() != cudaSuccess || std::abs(values[18] - 2) >= 1e-6f) return 1;
  values[18] = 0;
  PreparedPulseCompression<float> prepared(input, reference, weighting, 0);
  const auto metadata = prepared.requirements();
  if (metadata.tensors.output.shape != std::vector<std::int64_t>{1, samples} ||
      !metadata.tensors.validation_status->shape.empty() || prepared.first_lag() != 0)
    return 1;
  prepared.run(input, output, status);
  prepared.close();
  return *flag == CURF_REFERENCE_SUCCESS && std::abs(values[18] - 2) < 1e-6f ? 0 : 1;
}
