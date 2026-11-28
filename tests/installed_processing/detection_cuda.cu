// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cmath>
#include <complex>
#include <type_traits>

#include "curf/io/packed_iq.hpp"
#include "curf/signal/cfar.hpp"
#include "curf/signal/grouping.hpp"
#include "curf/tensor.hpp"
#ifdef CURF_DETECTION_TEST_MATX
#include "curf/interop/matx.hpp"
#endif

namespace {
  namespace signal = curf::signal;
  using curf::TensorOutput;
#ifdef CURF_DETECTION_TEST_MATX
  using ConstTensor = matx::tensor_t<const float, 1>;
  static_assert(!std::is_constructible_v<TensorOutput, ConstTensor&>);
#endif
  static_assert(!std::is_constructible_v<TensorOutput, DLTensor&&>);

  template <typename Input, typename Output>
  bool check_thresholds(Input& input, Output& output) {
    const signal::CfarStencil
        stencil{CURF_CFAR_CA, 1, CURF_CFAR_CLIPPED, {3, 0}, {0, 0}, {1, 0}, 0};
    const auto calibration = signal::CfarCalibration::prepare(stencil, .25);
    signal::cfar_thresholds<float>(input, calibration, output);
    if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return false;
    const TensorOutput destination(output);
    const auto* values = static_cast<const float*>(destination.tensor().data);
    return std::abs(values[1] - 2.f) < 1e-6f;
  }
  struct FamilyData {
    std::uint8_t packed, overflow;
    alignas(8) std::complex<float> decoded;
    std::uint32_t decode_status, sparse_status, group_status;
    std::int64_t coordinates[3], count, labels[3], first;
    std::uint8_t mask[3];
  };

  bool check_families() {
    using namespace signal;
    using namespace curf::io;
    FamilyData* data = nullptr;
    if (cudaMallocManaged(&data, sizeof(*data)) != cudaSuccess) return false;
    data->packed = 0x09;
    data->mask[0] = 0;
    data->mask[1] = 1;
    data->mask[2] = 0;
    data->labels[0] = 0;
    const DLDevice device{kDLCUDAManaged, 0};
    const auto tensor = [device]<typename T, typename... I>(T* ptr, I... extents) {
      return curf::make_tensor_descriptor(ptr,
                                          std::array<std::int64_t, sizeof...(extents)>{extents...},
                                          device);
    };
    const auto packed = tensor(&data->packed, 1);
    const auto decoded = tensor(&data->decoded, 1);
    const auto decode_status = tensor(&data->decode_status);
    const auto i = make_packed_iq_component({.start_bit = 0,
                                             .sample_stride_bits = 0,
                                             .row_stride_bits = 0,
                                             .width_bits = 2,
                                             .stream_bit_order = BitOrder::lsb_first,
                                             .code_bit_order = BitOrder::lsb_first,
                                             .byte_order = ByteOrder::little,
                                             .mapping = PackedMapping::unsigned_integer});
    auto q = i;
    q.start_bit = 2;
    decode_packed_iq<float>(packed.dl_tensor(),
                            PackedIqLayout{1, 1, i, q},
                            decoded.dl_tensor(),
                            decode_status.dl_tensor());
    const auto mask = tensor(data->mask, 3);
    const auto coords = tensor(data->coordinates, 3, 1);
    const auto count = tensor(&data->count);
    const auto overflow = tensor(&data->overflow);
    const auto sparse_status = tensor(&data->sparse_status);
    compact_detections(mask.dl_tensor(),
                       1,
                       coords.dl_tensor(),
                       count.dl_tensor(),
                       overflow.dl_tensor(),
                       sparse_status.dl_tensor());
    const auto labels = tensor(data->labels, 3);
    const auto first = tensor(&data->first, 1);
    const auto group_status = tensor(&data->group_status);
    group_first(labels.dl_tensor(),
                count.dl_tensor(),
                {.status = group_status.dl_tensor(), .representatives = first.dl_tensor()},
                {.valid_rows = count.dl_tensor(), .upstream_status = sparse_status.dl_tensor()});
    const bool passed = cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess &&
                        data->decoded == std::complex<float>(1, 2) && data->decode_status == 0 &&
                        data->coordinates[0] == 1 && data->count == 1 && data->first == 0 &&
                        data->group_status == 0;
    return cudaFree(data) == cudaSuccess && passed;
  }
}  // namespace

int main() {
  float* storage = nullptr;
  if (cudaMallocManaged(&storage, sizeof(float) * 6) != cudaSuccess) return 1;
  const std::array<std::int64_t, 1> shape{3};
  const DLDevice device{kDLCUDAManaged, 0};
  bool correct = false;
#ifdef CURF_DETECTION_TEST_MATX
  auto input = matx::make_tensor<float>({3}, matx::MATX_MANAGED_MEMORY);
  input(0) = 1;
  input(1) = 16;
  input(2) = 1;
  const auto output = curf::make_tensor_descriptor(storage + 3, shape, device);
  auto matx_output = matx::make_tensor<float>({3}, matx::MATX_MANAGED_MEMORY);
  // Read from an independently bound DLPack input, with a writable MatX output.
  storage[0] = storage[2] = 1;
  storage[1] = 16;
  const auto dl_input = curf::make_tensor_descriptor(storage, shape, device);
  correct = check_thresholds(input, output.dl_tensor()) &&
            check_thresholds(dl_input.dl_tensor(), matx_output);
#else
  storage[0] = storage[2] = 1;
  storage[1] = 16;
  const auto input = curf::make_tensor_descriptor(storage, shape, device);
  const auto output = curf::make_tensor_descriptor(storage + 3, shape, device);
  correct = check_thresholds(input.dl_tensor(), output.dl_tensor());
#endif
  return cudaFree(storage) == cudaSuccess && correct && check_families() ? 0 : 1;
}
