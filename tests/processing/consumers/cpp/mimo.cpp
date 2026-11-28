// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <complex>
#include <cstdio>
#include <curf/curf.hpp>
#include <memory>
#include <stdexcept>

namespace {
  using namespace curf::signal;

  template <typename Target>
  concept SparseTdmTarget = requires(const curf::TensorInput& input, const Target& target) {
    gather_tdm_snapshots_requirements<float>(input, input, assume_principal_interval, target);
  };

  static_assert(SparseTdmTarget<TdmGeometry> && SparseTdmTarget<TdmVirtualChannelAssembly>);
  static_assert(!SparseTdmTarget<VirtualGeometry> && !SparseTdmTarget<VirtualChannelAssembly>);

  struct Storage {
    std::complex<float> spectrum[2], samples[2], assembled[2];
    std::int64_t selection[2], fold, count;
    std::uint8_t valid;
    std::uint32_t status;
  };

  void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
  }

  template <typename T, std::size_t N>
  auto view(T* data, const std::array<std::int64_t, N>& shape) {
    return curf::make_tensor_descriptor(data, shape, DLDevice{kDLCUDAManaged, 0});
  }
}  // namespace

int main() {
  try {
    const cudaStream_t stream = cudaStreamPerThread;
    Storage* data = nullptr;
    check(cudaMallocManaged(reinterpret_cast<void**>(&data), sizeof(Storage)));
    const auto release = [](Storage* storage) {
      (void)cudaStreamSynchronize(cudaStreamPerThread);
      (void)cudaFree(storage);
    };
    const std::unique_ptr<Storage, decltype(release)> storage(data, release);
    std::construct_at(data);
    data->spectrum[0] = {2, 0};
    data->spectrum[1] = {3, 0};
    data->count = 1;
    const auto input = view(data->spectrum, std::array<std::int64_t, 4>{2, 1, 1, 1});
    const auto indices = view(data->selection, std::array<std::int64_t, 2>{1, 2});
    const auto samples = view(data->samples, std::array<std::int64_t, 3>{1, 2, 1});
    const auto assembled = view(data->assembled, std::array<std::int64_t, 3>{2, 1, 1});
    const auto fold = view(&data->fold, std::array<std::int64_t, 1>{1});
    const auto count = view(&data->count, std::array<std::int64_t, 1>{1});
    const auto mask = view(&data->valid, std::array<std::int64_t, 2>{1, 1});
    const auto status = view(&data->status, std::array<std::int64_t, 1>{1});

    using curf::coordinates::Position;
    const std::array<Position, 2> tx{{{0, 0, 0}, {1, 0, 0}}};
    const std::array<Position, 1> rx{{{0, 0, 0}}};
    const auto schedule = TxSchedule::round_robin(2);
    const TdmVirtualChannelAssembly prepared({tx, rx, schedule});
    const auto requirements = prepared.requirements<float>(input.dl_tensor(), 0, 1);
    if (requirements.storage_bytes != sizeof(data->assembled)) return 1;
    prepared.execute<float>(input.dl_tensor(), assembled.dl_tensor(), 0, 1, stream);
    gather_tdm_snapshots<float>(input.dl_tensor(),
                                indices.dl_tensor(),
                                fold.dl_tensor(),
                                count.dl_tensor(),
                                TdmGeometry{tx, rx, schedule},
                                samples.dl_tensor(),
                                mask.dl_tensor(),
                                status.dl_tensor(),
                                SpectrumOrdering::centered,
                                {},
                                stream);
    check(cudaStreamSynchronize(stream));
    if (data->status != 0 || data->valid != 1 || data->samples[0] != data->assembled[0] ||
        data->samples[1] != data->assembled[1])
      return 1;
    const auto mixed = view(data->spectrum, std::array<std::int64_t, 3>{1, 2, 1});
    const auto bands = DdmBandSpec::uniform(2);
    const VirtualChannelAssembly ddm_geometry({tx, rx});
    const auto ddm = gather_ddm_snapshots_requirements<float>(mixed.dl_tensor(),
                                                              indices.dl_tensor(),
                                                              assume_principal_interval,
                                                              bands,
                                                              ddm_geometry);
    if (ddm.band_extent != 1 || ddm.centered_axis_start != 1 ||
        ddm.snapshots.samples.storage_bytes != sizeof(data->samples))
      return 1;
    gather_ddm_snapshots<float>(mixed.dl_tensor(),
                                indices.dl_tensor(),
                                assume_principal_interval,
                                bands,
                                ddm_geometry,
                                samples.dl_tensor(),
                                mask.dl_tensor(),
                                status.dl_tensor(),
                                {},
                                {},
                                {},
                                stream);
    check(cudaStreamSynchronize(stream));
    return data->status != 0 || data->valid != 1 || data->samples[0] != std::complex<float>{3, 0} ||
           data->samples[1] != std::complex<float>{2, 0};
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
