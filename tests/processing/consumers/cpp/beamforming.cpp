// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <complex>
#include <cstdio>
#include <curf/curf.hpp>
#include <memory>

template <class Flag>
concept GridStatusQuery = requires(const curf::signal::PreparedMvdr<float>& prepared,
                                   const curf::TensorInput& steering,
                                   std::span<const double> axis,
                                   Flag report) {
  prepared.grid_angle_requirements(steering, axis, axis, nullptr, 1, 1, false, report);
};
static_assert(GridStatusQuery<bool>);
static_assert(!GridStatusQuery<double>);

int main() {
  using namespace curf::signal;
  using Complex = std::complex<float>;
  using Index = std::int64_t;
  struct Storage {
    alignas(8) Complex covariance[4], steering[2], weights[2];
    float spectrum, angles[2];
    Index written;
    std::uint32_t status, angle_status;
    std::uint8_t overflow;
  };
  try {
    Storage* raw = nullptr;
    if (cudaMallocManaged(reinterpret_cast<void**>(&raw), sizeof(Storage)) != cudaSuccess) return 1;
    const auto release = [](Storage* ptr) { (void)cudaFree(ptr); };
    const std::unique_ptr<Storage, decltype(release)> data(raw, release);
    std::construct_at(raw);
    data->covariance[0] = data->covariance[3] = {2, 0};
    data->steering[0] = {1, 0};
    data->steering[1] = {0, 1};
    const auto view = [](auto* pointer, const auto& shape) {
      return curf::make_tensor_descriptor(pointer, shape, DLDevice{kDLCUDAManaged, 0});
    };
    const auto r = view(data->covariance, std::array<Index, 2>{2, 2});
    const auto a = view(data->steering, std::array<Index, 2>{1, 2});
    const auto w = view(data->weights, std::array<Index, 2>{1, 2});
    const auto p = view(&data->spectrum, std::array<Index, 1>{1});
    const auto s = view(&data->status, std::array<Index, 1>{1});
    PreparedMvdr<float> prepared(r.dl_tensor());
    const auto req = prepared.requirements(a.dl_tensor(), MvdrOutputs::spectrum);
    if (!req.spectrum || req.weights || req.spectrum->storage_bytes != sizeof(float)) return 1;
    prepared.weights_and_spectrum(a.dl_tensor(), w.dl_tensor(), p.dl_tensor(), s.dl_tensor());
    const auto angles = view(data->angles, std::array<Index, 2>{1, 2});
    const auto written = view(&data->written, std::array<Index, 0>{});
    const auto overflow = view(&data->overflow, std::array<Index, 0>{});
    const auto status = view(&data->angle_status, std::array<Index, 0>{});
    const std::array axis{0.};
    const auto angle_req =
        prepared.grid_angle_requirements(a.dl_tensor(), axis, axis, nullptr, 1, 1, false, true);
    if (!angle_req.direction_status ||
        angle_req.selection.angles.storage_bytes != sizeof(data->angles))
      return 1;
    prepared.estimate_grid_angles(a.dl_tensor(),
                                  axis,
                                  axis,
                                  nullptr,
                                  1,
                                  nullptr,
                                  s.dl_tensor(),
                                  angles.dl_tensor(),
                                  written.dl_tensor(),
                                  overflow.dl_tensor(),
                                  status.dl_tensor());
    prepared.close();
    if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return 1;
    return data->status || data->angle_status || data->written != 1 || data->overflow ||
           data->angles[0] != 0 || data->angles[1] != 0 || std::abs(data->spectrum - 1.f) > 1e-6f ||
           std::abs(data->weights[1] - Complex{0, .5f}) > 1e-6f;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
