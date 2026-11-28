// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <curf/curf.hpp>
#include <memory>
#include <numbers>
#include <stdexcept>

namespace {
  using namespace curf::signal;
  using namespace curf::coordinates;
  using Index = std::int64_t;
  using Sample = std::complex<float>;
  constexpr Index channels = 4, scans = 3;
  constexpr double peak = std::numbers::pi / 6;
  constexpr std::array azimuth{-peak, 0., peak};
  constexpr std::array elevation{0.};
  const cudaStream_t stream = cudaStreamPerThread;

  struct Storage {
    alignas(8) Sample samples[channels], responses[scans * channels];
    alignas(8) Sample covariance[channels * channels], loaded[channels * channels];
    alignas(8) Sample eigenvectors[channels * channels];
    float eigenvalues[channels], scan_angles[scans * 2], directions[scans * 3];
    float power[scans], angles[2], residual;
    std::uint8_t valid[scans], overflow;
    Index written, looks;
    std::int32_t sources;
    std::uint32_t status;
  };

  void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
  }

  void require(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
  }

  template <class T, class... Extent>
  auto view(T* data, Extent... extent) {
    return curf::make_tensor_descriptor(data,
                                        std::array<Index, sizeof...(extent)>{extent...},
                                        DLDevice{kDLCUDAManaged, 0});
  }
}  // namespace

int main() {
  try {
    Storage* data = nullptr;
    check(cudaMallocManaged(reinterpret_cast<void**>(&data), sizeof(Storage)));
    const auto release = [](Storage* storage) {
      (void)cudaStreamSynchronize(stream);
      (void)cudaFree(storage);
    };
    const std::unique_ptr<Storage, decltype(release)> storage(std::construct_at(data), release);
    // A +30 degree plane wave on a half-wavelength y-axis ULA has phase steps of pi/2.
    data->samples[0] = {1, 0};
    data->samples[1] = {0, 1};
    data->samples[2] = {-1, 0};
    data->samples[3] = {0, -1};
    for (Index scan = 0; scan < scans; ++scan)
      data->scan_angles[2 * scan] = static_cast<float>(azimuth[scan]);

    const auto array = uniform_linear(channels, .5, {0, 1, 0}, 1.);
    const auto subarray = select_uniform_subarray(array, channels);
    require(subarray.indices == std::vector<Index>{0, 1, 2, 3}, "Automatic ULA channel order");

    const auto scan_angles = view(data->scan_angles, scans, Index{2});
    const auto directions = view(data->directions, scans, Index{3});
    const auto valid = view(data->valid, scans);
    const auto responses = view(data->responses, scans, channels);
    const auto response = view(data->responses + (scans - 1) * channels, channels);
    const auto samples = view(data->samples, channels, Index{1});
    const auto statistic = view(data->covariance, channels, channels);
    const auto loaded = view(data->loaded, channels, channels);
    const auto values = view(data->eigenvalues, channels);
    const auto vectors = view(data->eigenvectors, channels, channels);
    const auto spectrum = view(data->power, scans);
    const auto grid = view(data->power, scans, Index{1});
    const auto angles = view(data->angles, Index{1}, Index{2});
    const auto baseline = view(data->angles, Index{2});
    const auto looks = view(&data->looks);
    const auto sources = view(&data->sources);
    const auto written = view(&data->written);
    const auto overflow = view(&data->overflow);
    const auto status = view(&data->status);
    const auto residual = view(&data->residual);

    angles_to_directions<float>(scan_angles.dl_tensor(), directions.dl_tensor(), valid.dl_tensor());
    steering_vectors<float>(subarray.geometry,
                            directions.dl_tensor(),
                            responses.dl_tensor(),
                            valid.dl_tensor());
    covariance<float>(samples.dl_tensor(),
                      nullptr,
                      nullptr,
                      statistic.dl_tensor(),
                      looks.dl_tensor(),
                      nullptr);
    constexpr std::array<Index, 1> subarray_counts{1};
    spatial_smoothing<float>(statistic.dl_tensor(),
                             subarray.geometry,
                             loaded.dl_tensor(),
                             subarray_counts);
    forward_backward_average<float>(loaded.dl_tensor(), subarray.geometry, vectors.dl_tensor());
    diagonal_load_relative<float>(vectors.dl_tensor(), loaded.dl_tensor(), .25f);
    check(cudaStreamSynchronize(stream));
    require(std::abs(data->loaded[0] - Sample{1.25f, 0}) < 2e-5f &&
                std::abs(data->loaded[1] - Sample{0, -1}) < 2e-5f,
            "Conditioning preserves a uniform plane wave and applies relative loading");
    diagonal_load_absolute<float>(statistic.dl_tensor(), loaded.dl_tensor(), .25f);
    covariance_eigendecompose<float>(loaded.dl_tensor(),
                                     values.dl_tensor(),
                                     vectors.dl_tensor(),
                                     status.dl_tensor());
    check(cudaStreamSynchronize(stream));
    require(data->status == 0 && data->looks == 1 &&
                std::abs(data->eigenvalues[0] - .25f) < 2e-5f &&
                std::abs(data->eigenvalues[3] - 4.25f) < 2e-5f,
            "Covariance and loaded eigensystem");
    estimate_num_sources_eft<float>(values.dl_tensor(),
                                    looks.dl_tensor(),
                                    sources.dl_tensor(),
                                    status.dl_tensor());
    check(cudaStreamSynchronize(stream));
    require(data->sources == 0 && data->status == CURF_EFT_INSUFFICIENT_LOOKS,
            "EFT distinguishes an unqualified look count");

    const auto reset_angle_outputs = [&] {
      std::fill_n(data->angles, 2, NAN);
      data->written = -1;
      data->overflow = UINT8_MAX;
      data->status = UINT32_MAX;
    };
    const auto check_angles = [&](const char* route) {
      check(cudaStreamSynchronize(stream));
      require(data->status == 0 && data->written == 1 && !data->overflow &&
                  std::abs(data->angles[0] - peak) < 2e-4 && std::abs(data->angles[1]) < 2e-4,
              route);
    };
    music_spectrum_from_eigendecomposition<float>(values.dl_tensor(),
                                                  vectors.dl_tensor(),
                                                  responses.dl_tensor(),
                                                  1,
                                                  spectrum.dl_tensor(),
                                                  status.dl_tensor());
    check(cudaStreamSynchronize(stream));
    require(data->status == 0 && data->power[2] > 100 * std::max(data->power[0], data->power[1]),
            "MUSIC supplied eigenpairs");
    reset_angle_outputs();
    estimate_music_from_covariance<float>(loaded.dl_tensor(),
                                          responses.dl_tensor(),
                                          directions.dl_tensor(),
                                          1,
                                          spectrum.dl_tensor(),
                                          angles.dl_tensor(),
                                          written.dl_tensor(),
                                          overflow.dl_tensor(),
                                          status.dl_tensor());
    check_angles("MUSIC from covariance");
    reset_angle_outputs();
    estimate_root_music_from_covariance<float>(loaded.dl_tensor(),
                                               subarray.geometry,
                                               {1, 0, 0},
                                               1,
                                               angles.dl_tensor(),
                                               written.dl_tensor(),
                                               overflow.dl_tensor(),
                                               status.dl_tensor());
    check_angles("Root-MUSIC from covariance");
    reset_angle_outputs();
    estimate_esprit_from_covariance<float>(loaded.dl_tensor(),
                                           subarray.geometry,
                                           {1, 0, 0},
                                           1,
                                           angles.dl_tensor(),
                                           written.dl_tensor(),
                                           overflow.dl_tensor(),
                                           status.dl_tensor());
    check_angles("ESPRIT from covariance");

    bartlett_spectrum_from_covariance<float>(statistic.dl_tensor(),
                                             responses.dl_tensor(),
                                             spectrum.dl_tensor());
    check(cudaStreamSynchronize(stream));
    require(std::abs(data->power[2] - 16) < 2e-5f && std::abs(data->power[0]) < 2e-5f &&
                std::abs(data->power[1]) < 2e-5f,
            "Bartlett spectrum matches the independent scan");
    reset_angle_outputs();
    select_list_angles<float>(spectrum.dl_tensor(),
                              directions.dl_tensor(),
                              1,
                              angles.dl_tensor(),
                              written.dl_tensor(),
                              overflow.dl_tensor(),
                              status.dl_tensor());
    check_angles("Standalone list selection");
    reset_angle_outputs();
    select_grid_angles<float>(grid.dl_tensor(),
                              azimuth,
                              elevation,
                              1,
                              angles.dl_tensor(),
                              written.dl_tensor(),
                              overflow.dl_tensor(),
                              status.dl_tensor());
    check_angles("Standalone grid selection");
    reset_angle_outputs();
    estimate_bartlett_from_covariance<float>(statistic.dl_tensor(),
                                             responses.dl_tensor(),
                                             directions.dl_tensor(),
                                             1,
                                             angles.dl_tensor(),
                                             written.dl_tensor(),
                                             overflow.dl_tensor(),
                                             status.dl_tensor());
    check_angles("Combined Bartlett angles");
    rank_one_residual<float>(samples.dl_tensor(),
                             response.dl_tensor(),
                             residual.dl_tensor(),
                             status.dl_tensor());
    check(cudaStreamSynchronize(stream));
    require(data->status == 0 && std::abs(data->residual) < 1e-6f, "Supplied-response residual");
    rank_one_residual_from_angles<float>(samples.dl_tensor(),
                                         baseline.dl_tensor(),
                                         subarray.geometry,
                                         radar_boresight,
                                         residual.dl_tensor(),
                                         status.dl_tensor());
    check(cudaStreamSynchronize(stream));
    require(data->status == 0 && std::abs(data->residual) < 1e-6f, "Angle-derived residual");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "F3 C++ consumer failed: %s\n", error.what());
    return 1;
  }
}
