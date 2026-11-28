// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The sigma0 table build (sigma0_tables.hpp), all on the stream in FP64, stored in FP32.
 * The soil permittivity nodes come first, then the surfaces from them; the water azimuthal means
 * at the nodes and at the validity edges' difference stencils, then the water nodes; and the
 * canopy terms. Each node is computed by one thread and the only reduction has a fixed order, so a
 * build is bitwise reproducible on any stream.
 */
#include <cmath>
#include <cstddef>
#include <utility>

#include "physics/sigma0_tables.hpp"
#include "physics/surface_models.cuh"
#include "physics/water_models.cuh"

namespace curf::terrain {
  namespace {
    constexpr int kThreadsPerBlock = 256;

    constexpr std::int64_t kSurfacePlane =
        static_cast<std::int64_t>(kRoughnessCount) * kMoistureCount * kIncidenceCount;
    constexpr std::int64_t kSurfaceNodeCount =
        static_cast<std::int64_t>(kSurfaceCount) * kBandCount * kPolCount * kSurfacePlane;
    constexpr int kWaterNodeCount = kBandCount * kPolCount * kIncidenceCount;
    constexpr int kPermittivityNodeCount = kBandCount * kMoistureCount;
    constexpr int kCanopyCount = kTemplateCount * kBandCount * kPolCount;

    // Water means per (band, pol): one per incidence node, then the five-point stencils around
    // the low and the high edge of the validity box.
    constexpr int kWaterStencilPoints = 5;
    constexpr int kWaterEvaluationCount = kIncidenceCount + 2 * kWaterStencilPoints;

    // The device allocation, each part 256-byte aligned.
    struct Layout {
      std::size_t surface = 0;
      std::size_t water = 0;
      std::size_t permittivity = 0;
      std::size_t canopy = 0;
      std::size_t permittivity_fp64 = 0;
      std::size_t water_means = 0;
      std::size_t bytes = 0;

      Layout() {
        const auto place = [this](std::size_t size) {
          const std::size_t offset = bytes;
          bytes += (size + 255) / 256 * 256;
          return offset;
        };
        surface = place(sizeof(float) * static_cast<std::size_t>(kSurfaceNodeCount));
        water = place(sizeof(float) * kWaterNodeCount);
        permittivity = place(sizeof(float) * 2 * kPermittivityNodeCount);
        canopy = place(sizeof(CanopyTerms) * kCanopyCount);
        permittivity_fp64 = place(sizeof(models::Complex64) * kPermittivityNodeCount);
        water_means = place(sizeof(double) * kBandCount * kPolCount * kWaterEvaluationCount);
      }
    };

    template <typename T>
    T* at(void* storage, std::size_t offset) {
      return reinterpret_cast<T*>(static_cast<char*>(storage) + offset);
    }

    int block_count(std::int64_t items) {
      return static_cast<int>((items + kThreadsPerBlock - 1) / kThreadsPerBlock);
    }

    __device__ double to_db(double linear) { return 10.0 * log10(linear); }

    // eps(mv) of the D85 soil at each moisture node and band reference frequency.
    __global__ void permittivity_kernel(models::Complex64* permittivity_fp64, float* permittivity) {
      const int node = blockIdx.x * blockDim.x + threadIdx.x;
      if (node >= kPermittivityNodeCount) return;
      const int band = node / kMoistureCount;
      const int moisture_index = node % kMoistureCount;
      const double moisture = kMoistureLow + moisture_index * kMoistureStep;
      const models::Complex64 eps =
          models::dobson_permittivity(moisture, band_frequency_hz(static_cast<Band>(band)));
      permittivity_fp64[node] = eps;
      permittivity[2 * node] = static_cast<float>(eps.re);
      permittivity[2 * node + 1] = static_cast<float>(eps.im);
    }

    // The surfaces in dB at every (surface, band, pol, roughness, moisture, incidence) node: the
    // O92 ground, and the water-cloud classes over it. No calibration correction is stored.
    __global__ void surface_kernel(const models::Complex64* permittivity_fp64,
                                   double log_roughness_min,
                                   double log_roughness_step,
                                   float* surface_db) {
      const std::int64_t node = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (node >= kSurfaceNodeCount) return;
      std::int64_t rest = node;
      const int incidence_index = static_cast<int>(rest % kIncidenceCount);
      rest /= kIncidenceCount;
      const int moisture_index = static_cast<int>(rest % kMoistureCount);
      rest /= kMoistureCount;
      const int roughness_index = static_cast<int>(rest % kRoughnessCount);
      rest /= kRoughnessCount;
      const Pol pol = static_cast<Pol>(rest % kPolCount);
      rest /= kPolCount;
      const Band band = static_cast<Band>(rest % kBandCount);
      const int surface = static_cast<int>(rest / kBandCount);

      const double incidence_rad = incidence_index * kIncidenceStep_rad;
      const double rms_m = exp(log_roughness_min + roughness_index * log_roughness_step);
      const models::Complex64 eps =
          permittivity_fp64[static_cast<int>(band) * kMoistureCount + moisture_index];
      double sigma0 = models::oh1992(eps, band_wavenumber_rad_m(band) * rms_m, incidence_rad, pol);
      if (surface != 0) {
        sigma0 = models::water_cloud_sigma0(models::water_cloud(surface, band, pol),
                                            incidence_rad,
                                            sigma0);
      }
      surface_db[node] = static_cast<float>(to_db(sigma0));
    }

    // The incidence (deg) of water evaluation e of (band, pol): the node e, or a point of the
    // difference stencil (step 0.01 deg) around the low or the high edge of the validity box.
    __device__ double water_evaluation_deg(int band, int pol, int evaluation) {
      if (evaluation < kIncidenceCount) return 0.5 * evaluation;
      const int point = evaluation - kIncidenceCount;
      const table_detail::DegreeRange valid = table_detail::water_validity(band, pol);
      const double edge = point < kWaterStencilPoints ? valid.low_deg : valid.high_deg;
      const int offset = point % kWaterStencilPoints - kWaterStencilPoints / 2;
      return edge + offset * models::kWaterSlopeStep_deg;
    }

    // The azimuthal mean of the linear water sigma0: one block per (band, pol, evaluation), a
    // fixed per-thread azimuth set and a fixed tree reduction.
    __global__ void water_mean_kernel(double wind_mps, double* means) {
      __shared__ double partial[kThreadsPerBlock];
      const int evaluation = blockIdx.x;
      const int band_pol = blockIdx.y;
      const int band = band_pol / kPolCount;
      const int pol = band_pol % kPolCount;
      const double incidence_deg = water_evaluation_deg(band, pol, evaluation);

      double sum = 0.0;
      for (int n = threadIdx.x; n < models::kWaterAzimuthCount; n += blockDim.x) {
        const double phi_deg = 360.0 * n / models::kWaterAzimuthCount;
        sum += models::water_empirical_sigma0(static_cast<Band>(band),
                                              static_cast<Pol>(pol),
                                              wind_mps,
                                              incidence_deg,
                                              phi_deg);
      }
      partial[threadIdx.x] = sum;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
      }
      if (threadIdx.x == 0) {
        means[band_pol * kWaterEvaluationCount + evaluation] =
            partial[0] / models::kWaterAzimuthCount;
      }
    }

    // The water nodes in dB: the closed form inside the validity box; outside it, up to 10 deg,
    // the edge value plus the edge slope times the distance; NaN beyond.
    __global__ void water_node_kernel(const double* means, float* water_db) {
      const int node = blockIdx.x * blockDim.x + threadIdx.x;
      if (node >= kWaterNodeCount) return;
      const int band_pol = node / kIncidenceCount;
      const int incidence_index = node % kIncidenceCount;
      const int band = band_pol / kPolCount;
      const int pol = band_pol % kPolCount;
      const double* line = means + band_pol * kWaterEvaluationCount;
      const double incidence_deg = 0.5 * incidence_index;
      const table_detail::DegreeRange valid = table_detail::water_validity(band, pol);
      const table_detail::DegreeRange allowed = table_detail::water_allowed(band, pol);

      if (!(incidence_deg >= allowed.low_deg && incidence_deg <= allowed.high_deg)) {
        water_db[node] = nanf("");
        return;
      }
      if (incidence_deg >= valid.low_deg && incidence_deg <= valid.high_deg) {
        water_db[node] = static_cast<float>(to_db(line[incidence_index]));
        return;
      }
      const bool below = incidence_deg < valid.low_deg;
      const double edge_deg = below ? valid.low_deg : valid.high_deg;
      const double* stencil = line + kIncidenceCount + (below ? 0 : kWaterStencilPoints);
      const double step = models::kWaterSlopeStep_deg;
      const double slope_db_per_deg = (-to_db(stencil[4]) + 8.0 * to_db(stencil[3]) -
                                       8.0 * to_db(stencil[1]) + to_db(stencil[0])) /
                                      (12.0 * step);
      water_db[node] =
          static_cast<float>(to_db(stencil[2]) + slope_db_per_deg * (incidence_deg - edge_deg));
    }

    // gamma_ref at X: the mean over the handbook "trees" curve (Ulaby and Dobson 1989 as
    // digitized from Salie 2016, Fig. 3.5; tests/terrain/references/
    // ulaby_dobson_x_band_salie2016.csv) of sigma0_dB - 10 log10 cos(theta), 20-60 deg by 5 deg.
    // At C: the Amazon gamma of Hawkins et al. (1999), -6.47 dB, for both polarizations.
    __device__ double forest_gamma_ref_db(Band band, Pol pol) {
      if (band == Band::c) return -6.47;
      constexpr double kTreesHh_db[9] =
          {-9.63, -9.99, -10.40, -10.90, -11.33, -11.83, -12.33, -12.76, -13.18};
      constexpr double kTreesVv_db[9] =
          {-9.28, -9.73, -10.45, -11.06, -11.73, -12.23, -12.90, -13.51, -13.93};
      double sum = 0.0;
      for (int i = 0; i < 9; ++i) {
        const double incidence_deg = 20.0 + 5.0 * i;
        const double sigma0_db = pol == Pol::hh ? kTreesHh_db[i] : kTreesVv_db[i];
        sum += sigma0_db - to_db(cos(incidence_deg * kPi / 180.0));
      }
      return sum / 9.0;
    }

    // The canopy volume terms:
    // - broadleaf and conifer: the in-crown one-way kappa in dB/m of the Weissberger (1982)
    //   foliage form for depths < 14 m, 0.45 f_GHz^0.284, at the example carriers: X
    //   (9.65 GHz) 0.857, C (5.405 GHz) 0.727, both templates; sigma_v = 2 kappa gamma_ref, so
    //   the closed-canopy level stays gamma_ref cos theta;
    // - shrub and hedgerow: the crop water-cloud slab, kappa d = B V with d = 2 m and
    //   sigma_v = 2 kappa A V with the crop A per band and polarization.
    __global__ void canopy_kernel(CanopyTerms* canopy) {
      const int index = threadIdx.x;
      if (index >= kCanopyCount) return;
      const int crown = index / (kBandCount * kPolCount);
      const Band band = static_cast<Band>(index / kPolCount % kBandCount);
      const Pol pol = static_cast<Pol>(index % kPolCount);
      constexpr double kShrubCrownDepth_m = 2.0;

      double kappa_np_per_m = 0.0;
      double sigma_v_m2_per_m3 = 0.0;
      if (crown == static_cast<int>(VegetationTemplate::broadleaf) ||
          crown == static_cast<int>(VegetationTemplate::conifer)) {
        const double kappa_db_per_m = band == Band::c ? 0.727 : 0.857;
        kappa_np_per_m = kappa_db_per_m / (10.0 / log(10.0));
        sigma_v_m2_per_m3 = 2.0 * kappa_np_per_m * pow(10.0, forest_gamma_ref_db(band, pol) / 10.0);
      } else {
        const models::WaterCloud crop = models::water_cloud(2, band, pol);
        kappa_np_per_m = crop.b * crop.v / kShrubCrownDepth_m;
        sigma_v_m2_per_m3 = 2.0 * kappa_np_per_m * crop.a * crop.v;
      }
      canopy[index] = {static_cast<float>(sigma_v_m2_per_m3), static_cast<float>(kappa_np_per_m)};
    }

  }  // namespace

  IncidenceRange water_incidence_range(Band band, Pol pol) noexcept {
    const int band_index = static_cast<int>(band);
    const int pol_index = static_cast<int>(pol);
    if (!table_detail::valid_band_pol(band_index, pol_index)) return {NAN, NAN};
    const table_detail::DegreeRange allowed = table_detail::water_allowed(band_index, pol_index);
    return {table_detail::radians(allowed.low_deg), table_detail::radians(allowed.high_deg)};
  }

  Status band_of(double frequency_hz, Band& band) noexcept {
    if (frequency_hz >= 8e9 && frequency_hz < 12e9) {
      band = Band::x;
      return success();
    }
    if (frequency_hz >= 4e9 && frequency_hz < 8e9) {
      band = Band::c;
      return success();
    }
    return failure(
        StatusCode::invalid_argument,
        "terrain sigma0: frequency_hz must be in C band [4, 8) GHz or X band [8, 12) GHz");
  }

  Sigma0Tables::~Sigma0Tables() { release(); }

  Sigma0Tables::Sigma0Tables(Sigma0Tables&& other) noexcept
      : storage_(std::exchange(other.storage_, nullptr)),
        built_(std::exchange(other.built_, nullptr)),
        water_wind_mps_(std::exchange(other.water_wind_mps_, 0.0)),
        view_(std::exchange(other.view_, TableView{})) {}

  Sigma0Tables& Sigma0Tables::operator=(Sigma0Tables&& other) noexcept {
    if (this != &other) {
      release();
      storage_ = std::exchange(other.storage_, nullptr);
      built_ = std::exchange(other.built_, nullptr);
      water_wind_mps_ = std::exchange(other.water_wind_mps_, 0.0);
      view_ = std::exchange(other.view_, TableView{});
    }
    return *this;
  }

  void Sigma0Tables::release() noexcept {
    if (built_ != nullptr) {
      cudaEventSynchronize(built_);
      cudaEventDestroy(built_);
    }
    if (storage_ != nullptr) cudaFree(storage_);
    built_ = nullptr;
    storage_ = nullptr;
    water_wind_mps_ = 0.0;
    view_ = TableView{};
  }

  Status Sigma0Tables::create(const TableSpec& spec, cudaStream_t stream) noexcept {
    const double wind_mps = spec.water_wind_mps;
    if (!(std::isfinite(wind_mps) && wind_mps >= kWaterWindLow_mps &&
          wind_mps <= kWaterWindHigh_mps))
      return failure(StatusCode::invalid_argument,
                     "terrain sigma0: water_wind_mps must be finite and in [2, 20] m/s");

    release();
    const Layout layout;
    cudaError_t error = cudaMalloc(&storage_, layout.bytes);
    if (error == cudaSuccess) error = cudaEventCreateWithFlags(&built_, cudaEventDisableTiming);
    if (error != cudaSuccess) {
      release();
      return cuda_status(error);
    }
    float* surface_db = at<float>(storage_, layout.surface);
    float* water_db = at<float>(storage_, layout.water);
    float* permittivity = at<float>(storage_, layout.permittivity);
    CanopyTerms* canopy = at<CanopyTerms>(storage_, layout.canopy);
    models::Complex64* permittivity_fp64 =
        at<models::Complex64>(storage_, layout.permittivity_fp64);
    double* water_means = at<double>(storage_, layout.water_means);

    // The ln-s axis exactly as the nodes are defined: ln s_k = ln s_min + k (ln s_max - ln s_min)
    // / 63.
    const double log_roughness_min = std::log(kRoughnessMin_m);
    const double log_roughness_step =
        (std::log(kRoughnessMax_m) - std::log(kRoughnessMin_m)) / (kRoughnessCount - 1);

    permittivity_kernel<<<1, kThreadsPerBlock, 0, stream>>>(permittivity_fp64, permittivity);
    error = cudaGetLastError();
    if (error == cudaSuccess) {
      surface_kernel<<<block_count(kSurfaceNodeCount), kThreadsPerBlock, 0, stream>>>(
          permittivity_fp64,
          log_roughness_min,
          log_roughness_step,
          surface_db);
      error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
      water_mean_kernel<<<dim3(kWaterEvaluationCount, kBandCount * kPolCount),
                          kThreadsPerBlock,
                          0,
                          stream>>>(wind_mps, water_means);
      error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
      water_node_kernel<<<block_count(kWaterNodeCount), kThreadsPerBlock, 0, stream>>>(water_means,
                                                                                       water_db);
      error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
      canopy_kernel<<<1, kCanopyCount, 0, stream>>>(canopy);
      error = cudaGetLastError();
    }
    if (error == cudaSuccess) error = cudaEventRecord(built_, stream);
    if (error != cudaSuccess) {
      release();
      return cuda_status(error);
    }

    water_wind_mps_ = wind_mps;
    view_ = TableView{surface_db,
                      water_db,
                      permittivity,
                      canopy,
                      static_cast<float>(log_roughness_min),
                      static_cast<float>(log_roughness_step)};
    return success();
  }

  Status Sigma0Tables::wait(cudaStream_t stream) const noexcept {
    if (storage_ == nullptr)
      return failure(StatusCode::invalid_argument, "terrain sigma0: wait before create");
    return cuda_status(cudaStreamWaitEvent(stream, built_, 0));
  }

  Status Sigma0Tables::download(HostTables& tables) const noexcept {
    if (storage_ == nullptr)
      return failure(StatusCode::invalid_argument, "terrain sigma0: download before create");
    cudaError_t error = cudaEventSynchronize(built_);
    if (error != cudaSuccess) return cuda_status(error);

    try {
      tables.surface_db.resize(static_cast<std::size_t>(kSurfaceNodeCount));
      tables.water_db.resize(kWaterNodeCount);
      tables.soil_permittivity.resize(2 * kPermittivityNodeCount);
      tables.canopy.resize(kCanopyCount);
    } catch (...) {
      return failure(StatusCode::out_of_memory, "terrain sigma0: host tables");
    }
    const auto copy = [](void* host, const void* device, std::size_t bytes) {
      return cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost);
    };
    error =
        copy(tables.surface_db.data(), view_.surface_db, sizeof(float) * tables.surface_db.size());
    if (error == cudaSuccess)
      error = copy(tables.water_db.data(), view_.water_db, sizeof(float) * tables.water_db.size());
    if (error == cudaSuccess)
      error = copy(tables.soil_permittivity.data(),
                   view_.soil_permittivity,
                   sizeof(float) * tables.soil_permittivity.size());
    if (error == cudaSuccess)
      error = copy(tables.canopy.data(), view_.canopy, sizeof(CanopyTerms) * tables.canopy.size());
    if (error != cudaSuccess) return cuda_status(error);

    tables.water_wind_mps = water_wind_mps_;
    tables.incidence_count = kIncidenceCount;
    tables.moisture_count = kMoistureCount;
    tables.roughness_count = kRoughnessCount;
    return success();
  }
}  // namespace curf::terrain
