// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Harness of the sea-clutter mechanism checks (mechanism_test.cu and mechanism_*_test.cu):
//   - TestSea: an IEnvironmentModel with closed-form fields, one linear (Gerstner) wave or a calm
//     resolved sea, and the band moments of a stated spectrum, so the single-wave and speckle
//     checks have exact expected values and do not depend on the sea plug-in;
//   - ModalSea: a Gaussian linear sea of the plug-in's spectrum by modes (the boundary admits no
//     ocean_surface target here; the plug-in sea is covered by physics.pipeline.sea_clutter);
//   - Mechanism: curf.sea_clutter.ocean made through the mechanism library's factory and
//     schema;
//   - TestSink: an ICarrierSink with storage sized once, so evaluate can be captured;
//   - Block: a PulseBlock of monostatic rows (host slice in pinned memory, device caches);
//   - device reductions of carrier phasors x = S exp(-i 2 k_r |P - TX|) for the Doppler checks;
//   - the graph census and an allocation-counting allocator.
// One GPU, through the caller's CUDA_VISIBLE_DEVICES; the device is logical 0.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <curf/contracts/data.hpp>
#include <curf/contracts/validation.hpp>
#include <curf/core/allocator.hpp>
#include <curf/core/constants.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf/simulator/stage.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "mechanism/ocean_mechanism.hpp"
#include "mechanism_reference.hpp"
#include "test_support.hpp"

namespace sea_clutter_test::mechanism {

  namespace ref = sea_clutter_test::reference;
  namespace mref = sea_clutter_test::mechanism_reference;
  using sea_clutter_test::CheckLog;

  inline constexpr std::int64_t kSeaEpochNs = 1400000000000000000LL;
  // Blocks start 1000 s after the sea epoch, on a whole GPS second (a breaker-slot boundary).
  inline constexpr std::int64_t kBlockEpochNs = kSeaEpochNs + 1000000000000LL;
  inline constexpr std::uint64_t kScenario = 202;
  inline constexpr std::uint64_t kSceneVersion = 3;
  inline constexpr std::uint32_t kAllFields =
      curf::kEnvElevation | curf::kEnvSlope | curf::kEnvOrbitalVelocity | curf::kEnvWindVelocity |
      curf::kEnvDisplacement | curf::kEnvJacobian | curf::kEnvVelocityDivergence;

  inline bool cuda_ok(CheckLog& log, const std::string& what, cudaError_t error) {
    if (error == cudaSuccess) return true;
    return log.is_true(what, false, cudaGetErrorString(error));
  }

  // ---- Memory ----

  template <typename T>
  class DeviceBuffer {
   public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { reset(); }
    bool allocate(CheckLog& log, std::size_t count) {
      reset();
      count_ = count;
      return count == 0 || cuda_ok(log,
                                   "cudaMalloc",
                                   cudaMalloc(reinterpret_cast<void**>(&data_), sizeof(T) * count));
    }
    bool upload(CheckLog& log, const std::vector<T>& host, cudaStream_t stream) {
      return (count_ >= host.size() || allocate(log, host.size())) &&
             (host.empty() || cuda_ok(log,
                                      "upload",
                                      cudaMemcpyAsync(data_,
                                                      host.data(),
                                                      sizeof(T) * host.size(),
                                                      cudaMemcpyHostToDevice,
                                                      stream)));
    }
    bool download(CheckLog& log,
                  std::vector<T>& host,
                  std::size_t count,
                  cudaStream_t stream) const {
      host.resize(count);
      return count == 0 || (cuda_ok(log,
                                    "download",
                                    cudaMemcpyAsync(host.data(),
                                                    data_,
                                                    sizeof(T) * count,
                                                    cudaMemcpyDeviceToHost,
                                                    stream)) &&
                            cuda_ok(log, "synchronize", cudaStreamSynchronize(stream)));
    }
    void reset() {
      if (data_ != nullptr) cudaFree(data_);
      data_ = nullptr;
      count_ = 0;
    }
    T* data() const { return data_; }
    std::size_t count() const { return count_; }

   private:
    T* data_ = nullptr;
    std::size_t count_ = 0;
  };

  template <typename T>
  class PinnedBuffer {
   public:
    PinnedBuffer() = default;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    ~PinnedBuffer() {
      if (data_ != nullptr) cudaFreeHost(data_);
    }
    bool allocate(CheckLog& log, std::size_t count) {
      if (count == 0) return true;
      if (!cuda_ok(log,
                   "cudaMallocHost",
                   cudaMallocHost(reinterpret_cast<void**>(&data_), sizeof(T) * count)))
        return false;
      std::memset(static_cast<void*>(data_), 0, sizeof(T) * count);
      return true;
    }
    T* data() const { return data_; }

   private:
    T* data_ = nullptr;
  };

  inline curf::TensorView view(void* data,
                               curf::DType dtype,
                               curf::Device device,
                               std::initializer_list<std::int64_t> shape) {
    curf::TensorView v{};
    v.data = data;
    v.dtype = dtype;
    v.device = device;
    v.rank = static_cast<std::uint8_t>(shape.size());
    v.device_id = device == curf::Device::cuda ? 0 : -1;
    int axis = 0;
    for (const std::int64_t extent : shape) v.shape[axis++] = extent;
    return v;
  }

  // ---- Allocation counting and the graph census ----

  class CountingAllocator final : public curf::IAllocator {
   public:
    explicit CountingAllocator(curf::IAllocator* inner) : inner_(inner) {}
    void* allocate(std::size_t bytes, cudaStream_t stream) noexcept override {
      allocations_.fetch_add(1);
      return inner_->allocate(bytes, stream);
    }
    void deallocate(void* pointer, std::size_t bytes, cudaStream_t stream) noexcept override {
      deallocations_.fetch_add(1);
      inner_->deallocate(pointer, bytes, stream);
    }
    std::int64_t allocations() const { return allocations_.load(); }
    std::int64_t deallocations() const { return deallocations_.load(); }

   private:
    curf::IAllocator* inner_;
    std::atomic<std::int64_t> allocations_{0};
    std::atomic<std::int64_t> deallocations_{0};
  };

  struct GraphCensus {
    std::int64_t nodes = 0, kernels = 0, host_nodes = 0, allocation_nodes = 0, host_copies = 0;
    bool inspected = true;
  };

  inline bool device_pointer(const void* pointer) {
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, pointer) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return attributes.type == cudaMemoryTypeDevice;
  }

  inline void take_census(cudaGraph_t graph, GraphCensus& census) {
    std::size_t count = 0;
    if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess) {
      census.inspected = false;
      return;
    }
    std::vector<cudaGraphNode_t> nodes(count);
    if (count > 0 && cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess) {
      census.inspected = false;
      return;
    }
    for (const cudaGraphNode_t node : nodes) {
      cudaGraphNodeType type{};
      if (cudaGraphNodeGetType(node, &type) != cudaSuccess) {
        census.inspected = false;
        continue;
      }
      ++census.nodes;
      if (type == cudaGraphNodeTypeKernel) ++census.kernels;
      if (type == cudaGraphNodeTypeHost) ++census.host_nodes;
      if (type == cudaGraphNodeTypeMemAlloc || type == cudaGraphNodeTypeMemFree)
        ++census.allocation_nodes;
      if (type == cudaGraphNodeTypeMemcpy) {
        cudaMemcpy3DParms p{};
        if (cudaGraphMemcpyNodeGetParams(node, &p) != cudaSuccess ||
            p.kind == cudaMemcpyHostToDevice || p.kind == cudaMemcpyDeviceToHost ||
            p.kind == cudaMemcpyHostToHost ||
            (p.kind != cudaMemcpyDeviceToDevice &&
             !(p.srcArray == nullptr && p.dstArray == nullptr && device_pointer(p.srcPtr.ptr) &&
               device_pointer(p.dstPtr.ptr))))
          ++census.host_copies;
      }
      if (type == cudaGraphNodeTypeGraph) {
        cudaGraph_t child = nullptr;
        if (cudaGraphChildGraphNodeGetGraph(node, &child) == cudaSuccess)
          take_census(child, census);
        else
          census.inspected = false;
      }
    }
  }

  // ---- Runtime: pool, stream, contexts ----

  class Runtime {
   public:
    bool create(CheckLog& log) {
      curf::PoolOptions options;
      options.device = curf::Device::cuda;
      options.device_id = 0;
      options.budget_bytes = std::size_t{16} << 30;
      if (!log.status_ok("memory pool", curf::MemoryPool::create(options, pool_))) return false;
      counting_ = std::make_unique<CountingAllocator>(&pool_);
      return cuda_ok(log, "stream", cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    ~Runtime() {
      if (stream_ != nullptr) cudaStreamDestroy(stream_);
    }
    curf::RunContext run_context(const curf::SceneSnapshot* scene) {
      return {1, 0, counting_.get(), scene, nullptr};
    }
    curf::ExecCtx context() {
      // No workspace: the mechanism declares none and owns its scratch.
      return {stream_, 0, counting_.get(), curf::TensorView{}, curf::RngKey{0, 0}, &limits_};
    }
    cudaStream_t stream() const { return stream_; }
    const CountingAllocator& counter() const { return *counting_; }

   private:
    curf::MemoryPool pool_;
    std::unique_ptr<CountingAllocator> counting_;
    cudaStream_t stream_ = nullptr;
    curf::WorkLimits limits_{std::numeric_limits<std::int64_t>::max(),
                             std::numeric_limits<std::int64_t>::max(),
                             std::numeric_limits<std::int64_t>::max()};
  };

  inline curf::SceneSnapshot make_scene() {
    curf::SceneSnapshot scene{};
    scene.contract = curf::kSceneSnapshotId;
    scene.scenario_id = kScenario;
    scene.version = kSceneVersion;
    return scene;  // reference anchor at the scene origin
  }

  // ---- TestSea: closed-form environment ----

  // One linear wave eta = A cos(psi), psi = K k.a - Omega t + psi0, at label a, in the Gerstner
  // (Lagrangian) form x = a - c A k sin(psi) with choppiness c in {0, 1}; amplitude 0 is calm.
  // Fields at a query point x are those of the particle there (label found by Newton), as the sea
  // plug-in defines them: Eulerian slope -A K k sin(psi)/J, orbital velocity
  // (A Omega cos(psi) k, A Omega sin(psi)), displacement -c A k sin(psi), J = 1 - c A K cos(psi)
  // (or the override J = mean + swing cos(psi)), label-space divergence -A Omega K sin(psi), wind
  // U10 (cos, sin) of its direction.
  struct WaveParams {
    double amplitude_m = 0.0;
    double wavenumber = 2.0 * mref::kPi / 32.0;
    double direction_rad = 0.0;
    double phase0 = 0.3;
    double choppiness = 0.0;
    bool jacobian_override = false;
    double jacobian_mean = 1.0, jacobian_swing = 0.0;
    double wind_mps = 10.0, wind_direction_rad = 0.0;
    __host__ __device__ double omega() const { return sqrt(curf::kStandardGravity * wavenumber); }
  };

  // psi of the particle with label a at time t (s since the sea epoch).
  __host__ __device__ inline double wave_phase(const WaveParams& w,
                                               double ax,
                                               double ay,
                                               double t) {
    return w.wavenumber * (cos(w.direction_rad) * ax + sin(w.direction_rad) * ay) - w.omega() * t +
           w.phase0;
  }

  struct SeaKernelArgs {
    WaveParams wave;
    std::uint32_t fields;
    int columns;
    double epoch_offset_s;  // (call epoch - sea epoch), s
  };

  static __global__ void test_sea_kernel(SeaKernelArgs a,
                                         const float* points,
                                         const double* anchor,
                                         const double* times,
                                         const std::uint32_t* time_index,
                                         std::int64_t n,
                                         std::int32_t m,
                                         float* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const WaveParams& w = a.wave;
    const double x = anchor[0] + points[3 * i];
    const double y = anchor[1] + points[3 * i + 1];
    const std::uint32_t ti = time_index[i];
    const double t = ti < static_cast<std::uint32_t>(m) ? times[ti] + a.epoch_offset_s : nan("");
    const double kx = cos(w.direction_rad), ky = sin(w.direction_rad);
    const double along = kx * x + ky * y;
    const double across_x = x - kx * along, across_y = y - ky * along;
    const double ca = w.choppiness * w.amplitude_m;
    double s = along;
    for (int iteration = 0; iteration < 60; ++iteration) {
      const double psi = w.wavenumber * s - w.omega() * t + w.phase0;
      s -= (s - ca * sin(psi) - along) / (1.0 - ca * w.wavenumber * cos(psi));
    }
    const double psi = w.wavenumber * s - w.omega() * t + w.phase0;
    const double cp = cos(psi), sp = sin(psi);
    const double j_true = 1.0 - ca * w.wavenumber * cp;
    const double jac = w.jacobian_override ? w.jacobian_mean + w.jacobian_swing * cp : j_true;
    const double slope = -w.amplitude_m * w.wavenumber * sp / j_true;
    const double ao = w.amplitude_m * w.omega();
    (void)across_x;
    (void)across_y;
    float* row = out + i * a.columns;
    int column = 0;
    if (a.fields & curf::kEnvElevation) row[column++] = static_cast<float>(w.amplitude_m * cp);
    if (a.fields & curf::kEnvSlope) {
      row[column++] = static_cast<float>(slope * kx);
      row[column++] = static_cast<float>(slope * ky);
    }
    if (a.fields & curf::kEnvOrbitalVelocity) {
      row[column++] = static_cast<float>(ao * cp * kx);
      row[column++] = static_cast<float>(ao * cp * ky);
      row[column++] = static_cast<float>(ao * sp);
    }
    if (a.fields & curf::kEnvWindVelocity) {
      row[column++] = static_cast<float>(w.wind_mps * cos(w.wind_direction_rad));
      row[column++] = static_cast<float>(w.wind_mps * sin(w.wind_direction_rad));
    }
    if (a.fields & curf::kEnvDisplacement) {
      row[column++] = static_cast<float>(-ca * sp * kx);
      row[column++] = static_cast<float>(-ca * sp * ky);
    }
    if (a.fields & curf::kEnvJacobian) row[column++] = static_cast<float>(jac);
    if (a.fields & curf::kEnvVelocityDivergence)
      row[column++] = static_cast<float>(-ao * w.wavenumber * sp);
    if (!isfinite(t))
      for (int c = 0; c < a.columns; ++c) row[c] = nanf("");
  }

  static __global__ void write_moments_kernel(double* out,
                                              double m0,
                                              double m1,
                                              double m2,
                                              double m3,
                                              double m4,
                                              double m5) {
    out[0] = m0;
    out[1] = m1;
    out[2] = m2;
    out[3] = m3;
    out[4] = m4;
    out[5] = m5;
  }

  inline int field_columns(std::uint32_t mask) {
    int columns = 0;
    const std::pair<std::uint32_t, int> k[] = {{curf::kEnvElevation, 1},
                                               {curf::kEnvSlope, 2},
                                               {curf::kEnvOrbitalVelocity, 3},
                                               {curf::kEnvWindVelocity, 2},
                                               {curf::kEnvDisplacement, 2},
                                               {curf::kEnvJacobian, 1},
                                               {curf::kEnvVelocityDivergence, 1}};
    for (const auto& [bit, count] : k)
      if (mask & bit) columns += count;
    return columns;
  }

  class TestSea : public curf::IEnvironmentModel {
   public:
    // spectrum: the expected spectrum whose band moments spectral_moments reports above
    // calm_below_k (none: only the one wave's moments).
    TestSea(const WaveParams& wave,
            std::uint32_t fields = kAllFields,
            const ref::SeaSpectrum* spectrum = nullptr,
            double calm_below_k = 0.0)
        : wave_(wave), fields_(fields), spectrum_(spectrum), calm_below_k_(calm_below_k) {}

    curf::ModelInfo info() const noexcept override {
      return {"test.sea_clutter.sea",
              "IEnvironmentModel",
              1,
              0,
              0,
              curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint32_t fields() const noexcept override { return fields_; }
    curf::Status reserve_samples(const curf::EnvSampleCapacity& capacity,
                                 const curf::ExecCtx&) noexcept override {
      if (capacity.max_points < 0 || capacity.max_times < 0 || capacity.fields == 0 ||
          (capacity.fields & ~fields_))
        return curf::failure(curf::StatusCode::invalid_argument, "test sea capacity");
      capacity_.max_points = std::max(capacity_.max_points, capacity.max_points);
      capacity_.max_times = std::max(capacity_.max_times, capacity.max_times);
      capacity_.fields |= capacity.fields;
      reserved_ = true;
      return curf::success();
    }
    curf::Status sample(std::uint32_t fields,
                        curf::Epoch epoch,
                        const curf::TensorView& points,
                        const curf::TensorView& anchor,
                        const curf::TensorView& times,
                        const curf::TensorView& time_index,
                        const curf::EnvSampleOptions& options,
                        curf::TensorView out,
                        const curf::ExecCtx& ctx) const noexcept override {
      const std::int64_t n = points.shape[0];
      const std::int32_t m = static_cast<std::int32_t>(times.shape[0]);
      if (!reserved_ || (fields & ~capacity_.fields) || fields == 0)
        return curf::failure(curf::StatusCode::invalid_argument, "test sea fields");
      if (n > capacity_.max_points || m > capacity_.max_times)
        return curf::failure(curf::StatusCode::work_limit, "test sea capacity");
      const int columns = field_columns(fields);
      if (points.rank != 2 || points.shape[1] != 3 || out.rank != 2 || out.shape[0] != n ||
          out.shape[1] != columns || time_index.shape[0] != n || !(options.k_max_rad_m > 0.0))
        return curf::failure(curf::StatusCode::invalid_argument, "test sea shapes");
      ++calls_;
      last_k_max_ = options.k_max_rad_m;
      if (n == 0) return curf::success();
      SeaKernelArgs args{wave_,
                         fields,
                         columns,
                         static_cast<double>(epoch.gps_ns - kSeaEpochNs) * 1e-9};
      // A band limit below the wave removes it (the plug-in's |k| < k_max rule).
      if (!(wave_.wavenumber < options.k_max_rad_m)) args.wave.amplitude_m = 0.0;
      test_sea_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, ctx.stream>>>(
          args,
          static_cast<const float*>(points.data),
          static_cast<const double*>(anchor.data),
          static_cast<const double*>(times.data),
          static_cast<const std::uint32_t*>(time_index.data),
          n,
          m,
          static_cast<float*>(out.data));
      return cudaGetLastError() == cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, "test sea kernel");
    }
    curf::Status grid(curf::EnvField,
                      const curf::GridSpec&,
                      curf::Epoch,
                      double,
                      curf::TensorView,
                      const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "test sea has no grid");
    }
    curf::Status spectral_moments(const curf::SpectralBand& band,
                                  curf::TensorView out,
                                  const curf::ExecCtx& ctx) const noexcept override {
      if (!(band.k_lo_rad_m >= 0.0) || !(band.k_hi_rad_m >= band.k_lo_rad_m) ||
          !std::isfinite(band.k_hi_rad_m) || out.dtype != curf::DType::f64 ||
          out.device != curf::Device::cuda || out.data == nullptr)
        return curf::failure(curf::StatusCode::invalid_argument, "test sea band");
      const std::array<double, 6> v = moments(band.k_lo_rad_m, band.k_hi_rad_m);
      write_moments_kernel<<<1, 1, 0, ctx.stream>>>(static_cast<double*>(out.data),
                                                    v[0],
                                                    v[1],
                                                    v[2],
                                                    v[3],
                                                    v[4],
                                                    v[5]);
      return cudaGetLastError() == cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, "test sea moments");
    }

    // The band moments, host: the one wave's (if inside) plus the spectrum's above calm_below_k.
    std::array<double, 6> moments(double k_lo, double k_hi) const {
      std::array<double, 6> v{};
      if (wave_.amplitude_m > 0.0 && wave_.wavenumber >= k_lo && wave_.wavenumber < k_hi) {
        const double chi = wave_.direction_rad - wave_.wind_direction_rad;
        const double e2 = ref::square(wave_.amplitude_m * wave_.wavenumber);
        const double u2 = ref::square(wave_.amplitude_m * wave_.omega());
        v = {0.5 * e2 * ref::square(std::cos(chi)),
             0.5 * e2 * ref::square(std::sin(chi)),
             0.5 * u2 * ref::square(std::cos(chi)),
             0.5 * u2 * ref::square(std::sin(chi)),
             0.5 * u2,
             0.5 * ref::square(wave_.amplitude_m)};
      }
      if (spectrum_ != nullptr) {
        const double lo = std::max(k_lo, calm_below_k_);
        if (k_hi > lo) {
          const ref::SeaMoments s = spectrum_->moments(lo, k_hi);
          for (int i = 0; i < 6; ++i) v[i] += s[i];
        }
      }
      return v;
    }
    const WaveParams& wave() const { return wave_; }
    int calls() const { return calls_; }
    double last_k_max() const { return last_k_max_; }

   private:
    WaveParams wave_;
    std::uint32_t fields_;
    const ref::SeaSpectrum* spectrum_;
    double calm_below_k_;
    curf::EnvSampleCapacity capacity_{};
    bool reserved_ = false;
    mutable int calls_ = 0;
    mutable double last_k_max_ = 0.0;
  };

  // ---- ModalSea: a Gaussian linear sea of the plug-in's spectrum, by modes ----

  // The plug-in's sea (ocean_surface) cannot be named from this directory's CMake (the boundary
  // script admits only sea-clutter targets), so the statistical checks use this modal sea: 32 x 32
  // modes, one per cell of ln k in [k_p/3, k_cut) and direction in [-pi, pi) about the wind, at a
  // seeded point inside the cell, amplitude sqrt(2 Phi(k, theta) dA) with Phi the plug-in's
  // density (reference SeaSpectrum::wavenumber_density)
  // and a seeded uniform phase. Fields as TestSea, summed over the modes, with the Gerstner label
  // found by 2-D Newton at choppiness 1 and the Eulerian slope J^-T grad_a eta. spectral_moments
  // reports the modes' own sums below k_cut and the continuous spectrum above, so the reference
  // receives exactly the statistics the mechanism receives (mref::SeaBands).
  struct ModalArgs {
    const float* amplitude;
    const float* kx;
    const float* ky;
    const float* omega;
    const double* phase;
    int modes;
    double choppiness;
    double wind_x, wind_y;
    double k_max;
    std::uint32_t fields;
    int columns;
    double epoch_offset_s;
  };

  __device__ inline void modal_sum(const ModalArgs& a,
                                   double ax,
                                   double ay,
                                   double t,
                                   bool full,
                                   double* out) {
    // out: [0] eta, [1, 2] grad_a eta, [3, 4, 5] u, v, w, [6, 7] D, [8, 9, 10] J entries 11 12 22,
    // [11] div
    for (int i = 0; i < 12; ++i) out[i] = 0.0;
    out[8] = out[10] = 1.0;
    for (int m = 0; m < a.modes; ++m) {
      const float kx = a.kx[m], ky = a.ky[m];
      const float k = sqrtf(kx * kx + ky * ky);
      if (!(k < a.k_max)) continue;
      const double arg = kx * ax + ky * ay - static_cast<double>(a.omega[m]) * t + a.phase[m];
      const float psi = static_cast<float>(remainder(arg, 2.0 * curf::kPi));
      float s, c;
      sincosf(psi, &s, &c);
      const float amp = a.amplitude[m];
      const float ux = kx / k, uy = ky / k;
      out[6] += -a.choppiness * amp * ux * s;
      out[7] += -a.choppiness * amp * uy * s;
      out[8] += -a.choppiness * amp * kx * ux * c;
      out[9] += -a.choppiness * amp * kx * uy * c;
      out[10] += -a.choppiness * amp * ky * uy * c;
      if (!full) continue;
      const float ao = amp * a.omega[m];
      out[0] += amp * c;
      out[1] += -amp * kx * s;
      out[2] += -amp * ky * s;
      out[3] += ao * ux * c;
      out[4] += ao * uy * c;
      out[5] += ao * s;
      out[11] += -ao * k * s;
    }
  }

  static __global__ void modal_sea_kernel(ModalArgs a,
                                          const float* points,
                                          const double* anchor,
                                          const double* times,
                                          const std::uint32_t* time_index,
                                          std::int64_t n,
                                          std::int32_t m,
                                          float* out) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double x = anchor[0] + points[3 * i];
    const double y = anchor[1] + points[3 * i + 1];
    const std::uint32_t ti = time_index[i];
    const double t = ti < static_cast<std::uint32_t>(m) ? times[ti] + a.epoch_offset_s : nan("");
    double ax = x, ay = y, v[12];
    for (int iteration = 0; a.choppiness > 0.0 && iteration < 5; ++iteration) {
      modal_sum(a, ax, ay, t, false, v);
      const double rx = ax + v[6] - x, ry = ay + v[7] - y;
      const double det = v[8] * v[10] - v[9] * v[9];
      ax -= (v[10] * rx - v[9] * ry) / det;
      ay -= (-v[9] * rx + v[8] * ry) / det;
    }
    modal_sum(a, ax, ay, t, true, v);
    const double det = v[8] * v[10] - v[9] * v[9];
    const double sx = (v[10] * v[1] - v[9] * v[2]) / det;  // J^-T grad_a eta (J symmetric)
    const double sy = (-v[9] * v[1] + v[8] * v[2]) / det;
    float* row = out + i * a.columns;
    int column = 0;
    if (a.fields & curf::kEnvElevation) row[column++] = static_cast<float>(v[0]);
    if (a.fields & curf::kEnvSlope) {
      row[column++] = static_cast<float>(sx);
      row[column++] = static_cast<float>(sy);
    }
    if (a.fields & curf::kEnvOrbitalVelocity)
      for (int k = 3; k < 6; ++k) row[column++] = static_cast<float>(v[k]);
    if (a.fields & curf::kEnvWindVelocity) {
      row[column++] = static_cast<float>(a.wind_x);
      row[column++] = static_cast<float>(a.wind_y);
    }
    if (a.fields & curf::kEnvDisplacement) {
      row[column++] = static_cast<float>(v[6]);
      row[column++] = static_cast<float>(v[7]);
    }
    if (a.fields & curf::kEnvJacobian) row[column++] = static_cast<float>(det);
    if (a.fields & curf::kEnvVelocityDivergence) row[column++] = static_cast<float>(v[11]);
    if (!isfinite(t))
      for (int c = 0; c < a.columns; ++c) row[c] = nanf("");
  }

  inline std::uint64_t splitmix(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  inline double unit(std::uint64_t& state) { return (splitmix(state) >> 11) * 0x1.0p-53; }

  class ModalSea final : public curf::IEnvironmentModel {
   public:
    ModalSea(const ref::SeaState& state,
             double wind_mps,
             double k_cut,
             std::uint64_t seed,
             double choppiness)
        : spectrum_(state), wind_(wind_mps), k_cut_(k_cut), choppiness_(choppiness) {
      const int nk = 32, nt = 32;
      const double k_peak = ref::square(spectrum_.peak_rad_s()) / curf::kStandardGravity;
      const double lo = std::log(k_peak / 3.0), hi = std::log(k_cut);
      const double dl = (hi - lo) / nk, dt = 2.0 * ref::kPi / nt;
      // The mode set is fixed (same for every seed, so the statistics the reference uses do not
      // change between realizations); the seed draws the phases.
      std::uint64_t state_rng = 0x5eedULL;
      std::uint64_t phase_rng = seed * 0x2545f4914f6cdd1dULL + 1;
      for (int i = 0; i < nk; ++i)
        for (int j = 0; j < nt; ++j) {
          const double k = std::exp(lo + (i + unit(state_rng)) * dl);
          const double theta = -ref::kPi + (j + unit(state_rng)) * dt;
          const double area = k * k * dl * dt;
          const double amp = std::sqrt(2.0 * spectrum_.wavenumber_density(k, theta) * area);
          amplitude_.push_back(static_cast<float>(amp));
          kx_.push_back(static_cast<float>(k * std::cos(theta)));
          ky_.push_back(static_cast<float>(k * std::sin(theta)));
          omega_.push_back(static_cast<float>(std::sqrt(curf::kStandardGravity * k)));
          phase_.push_back(2.0 * ref::kPi * unit(phase_rng));
        }
      // The modes' sums, from the float values the device uses.
      for (std::size_t m = 0; m < amplitude_.size(); ++m) {
        const double k = std::hypot(double(kx_[m]), double(ky_[m])), c = kx_[m] / k, s = ky_[m] / k;
        const double a2 = 0.5 * ref::square(double(amplitude_[m])),
                     w2 = ref::square(double(omega_[m]));
        const double add[6] =
            {a2 * k * k * c * c, a2 * k * k * s * s, a2 * w2 * c * c, a2 * w2 * s * s, a2 * w2, a2};
        for (int q = 0; q < 6; ++q) bands_.resolved[q] += add[q];
        bands_.i1_resolved += a2 * double(omega_[m]) * k * c;
        bands_.i2_resolved += a2 * double(omega_[m]) * k * k * c;
        bands_.modes.push_back({a2, k, c, s, double(omega_[m])});
      }
      bands_.intermediate = spectrum_.moments(k_cut, mref::kJoinK);
      bands_.i1_intermediate = mref::sea_first_moment(spectrum_, k_cut, mref::kJoinK);
    }
    bool upload(CheckLog& log, cudaStream_t stream) {
      return d_amplitude_.upload(log, amplitude_, stream) && d_kx_.upload(log, kx_, stream) &&
             d_ky_.upload(log, ky_, stream) && d_omega_.upload(log, omega_, stream) &&
             d_phase_.upload(log, phase_, stream) &&
             cuda_ok(log, "modal upload", cudaStreamSynchronize(stream));
    }
    const mref::SeaBands& bands() const { return bands_; }

    curf::ModelInfo info() const noexcept override {
      return {"test.sea_clutter.modal_sea",
              "IEnvironmentModel",
              1,
              0,
              0,
              curf::ReusePolicy::immutable_model};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint32_t fields() const noexcept override { return kAllFields; }
    curf::Status reserve_samples(const curf::EnvSampleCapacity& capacity,
                                 const curf::ExecCtx&) noexcept override {
      if (capacity.max_points < 0 || capacity.max_times < 0 || capacity.fields == 0 ||
          (capacity.fields & ~kAllFields))
        return curf::failure(curf::StatusCode::invalid_argument, "modal sea capacity");
      capacity_.max_points = std::max(capacity_.max_points, capacity.max_points);
      capacity_.max_times = std::max(capacity_.max_times, capacity.max_times);
      capacity_.fields |= capacity.fields;
      reserved_ = true;
      return curf::success();
    }
    curf::Status sample(std::uint32_t fields,
                        curf::Epoch epoch,
                        const curf::TensorView& points,
                        const curf::TensorView& anchor,
                        const curf::TensorView& times,
                        const curf::TensorView& time_index,
                        const curf::EnvSampleOptions& options,
                        curf::TensorView out,
                        const curf::ExecCtx& ctx) const noexcept override {
      const std::int64_t n = points.shape[0];
      const std::int32_t m = static_cast<std::int32_t>(times.shape[0]);
      if (!reserved_ || (fields & ~capacity_.fields) || fields == 0)
        return curf::failure(curf::StatusCode::invalid_argument, "modal sea fields");
      if (n > capacity_.max_points || m > capacity_.max_times)
        return curf::failure(curf::StatusCode::work_limit, "modal sea capacity");
      const int columns = field_columns(fields);
      if (out.rank != 2 || out.shape[0] != n || out.shape[1] != columns ||
          !(options.k_max_rad_m > 0.0))
        return curf::failure(curf::StatusCode::invalid_argument, "modal sea shapes");
      last_k_max_ = options.k_max_rad_m;
      if (n == 0) return curf::success();
      const ModalArgs args{d_amplitude_.data(),
                           d_kx_.data(),
                           d_ky_.data(),
                           d_omega_.data(),
                           d_phase_.data(),
                           static_cast<int>(amplitude_.size()),
                           choppiness_,
                           wind_,
                           0.0,
                           options.k_max_rad_m,
                           fields,
                           columns,
                           static_cast<double>(epoch.gps_ns - kSeaEpochNs) * 1e-9};
      modal_sea_kernel<<<static_cast<unsigned>((n + 127) / 128), 128, 0, ctx.stream>>>(
          args,
          static_cast<const float*>(points.data),
          static_cast<const double*>(anchor.data),
          static_cast<const double*>(times.data),
          static_cast<const std::uint32_t*>(time_index.data),
          n,
          m,
          static_cast<float*>(out.data));
      return cudaGetLastError() == cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, "modal sea kernel");
    }
    curf::Status grid(curf::EnvField,
                      const curf::GridSpec&,
                      curf::Epoch,
                      double,
                      curf::TensorView,
                      const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "modal sea has no grid");
    }
    curf::Status spectral_moments(const curf::SpectralBand& band,
                                  curf::TensorView out,
                                  const curf::ExecCtx& ctx) const noexcept override {
      if (!(band.k_lo_rad_m >= 0.0) || !(band.k_hi_rad_m >= band.k_lo_rad_m) ||
          !std::isfinite(band.k_hi_rad_m) || out.dtype != curf::DType::f64 ||
          out.device != curf::Device::cuda || out.data == nullptr)
        return curf::failure(curf::StatusCode::invalid_argument, "modal sea band");
      std::array<double, 6> v{};
      for (std::size_t q = 0; q < amplitude_.size(); ++q) {
        const double k = std::hypot(double(kx_[q]), double(ky_[q]));
        if (k < band.k_lo_rad_m || !(k < band.k_hi_rad_m)) continue;
        const double c = kx_[q] / k, s = ky_[q] / k;
        const double a2 = 0.5 * ref::square(double(amplitude_[q])),
                     w2 = ref::square(double(omega_[q]));
        const double add[6] =
            {a2 * k * k * c * c, a2 * k * k * s * s, a2 * w2 * c * c, a2 * w2 * s * s, a2 * w2, a2};
        for (int i = 0; i < 6; ++i) v[i] += add[i];
      }
      const double lo = std::max(band.k_lo_rad_m, k_cut_);
      if (band.k_hi_rad_m > lo) {
        const ref::SeaMoments s = spectrum_.moments(lo, band.k_hi_rad_m);
        for (int i = 0; i < 6; ++i) v[i] += s[i];
      }
      write_moments_kernel<<<1, 1, 0, ctx.stream>>>(static_cast<double*>(out.data),
                                                    v[0],
                                                    v[1],
                                                    v[2],
                                                    v[3],
                                                    v[4],
                                                    v[5]);
      return cudaGetLastError() == cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, "modal sea moments");
    }
    double last_k_max() const { return last_k_max_; }

   private:
    ref::SeaSpectrum spectrum_;
    double wind_, k_cut_, choppiness_;
    std::vector<float> amplitude_, kx_, ky_, omega_;
    std::vector<double> phase_;
    DeviceBuffer<float> d_amplitude_, d_kx_, d_ky_, d_omega_;
    DeviceBuffer<double> d_phase_;
    mref::SeaBands bands_{};
    curf::EnvSampleCapacity capacity_{};
    bool reserved_ = false;
    mutable double last_k_max_ = 0.0;
  };

  // ---- The mechanism ----

  // The shortest round-trip text of a double, with a decimal point so YAML reads a real.
  inline std::string real(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    std::string text(buffer);
    if (text.find_first_of(".eEn") == std::string::npos) text += ".0";
    return text;
  }

  struct MechanismConfig {
    std::uint64_t seed = 11;
    double origin_m[2] = {-64.0, -64.0};
    double extent_m[2] = {128.0, 128.0};
    double spacing_m = 2.0;
    double frequency_hz = 5.405e9;
    bool bragg = true, specular = true, breaking = true, modulation = true, speckle = true;
    std::int64_t pool = -1;  // breaker_pool_capacity; -1 omits it (derived)
    // max_block_rows: unset, Run::start writes its max_rows and Mechanism::create omits the
    // key (the default 16); set, the value is written as given.
    std::optional<std::int64_t> max_block_rows;
    // sea_time_step_s: unset keeps the derived default.
    std::optional<double> sea_time_step_s;
  };

  inline std::string mechanism_yaml(const MechanismConfig& c) {
    const auto flag = [](bool v) { return v ? "true" : "false"; };
    std::string yaml =
        "seed: " + std::to_string(c.seed) + "\nregion: {origin_m: [" + real(c.origin_m[0]) + ", " +
        real(c.origin_m[1]) + "], extent_m: [" + real(c.extent_m[0]) + ", " + real(c.extent_m[1]) +
        "]}\npatch_spacing_m: " + real(c.spacing_m) + "\nfrequency_hz: " + real(c.frequency_hz) +
        "\ncomponents: {bragg: " + flag(c.bragg) + ", specular: " + flag(c.specular) +
        ", breaking: " + flag(c.breaking) + ", modulation: " + flag(c.modulation) +
        ", speckle: " + flag(c.speckle) + "}\n";
    if (c.pool >= 0) yaml += "breaker_pool_capacity: " + std::to_string(c.pool) + "\n";
    if (c.max_block_rows) yaml += "max_block_rows: " + std::to_string(*c.max_block_rows) + "\n";
    if (c.sea_time_step_s) yaml += "sea_time_step_s: " + real(*c.sea_time_step_s) + "\n";
    return yaml;
  }

  class Mechanism {
   public:
    Mechanism() = default;
    Mechanism(const Mechanism&) = delete;
    Mechanism& operator=(const Mechanism&) = delete;
    ~Mechanism() {
      delete model_;
      if (document_ != nullptr) curf::config::destroy_document(document_);
    }
    // Parse and create; the status of whichever step failed (parse or factory).
    curf::Status create(const MechanismConfig& config) {
      const std::string yaml = mechanism_yaml(config);
      curf::config::Error error{};
      curf::Status status = curf::config::parse_yaml(curf::sea_clutter::ocean_mechanism_schema(),
                                                     {yaml.data(), yaml.size()},
                                                     document_,
                                                     error);
      if (!curf::is_ok(status)) return status;
      status = curf::sea_clutter::create_ocean_mechanism(curf::config::params(*document_), model_);
      if (!curf::is_ok(status)) return status;
      ocean_ = dynamic_cast<curf::sea_clutter::OceanMechanism*>(model_);
      scatter_ = dynamic_cast<curf::IScatteringMechanism*>(model_);
      binder_ = dynamic_cast<curf::IModelBinder*>(model_);
      return ocean_ && scatter_ && binder_
                 ? curf::success()
                 : curf::failure(curf::StatusCode::internal, "mechanism interfaces");
    }
    curf::Status bind(curf::IModel* sea) {
      binding_ = {0, sea};
      curf::ModelBindings bindings;
      bindings.data = &binding_;
      bindings.count = 1;
      return binder_->bind(bindings);
    }
    curf::IScatteringMechanism& scatter() const { return *scatter_; }
    curf::sea_clutter::OceanMechanism& ocean() const { return *ocean_; }
    curf::IModel* model() const { return model_; }

   private:
    curf::config::Document* document_ = nullptr;
    curf::IModel* model_ = nullptr;
    curf::sea_clutter::OceanMechanism* ocean_ = nullptr;
    curf::IScatteringMechanism* scatter_ = nullptr;
    curf::IModelBinder* binder_ = nullptr;
    curf::ModelBinding binding_{};
  };

  // ---- The sink ----

  class TestSink final : public curf::ICarrierSink {
   public:
    bool size(CheckLog& log, std::int64_t rows, std::int64_t carriers) {
      rows_ = rows;
      carriers_ = carriers;
      const std::size_t cells = static_cast<std::size_t>(rows * carriers);
      // The anchor starts as NaN: a mechanism that does not write it fails every position check.
      return anchor_.allocate(log, 3) &&
             cuda_ok(log,
                     "poison the anchor",
                     cudaMemset(anchor_.data(), 0xFF, 3 * sizeof(double))) &&
             // The mechanism writes the anchor on a non-blocking stream: finish the poison first.
             cuda_ok(log, "synchronize the poison", cudaDeviceSynchronize()) &&
             position_.allocate(log, 3 * cells) && velocity_.allocate(log, 3 * cells) &&
             amplitude_.allocate(log, 2 * cells) && instance_.allocate(log, carriers) &&
             class_.allocate(log, carriers) && bounce_.allocate(log, carriers);
    }
    curf::Status reserve(const curf::CarrierBatchHeader& header,
                         const curf::SpectralCurveBinding&,
                         curf::CarrierReservation* out,
                         const curf::ExecCtx&) noexcept override {
      ++reserves;
      last = header;
      if (header.n_tx > rows_ || header.n_carriers > carriers_ || header.n_tx < 0 ||
          header.n_carriers < 0 || !out)
        return curf::failure(curf::StatusCode::work_limit, "test sink capacity");
      const std::int64_t t = header.n_tx, c = header.n_carriers;
      out->token = ++token_;
      curf::CarrierArrays& a = out->arrays;
      a = {};
      a.anchor = view(anchor_.data(), curf::DType::f64, curf::Device::cuda, {3});
      a.entry_pos = view(position_.data(), curf::DType::f64, curf::Device::cuda, {t, c, 3});
      a.velocity = view(velocity_.data(), curf::DType::f32, curf::Device::cuda, {t, c, 3});
      a.amplitude = view(amplitude_.data(), curf::DType::c64, curf::Device::cuda, {t, c, 2});
      a.instance_id = view(instance_.data(), curf::DType::i64, curf::Device::cuda, {c});
      a.class_id = view(class_.data(), curf::DType::u16, curf::Device::cuda, {c});
      a.bounce_order = view(bounce_.data(), curf::DType::u8, curf::Device::cuda, {c});
      return curf::success();
    }
    curf::Status submit(const curf::CarrierBatchHeader& header,
                        std::uint64_t token,
                        const curf::ExecCtx&) noexcept override {
      ++submits;
      submitted = header;
      return token == token_ ? curf::success()
                             : curf::failure(curf::StatusCode::invalid_argument, "token");
    }
    curf::Status cancel(std::uint64_t, const curf::ExecCtx&) noexcept override {
      ++cancels;
      return curf::success();
    }
    const double* anchor() const { return anchor_.data(); }
    const double* position() const { return position_.data(); }
    const float* velocity() const { return velocity_.data(); }
    const curf::c64* amplitude() const { return amplitude_.data(); }

    curf::CarrierBatchHeader last{}, submitted{};
    int reserves = 0, submits = 0, cancels = 0;

   private:
    std::int64_t rows_ = 0, carriers_ = 0;
    std::uint64_t token_ = 0;
    DeviceBuffer<double> anchor_, position_;
    DeviceBuffer<float> velocity_;
    DeviceBuffer<curf::c64> amplitude_;
    DeviceBuffer<std::int64_t> instance_;
    DeviceBuffer<std::uint16_t> class_;
    DeviceBuffer<std::uint8_t> bounce_;
  };

  // The carriers of one block, on the host: positions absolute (scene frame, m).
  struct Carriers {
    std::int64_t rows = 0, count = 0;
    std::vector<double> position;                // [T, C, 3]
    std::vector<float> velocity;                 // [T, C, 3]
    std::vector<std::complex<float>> amplitude;  // [T, C, 2]: [S_hh, S_vv]
    std::vector<double> raw_position;            // for bitwise comparisons
    std::vector<curf::c64> raw_amplitude;
    const double* p(std::int64_t t, std::int64_t c) const { return &position[3 * (t * count + c)]; }
    const float* v(std::int64_t t, std::int64_t c) const { return &velocity[3 * (t * count + c)]; }
    std::complex<float> s(std::int64_t t, std::int64_t c, int pol) const {
      return amplitude[2 * (t * count + c) + pol];
    }
  };

  inline bool download(CheckLog& log,
                       const TestSink& sink,
                       std::int64_t rows,
                       std::int64_t count,
                       cudaStream_t stream,
                       Carriers& out) {
    const std::size_t cells = static_cast<std::size_t>(rows * count);
    out.rows = rows;
    out.count = count;
    std::vector<double> anchor(3);
    std::vector<curf::c64> amplitude(2 * cells);
    out.raw_position.resize(3 * cells);
    out.velocity.resize(3 * cells);
    if (!cuda_ok(log,
                 "download anchor",
                 cudaMemcpyAsync(anchor.data(),
                                 sink.anchor(),
                                 3 * sizeof(double),
                                 cudaMemcpyDeviceToHost,
                                 stream)) ||
        !cuda_ok(log,
                 "download positions",
                 cudaMemcpyAsync(out.raw_position.data(),
                                 sink.position(),
                                 3 * cells * sizeof(double),
                                 cudaMemcpyDeviceToHost,
                                 stream)) ||
        !cuda_ok(log,
                 "download velocity",
                 cudaMemcpyAsync(out.velocity.data(),
                                 sink.velocity(),
                                 3 * cells * sizeof(float),
                                 cudaMemcpyDeviceToHost,
                                 stream)) ||
        !cuda_ok(log,
                 "download amplitude",
                 cudaMemcpyAsync(amplitude.data(),
                                 sink.amplitude(),
                                 2 * cells * sizeof(curf::c64),
                                 cudaMemcpyDeviceToHost,
                                 stream)) ||
        !cuda_ok(log, "synchronize the download", cudaStreamSynchronize(stream)))
      return false;
    out.raw_amplitude = amplitude;
    out.position.resize(3 * cells);
    for (std::size_t i = 0; i < 3 * cells; ++i)
      out.position[i] = anchor[i % 3] + out.raw_position[i];
    out.amplitude.resize(2 * cells);
    std::memcpy(static_cast<void*>(out.amplitude.data()),
                amplitude.data(),
                2 * cells * sizeof(curf::c64));
    return true;
  }

  // ---- Pulse blocks ----

  struct Row {
    double t_s;                  // since the block epoch
    std::array<double, 3> tx_m;  // scene frame, static radar (velocity 0)
    std::int64_t id;
    double carrier_hz;
  };

  // The TX of a monostatic look at incidence theta and horizontal look azimuth phi_look (radar
  // to cell, from +x = the wind direction) toward `center` at slant range `slant`.
  inline std::array<double, 3> tx_for(double theta,
                                      double phi_look,
                                      double slant,
                                      std::array<double, 3> center = {0, 0, 0}) {
    return {center[0] - slant * std::sin(theta) * std::cos(phi_look),
            center[1] - slant * std::sin(theta) * std::sin(phi_look),
            center[2] + slant * std::cos(theta)};
  }

  class Block {
   public:
    // The device positions are relative to `anchor`, the block anchor (scene origin by default).
    bool build(CheckLog& log,
               const std::vector<Row>& rows,
               std::int64_t block_index,
               std::int64_t epoch_ns,
               cudaStream_t stream,
               const std::array<double, 3>& anchor_m = {0.0, 0.0, 0.0}) {
      const std::int64_t t = static_cast<std::int64_t>(rows.size());
      const std::size_t n = rows.size();
      std::vector<std::int64_t> id(n);
      std::vector<double> time(n), pos(3 * n), carrier(n), zero_times(n, 0.0);
      std::vector<float> vel(3 * n, 0.0F), att(4 * n, 0.0F), power(n, 1.0F);
      std::vector<std::uint32_t> zeros(n, 0);
      std::vector<std::int32_t> nominal(n);
      for (std::size_t i = 0; i < n; ++i) {
        id[i] = rows[i].id;
        time[i] = rows[i].t_s;
        for (int a = 0; a < 3; ++a) pos[3 * i + a] = rows[i].tx_m[a] - anchor_m[a];
        carrier[i] = rows[i].carrier_hz;
        att[4 * i] = 1.0F;
        nominal[i] = static_cast<std::int32_t>(i);
      }
      if (!h_id_.allocate(log, n) || !h_time_.allocate(log, n) || !h_pos_.allocate(log, 3 * n) ||
          !h_vel_.allocate(log, 3 * n) || !h_att_.allocate(log, 4 * n) ||
          !h_u32_.allocate(log, n) || !h_kind_.allocate(log, n) || !h_carrier_.allocate(log, n) ||
          !h_power_.allocate(log, n) || !h_channel_.allocate(log, 1) || !h_pol_.allocate(log, 1))
        return false;
      for (std::size_t i = 0; i < n; ++i) {
        h_id_.data()[i] = rows[i].id;
        h_time_.data()[i] = rows[i].t_s;
        for (int a = 0; a < 3; ++a) h_pos_.data()[3 * i + a] = rows[i].tx_m[a];
        h_att_.data()[4 * i] = 1.0;
        h_carrier_.data()[i] = rows[i].carrier_hz;
        h_power_.data()[i] = 1.0F;
      }
      const std::vector<double> anchor = {anchor_m[0], anchor_m[1], anchor_m[2]};
      if (!d_anchor_.upload(log, anchor, stream) || !d_id_.upload(log, id, stream) ||
          !d_time_.upload(log, time, stream) || !d_pos_.upload(log, pos, stream) ||
          !d_vel_.upload(log, vel, stream) || !d_att_.upload(log, att, stream) ||
          !d_carrier_.upload(log, carrier, stream) || !d_u32_.upload(log, zeros, stream) ||
          !d_power_.upload(log, power, stream) || !d_nominal_.upload(log, nominal, stream) ||
          !d_zero_times_.upload(log, zero_times, stream) ||
          !cuda_ok(log, "block upload", cudaStreamSynchronize(stream)))
        return false;
      using curf::Device;
      using curf::DType;
      curf::PulseBlock& p = pulse_;
      p = {};
      p.header.contract = curf::kPulseBlockId;
      p.header.run_id = 1;
      p.header.scenario_id = kScenario;
      p.header.receiver_id = 7;
      p.header.block_index = block_index;
      p.header.window_begin = rows.empty() ? 0 : rows.front().id;
      p.header.window_count = static_cast<std::int32_t>(t);
      p.header.tx_count = static_cast<std::int32_t>(t);
      p.header.epoch = {epoch_ns};
      p.header.scene_version = kSceneVersion;
      p.tx.count = static_cast<std::int32_t>(t);
      p.tx.transmission_id = view(h_id_.data(), DType::i64, Device::host_pinned, {t});
      p.tx.transmitter_id = view(h_u32_.data(), DType::u32, Device::host_pinned, {t});
      p.tx.kind = view(h_kind_.data(), DType::u8, Device::host_pinned, {t});
      p.tx.TxTime = view(h_time_.data(), DType::f64, Device::host_pinned, {t});
      p.tx.TxPos = view(h_pos_.data(), DType::f64, Device::host_pinned, {t, 3});
      p.tx.TxVel = view(h_vel_.data(), DType::f64, Device::host_pinned, {t, 3});
      p.tx.TxAtt = view(h_att_.data(), DType::f64, Device::host_pinned, {t, 4});
      p.tx.tx_config_id = p.tx.waveform_id = p.tx.beam_cmd_id = p.tx.tx_pattern_id =
          p.tx.tx_phase_ref_id = view(h_u32_.data(), DType::u32, Device::host_pinned, {t});
      p.tx.carrier_hz = view(h_carrier_.data(), DType::f64, Device::host_pinned, {t});
      p.tx.peak_power_w = view(h_power_.data(), DType::f32, Device::host_pinned, {t});
      p.windows.NominalTx = view(h_id_.data(), DType::i64, Device::host_pinned, {t});
      p.windows.RcvTime = view(h_time_.data(), DType::f64, Device::host_pinned, {t});
      p.windows.RcvPos = view(h_pos_.data(), DType::f64, Device::host_pinned, {t, 3});
      p.windows.RcvVel = view(h_vel_.data(), DType::f64, Device::host_pinned, {t, 3});
      p.windows.RcvAtt = view(h_att_.data(), DType::f64, Device::host_pinned, {t, 4});
      h_channel_.data()[0] = curf::ChannelInfo{{0, 0, 0}, 0, 0.0F, curf::c64(1.0F, 0.0F)};
      p.channels = view(h_channel_.data(), DType::u8, Device::host_pinned, {1});
      p.pol_channels = view(h_pol_.data(), DType::u8, Device::host_pinned, {1});
      curf::PulseBlockDevice& d = p.device;
      d.anchor = view(d_anchor_.data(), DType::f64, Device::cuda, {3});
      d.transmission_id = view(d_id_.data(), DType::i64, Device::cuda, {t});
      d.tx_time = view(d_time_.data(), DType::f64, Device::cuda, {t});
      d.tx_pos = view(d_pos_.data(), DType::f64, Device::cuda, {t, 3});
      d.tx_vel = view(d_vel_.data(), DType::f32, Device::cuda, {t, 3});
      d.tx_att = view(d_att_.data(), DType::f32, Device::cuda, {t, 4});
      d.carrier_hz = view(d_carrier_.data(), DType::f64, Device::cuda, {t});
      d.waveform_id = d.beam_cmd_id = d.tx_pattern_id = d.tx_phase_ref_id = d.rx_phase_ref_id =
          view(d_u32_.data(), DType::u32, Device::cuda, {t});
      d.peak_power_w = view(d_power_.data(), DType::f32, Device::cuda, {t});
      d.nominal_tx = view(d_nominal_.data(), DType::i32, Device::cuda, {t});
      d.rcv_time = view(d_time_.data(), DType::f64, Device::cuda, {t});
      d.rcv_pos = view(d_pos_.data(), DType::f64, Device::cuda, {t, 3});
      d.rcv_vel = view(d_vel_.data(), DType::f32, Device::cuda, {t, 3});
      d.rcv_att = view(d_att_.data(), DType::f32, Device::cuda, {t, 4});
      d.sc0 = d.scss = view(d_zero_times_.data(), DType::f64, Device::cuda, {t});
      rows_ = rows;
      return true;
    }
    // Make the first `count` TX rows look-back rows (data.hpp): the block's windows are the
    // remaining rows' only, so the first rows are no window's nominal transmission.
    void mark_lookback(std::int32_t count) {
      using curf::Device;
      using curf::DType;
      const std::int64_t w = static_cast<std::int64_t>(rows_.size()) - count;
      curf::PulseBlock& p = pulse_;
      p.header.window_begin += count;
      p.header.window_count = static_cast<std::int32_t>(w);
      p.windows.NominalTx = view(h_id_.data() + count, DType::i64, Device::host_pinned, {w});
      p.windows.RcvTime = view(h_time_.data() + count, DType::f64, Device::host_pinned, {w});
      p.windows.RcvPos = view(h_pos_.data() + 3 * count, DType::f64, Device::host_pinned, {w, 3});
      p.windows.RcvVel = view(h_vel_.data() + 3 * count, DType::f64, Device::host_pinned, {w, 3});
      p.windows.RcvAtt = view(h_att_.data() + 4 * count, DType::f64, Device::host_pinned, {w, 4});
      curf::PulseBlockDevice& d = p.device;
      d.nominal_tx = view(d_nominal_.data() + count, DType::i32, Device::cuda, {w});
      d.rcv_time = view(d_time_.data() + count, DType::f64, Device::cuda, {w});
      d.rcv_pos = view(d_pos_.data() + 3 * count, DType::f64, Device::cuda, {w, 3});
      d.rcv_vel = view(d_vel_.data() + 3 * count, DType::f32, Device::cuda, {w, 3});
      d.rcv_att = view(d_att_.data() + 4 * count, DType::f32, Device::cuda, {w, 4});
      d.sc0 = d.scss = view(d_zero_times_.data(), DType::f64, Device::cuda, {w});
    }
    const curf::PulseBlock& pulse() const { return pulse_; }
    const std::vector<Row>& rows() const { return rows_; }
    const double* device_tx() const { return d_pos_.data(); }  // relative to the block anchor

   private:
    curf::PulseBlock pulse_{};
    std::vector<Row> rows_;
    PinnedBuffer<std::int64_t> h_id_;
    PinnedBuffer<double> h_time_, h_pos_, h_vel_, h_att_, h_carrier_;
    PinnedBuffer<std::uint32_t> h_u32_;
    PinnedBuffer<std::uint8_t> h_kind_;
    PinnedBuffer<float> h_power_;
    PinnedBuffer<curf::ChannelInfo> h_channel_;
    PinnedBuffer<curf::PolChannelInfo> h_pol_;
    DeviceBuffer<double> d_anchor_, d_time_, d_pos_, d_carrier_, d_zero_times_;
    DeviceBuffer<std::int64_t> d_id_;
    DeviceBuffer<float> d_vel_, d_att_, d_power_;
    DeviceBuffer<std::uint32_t> d_u32_;
    DeviceBuffer<std::int32_t> d_nominal_;
  };

  // ---- A prepared mechanism over one sea, run block by block ----

  class Run {
   public:
    // Create, bind, size (capacity), prepare; the sink holds max_rows rows of the capacity, and the
    // mechanism's max_block_rows is max_rows unless the config sets it. The caller prepares
    // the sea first (TestSea and ModalSea prepare trivially).
    bool start(CheckLog& log,
               Runtime& runtime,
               curf::IEnvironmentModel& sea,
               const MechanismConfig& config,
               std::int64_t max_rows) {
      runtime_ = &runtime;
      scene_ = make_scene();
      MechanismConfig sized = config;
      if (!sized.max_block_rows) sized.max_block_rows = max_rows;
      if (!log.status_ok("create the mechanism", mechanism_.create(sized)) ||
          !log.status_ok("bind the sea", mechanism_.bind(&sea)) ||
          !log.status_ok("capacity", mechanism_.scatter().capacity(capacity_)) ||
          !log.status_ok("prepare the mechanism",
                         mechanism_.scatter().prepare(runtime.run_context(&scene_))))
        return false;
      return sink_.size(log, max_rows, capacity_.carriers);
    }
    // prepare_collection, then evaluate; the result is in the sink (downloaded when `out`).
    curf::Status evaluate(CheckLog& log, const Block& block) {
      curf::CollectionLookahead lookahead{block.pulse().header.epoch,
                                          block.pulse().header.epoch,
                                          nullptr,
                                          1};
      const curf::ExecCtx ctx = runtime_->context();
      curf::Status status = mechanism_.scatter().prepare_collection(scene_, lookahead, ctx);
      if (curf::is_ok(status))
        status = mechanism_.scatter().evaluate(block.pulse(), scene_, sink_, ctx);
      (void)log;
      return status;
    }
    bool run(CheckLog& log,
             const std::vector<Row>& rows,
             std::int64_t index,
             Carriers* out,
             Block* keep = nullptr) {
      Block local;
      Block& block = keep != nullptr ? *keep : local;
      if (!block.build(log, rows, index, kBlockEpochNs, runtime_->stream())) return false;
      if (!log.status_ok("evaluate block " + std::to_string(index), evaluate(log, block)) ||
          !cuda_ok(log, "synchronize the block", cudaStreamSynchronize(runtime_->stream())))
        return false;
      return out == nullptr || download(log,
                                        sink_,
                                        static_cast<std::int64_t>(rows.size()),
                                        capacity_.carriers,
                                        runtime_->stream(),
                                        *out);
    }
    // The device diagnostics: [0] breakers dropped, [1] J <= 0, [2] J < J_floor, [3] evaluations.
    bool diagnostics(CheckLog& log, std::array<unsigned long long, 4>& out) {
      return cuda_ok(log,
                     "download diagnostics",
                     cudaMemcpyAsync(out.data(),
                                     mechanism_.ocean().diagnostics_device(),
                                     sizeof(out),
                                     cudaMemcpyDeviceToHost,
                                     runtime_->stream())) &&
             cuda_ok(log, "synchronize", cudaStreamSynchronize(runtime_->stream()));
    }
    Mechanism& mechanism() { return mechanism_; }
    TestSink& sink() { return sink_; }
    const curf::MechanismCapacity& capacity() const { return capacity_; }
    curf::sea_clutter::OceanLayout layout() const { return mechanism_.ocean().layout(); }
    curf::SceneSnapshot& scene() { return scene_; }

   private:
    Runtime* runtime_ = nullptr;
    curf::SceneSnapshot scene_{};
    Mechanism mechanism_;
    TestSink sink_;
    curf::MechanismCapacity capacity_{};
  };

  // ---- Layout helpers ----

  inline std::int64_t carrier_of(std::int64_t patch, int component) {
    return 3 * patch + component;
  }
  // Cell-centered grid: patch p = iy nx + ix at origin + ((ix + 1/2) d, (iy + 1/2) d).
  inline std::array<double, 2> grid_point(const MechanismConfig& c,
                                          std::int64_t nx,
                                          std::int64_t patch) {
    return {c.origin_m[0] + (static_cast<double>(patch % nx) + 0.5) * c.spacing_m,
            c.origin_m[1] + (static_cast<double>(patch / nx) + 0.5) * c.spacing_m};
  }

  // Look geometry of a point P from a TX: nominal incidence and look unit vector (radar to P).
  struct Look {
    double theta;             // acos(-l.z)
    std::array<double, 3> l;  // unit, radar to P
    double range;
  };
  inline Look look_of(const std::array<double, 3>& tx, const double* p) {
    const double d[3] = {p[0] - tx[0], p[1] - tx[1], p[2] - tx[2]};
    const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    Look look{0.0, {d[0] / r, d[1] / r, d[2] / r}, r};
    look.theta = std::acos(-look.l[2]);
    return look;
  }

  // ---- Device phasors and lag products (doppler_spectrum) ----

  // x[t][c] = S_pol exp(-i 2 k_r |P - TX_t|), FP64 phase; the patch cell signal removes the
  // specular carrier's range phase: cell[t][p] = sum_j S_j exp(-i 2 k_r (R_j - R_spec)), j < 3.
  static __global__ void phasor_kernel(const double* anchor,
                                       const double* position,
                                       const curf::c64* amplitude,
                                       const double* tx,
                                       std::int64_t rows,
                                       std::int64_t count,
                                       int pol,
                                       double k_r,
                                       std::int64_t row_offset,
                                       std::int64_t stride_rows,
                                       float2* x) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * count) return;
    const std::int64_t t = i / count, c = i % count;
    double r2 = 0.0;
    for (int a = 0; a < 3; ++a) {
      const double d = anchor[a] + position[3 * i + a] - tx[3 * t + a];
      r2 += d * d;
    }
    const double phase = -2.0 * k_r * sqrt(r2);
    const curf::c64 s = amplitude[2 * i + pol];
    const double cs = cos(phase), sn = sin(phase);
    x[(row_offset + t) * count + c] =
        make_float2(static_cast<float>(s.real() * cs - s.imag() * sn),
                    static_cast<float>(s.real() * sn + s.imag() * cs));
    (void)stride_rows;
  }

  static __global__ void cell_kernel(const double* anchor,
                                     const double* position,
                                     const curf::c64* amplitude,
                                     const double* tx,
                                     std::int64_t rows,
                                     std::int64_t count,
                                     std::int64_t patches,
                                     int pol,
                                     double k_r,
                                     std::int64_t row_offset,
                                     float2* cell) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * patches) return;
    const std::int64_t t = i / patches, p = i % patches;
    double range[3];
    for (int j = 0; j < 3; ++j) {
      const std::int64_t e = t * count + 3 * p + j;
      double r2 = 0.0;
      for (int a = 0; a < 3; ++a) {
        const double d = anchor[a] + position[3 * e + a] - tx[3 * t + a];
        r2 += d * d;
      }
      range[j] = sqrt(r2);
    }
    double re = 0.0, im = 0.0;
    for (int j = 0; j < 3; ++j) {
      const curf::c64 s = amplitude[2 * (t * count + 3 * p + j) + pol];
      const double phase = -2.0 * k_r * (range[j] - range[2]);
      re += s.real() * cos(phase) - s.imag() * sin(phase);
      im += s.real() * sin(phase) + s.imag() * cos(phase);
    }
    cell[(row_offset + t) * patches + p] =
        make_float2(static_cast<float>(re), static_cast<float>(im));
  }

  // acc[m] += sum_c sum_{n < N - m} x[n + m][c] conj(x[n][c]) for m < lags (FP64 atomics).
  static __global__ void lag_kernel(const float2* x,
                                    std::int64_t rows,
                                    std::int64_t count,
                                    int lags,
                                    double* acc) {
    const std::int64_t c = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (c >= count || m >= lags) return;
    double re = 0.0, im = 0.0;
    for (std::int64_t n = 0; n + m < rows; ++n) {
      const float2 a = x[(n + m) * count + c], b = x[n * count + c];
      re += static_cast<double>(a.x) * b.x + static_cast<double>(a.y) * b.y;
      im += static_cast<double>(a.y) * b.x - static_cast<double>(a.x) * b.y;
    }
    atomicAdd(&acc[2 * m], re);
    atomicAdd(&acc[2 * m + 1], im);
  }

  inline bool lags(CheckLog& log,
                   const DeviceBuffer<float2>& x,
                   std::int64_t rows,
                   std::int64_t count,
                   int lag_count,
                   cudaStream_t stream,
                   std::vector<std::complex<double>>& out) {
    DeviceBuffer<double> acc;
    if (!acc.allocate(log, 2 * static_cast<std::size_t>(lag_count)) ||
        !cuda_ok(log,
                 "clear",
                 cudaMemsetAsync(acc.data(), 0, sizeof(double) * 2 * lag_count, stream)))
      return false;
    const dim3 grid(static_cast<unsigned>((count + 255) / 256), static_cast<unsigned>(lag_count));
    lag_kernel<<<grid, 256, 0, stream>>>(x.data(), rows, count, lag_count, acc.data());
    std::vector<double> host;
    if (!cuda_ok(log, "lag kernel", cudaGetLastError()) ||
        !acc.download(log, host, 2 * static_cast<std::size_t>(lag_count), stream))
      return false;
    out.resize(lag_count);
    for (int m = 0; m < lag_count; ++m) out[m] = {host[2 * m], host[2 * m + 1]};
    return true;
  }

}  // namespace sea_clutter_test::mechanism
