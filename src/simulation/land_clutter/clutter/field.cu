// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Prepare-time static draws and the per-row clutter carrier kernel.
 *
 * Every random draw is a keyed Philox draw (curf/core/rng.hpp) of (seed, region, i, j,
 * draw), so a patch's values do not depend on its carrier slot, the block or the row.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf/core/rng.hpp>

#include "clutter/field.hpp"

namespace curf::land_clutter {

  struct ClutterField::DeviceRegion {
    double spacing_m;
    RngKey static_key, motion_key;
    std::int32_t family;
    double shape, weibull_scale;
    std::int32_t motion_enabled;
    double dc_amplitude, ac_amplitude, beta_s_per_m;
  };

  namespace {
    constexpr unsigned kThreads = 256;

    // The DrawIndex of a patch's draw: (i, j) biased into the unsigned fields.
    __device__ rng::Words patch_words(RngKey key,
                                      std::int32_t i,
                                      std::int32_t j,
                                      std::uint64_t group) {
      const std::uint32_t biased_i = static_cast<std::uint32_t>(i) ^ 0x80000000u;
      const std::uint32_t biased_j = static_cast<std::uint32_t>(j) ^ 0x80000000u;
      rng::Words counter{};
      std::uint32_t lane = 0;
      rng::counter_for(key,
                       {static_cast<std::int64_t>(biased_i), biased_j, 4 * group},
                       counter,
                       lane);
      return rng::philox4x32_10(counter, key.k0);
    }

    // Open uniform in (0, 1) with 52 random bits: (k + 1/2) 2^-52, k from two words.
    __device__ double uniform52(std::uint32_t high, std::uint32_t low) {
      const std::uint64_t k = (static_cast<std::uint64_t>(high >> 6) << 26) | (low >> 6);
      return (static_cast<double>(k) + 0.5) * 0x1p-52;
    }

    // Standard normal by Box-Muller from two open uniforms.
    __device__ double box_muller(double radius_uniform, double angle_uniform) {
      double sine = 0, cosine = 0;
      sincospi(2.0 * angle_uniform, &sine, &cosine);
      return sqrt(-2.0 * log(radius_uniform)) * cosine;
    }

    // Gamma(a, 1) by Marsaglia-Tsang (a >= 1); attempt k uses groups 2 + 2k and 3 + 2k.
    __device__ double gamma_draw(RngKey key, std::int32_t i, std::int32_t j, double a) {
      const double d = a - 1.0 / 3.0, c = 1.0 / sqrt(9.0 * d);
      for (int attempt = 0; attempt < kGammaAttempts; ++attempt) {
        const rng::Words normal = patch_words(key, i, j, 2 + 2 * attempt);
        const double x =
            box_muller(uniform52(normal.v[0], normal.v[1]), uniform52(normal.v[2], normal.v[3]));
        double v = 1.0 + c * x;
        if (v <= 0) continue;
        v = v * v * v;
        const rng::Words accept = patch_words(key, i, j, 3 + 2 * attempt);
        const double u = uniform52(accept.v[0], accept.v[1]);
        if (log(u) < 0.5 * x * x + d - d * v + d * log(v)) return d * v;
      }
      return d;  // reached with probability far below 1e-50
    }

    // The static draws, E|statistic|^2 = 1.
    // K and Rayleigh: statistic = c_p, a unit complex Gaussian, and texture = sqrt(tau_p)
    // (1 for Rayleigh), so the amplitude is sqrt(sigma0 A tau_p) (dc c_p + ac g_p(t)).
    // Weibull and log-normal: statistic = s_p, the family's static amplitude with a uniform
    // phase, and texture = 1; the amplitude is sqrt(sigma0 A) s_p (dc + ac g_p(t)).
    __global__ void statistic_kernel(const ClutterField::DeviceRegion* regions,
                                     const PatchSetup* patches,
                                     c64* statistic,
                                     float* texture_amplitude,
                                     std::int64_t count) {
      const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (p >= count) return;
      const PatchSetup patch = patches[p];
      const ClutterField::DeviceRegion& region = regions[patch.region];
      const rng::Words base = patch_words(region.static_key, patch.i, patch.j, 0);
      const double u0 = uniform52(base.v[0], base.v[1]);
      const double u1 = uniform52(base.v[2], base.v[3]);
      double magnitude = 0, texture_root = 1;
      switch (static_cast<DistributionFamily>(region.family)) {
        case DistributionFamily::rayleigh:
          magnitude = sqrt(-log(u0));
          break;
        case DistributionFamily::k: {
          const double nu = region.shape;
          double texture = gamma_draw(region.static_key, patch.i, patch.j, nu < 1 ? nu + 1 : nu);
          if (nu < 1) {
            const rng::Words boost = patch_words(region.static_key, patch.i, patch.j, 130);
            texture *= pow(uniform52(boost.v[0], boost.v[1]), 1.0 / nu);
          }
          texture_root = sqrt(texture / nu);
          magnitude = sqrt(-log(u0));
          break;
        }
        case DistributionFamily::weibull:
          magnitude = region.weibull_scale * pow(-log(u0), 1.0 / region.shape);
          break;
        case DistributionFamily::lognormal: {
          const rng::Words normal = patch_words(region.static_key, patch.i, patch.j, 1);
          const double z =
              box_muller(uniform52(normal.v[0], normal.v[1]), uniform52(normal.v[2], normal.v[3]));
          const double sigma = region.shape;
          magnitude = exp(0.5 * (sigma * z - 0.5 * sigma * sigma));
          break;
        }
      }
      double sine = 0, cosine = 0;
      sincospi(2.0 * u1, &sine, &cosine);
      statistic[p] =
          c64(static_cast<float>(magnitude * cosine), static_cast<float>(magnitude * sine));
      texture_amplitude[p] = static_cast<float>(texture_root);
    }

    struct ClutterCarriersKernelArgs {
      const ClutterField::DeviceRegion* regions;
      const ReflectivityTable* tables;
      const PatchSetup* patches;
      const c64* statistic;
      const float* texture;
      std::int64_t count;
      std::int32_t phasors;
      SourceRows rows;
      CarrierOutputs out;
      ReceiveSpan span;
    };

    // Rows one thread evaluates: the motion phasors' random draws are made once per
    // (patch, chunk) instead of once per (patch, row). On H100 with 100k patches and 64
    // rows the kernel took 3.46 ms with one row per thread, 1.79 ms with chunks of 8
    // and the sums in registers (138 registers: one block per SM), and less with the
    // row tables and sums in shared memory (92 registers). 16 rows of sums do not fit
    // the static shared memory.
    constexpr int kRowChunk = 8;

    // g_p(t_r) = M^-1/2 sum_m exp(i 2 pi (f_m t_r + phi_m)) for the `count` rows r of a
    // chunk, with f_m = v_m doppler_per_velocity[r], summed in out[r * stride] (this
    // thread's shared-memory column); phasor m uses words 2m and 2m + 1. Each row's sum
    // runs over m in order, so it equals the one-row evaluation.
    __device__ void motion_phasors(const ClutterField::DeviceRegion& region,
                                   std::int32_t i,
                                   std::int32_t j,
                                   std::int32_t phasors,
                                   const double* doppler_per_velocity,
                                   const double* time_s,
                                   int count,
                                   double2* out,
                                   unsigned stride) {
      for (int r = 0; r < count; ++r) out[r * stride] = {0.0, 0.0};
      for (std::int32_t group = 0; 2 * group < phasors; ++group) {
        const rng::Words words = patch_words(region.motion_key, i, j, group);
        for (int half = 0; half < 2 && 2 * group + half < phasors; ++half) {
          const double velocity =
              billingsley_ac_velocity(region.beta_s_per_m,
                                      rng::open_uniform_from_word(words.v[2 * half]));
          const double phase = rng::open_uniform_from_word(words.v[2 * half + 1]);
          for (int r = 0; r < count; ++r) {
            double cycles = velocity * doppler_per_velocity[r] * time_s[r] + phase;
            cycles -= floor(cycles);
            double sine = 0, cosine = 0;
            sincospi(2.0 * cycles, &sine, &cosine);
            double2& sum = out[r * stride];
            sum.x += cosine;
            sum.y += sine;
          }
        }
      }
      const double scale = rsqrt(static_cast<double>(phasors));
      for (int r = 0; r < count; ++r) {
        double2& sum = out[r * stride];
        sum = {sum.x * scale, sum.y * scale};
      }
    }

    // One thread per (patch, chunk of kRowChunk rows); chunks stride over gridDim.y. A
    // chunk's row times and Doppler factors are shared by the block, and each thread
    // sums its motion phasors in shared memory, so the kernel holds few registers.
    // Row 0 also writes the labels and thread 0 the anchor. A launch with no patches
    // returns at once.
    __global__ void clutter_carriers_kernel(const ClutterCarriersKernelArgs args) {
      __shared__ double chunk_time_s[kRowChunk], chunk_doppler_per_velocity[kRowChunk];
      __shared__ double2 chunk_motion[kRowChunk * kThreads];
      const std::int64_t p = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (p == 0 && blockIdx.y == 0 && args.count > 0)
        for (int k = 0; k < 3; ++k) args.out.anchor[k] = args.rows.anchor[k];
      // Block-uniform: a block with no patches never reaches a barrier.
      if (static_cast<std::int64_t>(blockIdx.x) * blockDim.x >= args.count) return;
      const bool active = p < args.count;
      const PatchSetup patch = args.patches[active ? p : 0];
      const ClutterField::DeviceRegion& region = args.regions[patch.region];
      const double x = (static_cast<double>(patch.i) + 0.5) * region.spacing_m;
      const double y = (static_cast<double>(patch.j) + 0.5) * region.spacing_m;
      const double relative[3] = {x - args.rows.anchor_m[0],
                                  y - args.rows.anchor_m[1],
                                  0.0 - args.rows.anchor_m[2]};
      const double entry[3] = {relative[0], relative[1], relative[2]};
      const c64 statistic = args.statistic[active ? p : 0];
      const double texture = static_cast<double>(args.texture[active ? p : 0]);
      const auto family = static_cast<DistributionFamily>(region.family);
      // K and Rayleigh carry the motion in the speckle; Weibull and log-normal modulate their
      // static amplitude.
      const bool gaussian_speckle =
          family == DistributionFamily::k || family == DistributionFamily::rayleigh;
      const std::int64_t carriers = args.count;
      double2* motion = chunk_motion + threadIdx.x;
      for (std::int32_t chunk = blockIdx.y * kRowChunk; chunk < args.rows.rows;
           chunk += gridDim.y * kRowChunk) {
        const int count = min(kRowChunk, args.rows.rows - chunk);
        if (threadIdx.x < static_cast<unsigned>(count)) {
          const std::int32_t row = chunk + static_cast<std::int32_t>(threadIdx.x);
          chunk_time_s[threadIdx.x] = args.rows.epoch_offset_s + args.rows.tx_time[row];
          chunk_doppler_per_velocity[threadIdx.x] =
              2.0 * args.rows.carrier_hz[row] / curf::kSpeedOfLight;
        }
        __syncthreads();
        if (active && region.motion_enabled)
          motion_phasors(region,
                         patch.i,
                         patch.j,
                         args.phasors,
                         chunk_doppler_per_velocity,
                         chunk_time_s,
                         count,
                         motion,
                         kThreads);
        for (int r = 0; active && r < count; ++r) {
          const std::int32_t row = chunk + r;
          const std::int64_t index = static_cast<std::int64_t>(row) * carriers + p;
          for (int k = 0; k < 3; ++k) {
            args.out.entry_pos[3 * index + k] = entry[k];
            args.out.velocity[3 * index + k] = 0.0f;
          }
          if (row == 0) {
            args.out.instance_id[p] = -1;
            args.out.class_id[p] = 0;
            args.out.bounce_order[p] = 1;
          }

          // Patch minus TX, in the anchor-relative frame (z: minus the TX height).
          double d[3];
          for (int k = 0; k < 3; ++k) d[k] = relative[k] - args.rows.tx_pos[3 * row + k];
          const double ground = hypot(d[0], d[1]);
          const double range = sqrt(ground * ground + d[2] * d[2]);
          const double delay_s = 2.0 * range / curf::kSpeedOfLight;
          const float* velocity = args.rows.tx_vel + 3 * row;
          const double speed = sqrt(static_cast<double>(velocity[0]) * velocity[0] +
                                    static_cast<double>(velocity[1]) * velocity[1] +
                                    static_cast<double>(velocity[2]) * velocity[2]);
          const double margin_s = 2.0 * args.span.step_s +
                                  (speed * args.span.motion_s + kSpanSlackM) / curf::kSpeedOfLight;
          const double upper_s =
              args.span.look_back ? args.span.upper_s - margin_s : args.span.upper_s + margin_s;
          c64 amplitude(0.0f, 0.0f);
          if (args.span.unbounded ||
              (delay_s >= args.span.lower_s - margin_s && delay_s <= upper_s)) {
            const double grazing = atan2(-d[2], ground);
            const double scale =
                sqrt(sigma0(args.tables[patch.region], grazing)) * region.spacing_m;
            const c128 speckle(static_cast<double>(statistic.real()),
                               static_cast<double>(statistic.imag()));
            c128 value = (gaussian_speckle ? scale * texture : scale) * speckle;
            if (region.motion_enabled) {
              const double2 g_value = motion[r * kThreads];
              const c128 g(g_value.x, g_value.y);
              if (gaussian_speckle)
                value = scale * texture * (region.dc_amplitude * speckle + region.ac_amplitude * g);
              else
                value *= c128(region.dc_amplitude + region.ac_amplitude * g.real(),
                              region.ac_amplitude * g.imag());
            }
            amplitude = c64(static_cast<float>(value.real()), static_cast<float>(value.imag()));
          }
          args.out.amplitude[index] = amplitude;
        }
        // The next chunk overwrites the row tables.
        __syncthreads();
      }
    }

    constexpr std::size_t kStorageAlignment = 256;

    std::size_t aligned(std::size_t bytes) noexcept {
      return (bytes + kStorageAlignment - 1) / kStorageAlignment * kStorageAlignment;
    }

    // Byte offsets of the five arrays in the field's storage, and the total.
    struct StorageLayout {
      std::size_t regions, tables, patches, statistic, texture, total;
    };

    StorageLayout storage_layout(std::size_t regions, std::size_t patches) noexcept {
      StorageLayout layout{};
      layout.regions = 0;
      layout.tables = aligned(regions * sizeof(ClutterField::DeviceRegion));
      layout.patches = layout.tables + aligned(regions * sizeof(ReflectivityTable));
      layout.statistic = layout.patches + aligned(patches * sizeof(PatchSetup));
      layout.texture = layout.statistic + aligned(patches * sizeof(c64));
      layout.total = layout.texture + aligned(patches * sizeof(float));
      return layout;
    }

    template <class T>
    T* carve(void* storage, std::size_t offset) noexcept {
      return reinterpret_cast<T*>(static_cast<unsigned char*>(storage) + offset);
    }
  }  // namespace

  std::size_t ClutterField::storage_bytes(std::size_t regions, std::size_t patches) noexcept {
    return storage_layout(regions, patches).total;
  }

  void ClutterField::reset() noexcept {
    regions_ = nullptr;
    tables_ = nullptr;
    patches_ = nullptr;
    statistic_ = nullptr;
    texture_ = nullptr;
    patch_count_ = 0;
    phasors_ = 0;
  }

  Status ClutterField::build(std::span<const RegionSetup> regions,
                             std::span<const PatchSetup> patches,
                             std::int32_t phasors,
                             void* storage,
                             std::size_t storage_size,
                             cudaStream_t stream) noexcept {
    reset();
    if (regions.empty() || phasors < 1)
      return failure(StatusCode::invalid_argument, "clutter field needs regions and phasors");
    const StorageLayout layout = storage_layout(regions.size(), patches.size());
    if (!storage || storage_size < layout.total ||
        reinterpret_cast<std::uintptr_t>(storage) % kStorageAlignment)
      return failure(StatusCode::invalid_argument,
                     "clutter field storage is absent, too small or misaligned");
    std::vector<DeviceRegion> device_regions;
    std::vector<ReflectivityTable> tables;
    try {
      device_regions.resize(regions.size());
      tables.resize(regions.size());
    } catch (...) {
      return failure(StatusCode::out_of_memory, "clutter region allocation failed");
    }
    for (std::size_t r = 0; r < regions.size(); ++r) {
      const RegionSetup& setup = regions[r];
      DeviceRegion& value = device_regions[r];
      value = {};
      value.spacing_m = setup.spacing_m;
      value.static_key = rng::make_key(setup.seed, kStaticNamespace, r);
      value.motion_key = rng::make_key(setup.seed, kMotionNamespace, r);
      value.family = static_cast<std::int32_t>(setup.distribution.family);
      value.shape = setup.distribution.shape;
      value.weibull_scale = setup.distribution.family == DistributionFamily::weibull
                                ? 1.0 / std::sqrt(std::tgamma(1.0 + 2.0 / setup.distribution.shape))
                                : 0.0;
      value.motion_enabled = setup.motion.enabled;
      value.dc_amplitude = setup.motion.dc_amplitude;
      value.ac_amplitude = setup.motion.ac_amplitude;
      value.beta_s_per_m = setup.motion.beta_s_per_m;
      tables[r] = setup.table;
    }

    DeviceRegion* const device_region_array = carve<DeviceRegion>(storage, layout.regions);
    ReflectivityTable* const table_array = carve<ReflectivityTable>(storage, layout.tables);
    PatchSetup* const patch_array = carve<PatchSetup>(storage, layout.patches);
    c64* const statistic_array = carve<c64>(storage, layout.statistic);
    float* const texture_array = carve<float>(storage, layout.texture);
    Status status = cuda_status(cudaMemcpyAsync(device_region_array,
                                                device_regions.data(),
                                                device_regions.size() * sizeof(DeviceRegion),
                                                cudaMemcpyHostToDevice,
                                                stream));
    if (is_ok(status))
      status = cuda_status(cudaMemcpyAsync(table_array,
                                           tables.data(),
                                           tables.size() * sizeof(ReflectivityTable),
                                           cudaMemcpyHostToDevice,
                                           stream));
    if (is_ok(status) && !patches.empty())
      status = cuda_status(cudaMemcpyAsync(patch_array,
                                           patches.data(),
                                           patches.size() * sizeof(PatchSetup),
                                           cudaMemcpyHostToDevice,
                                           stream));
    const std::int64_t count = static_cast<std::int64_t>(patches.size());
    if (is_ok(status) && count > 0) {
      const unsigned blocks = static_cast<unsigned>((count + kThreads - 1) / kThreads);
      statistic_kernel<<<blocks, kThreads, 0, stream>>>(device_region_array,
                                                        patch_array,
                                                        statistic_array,
                                                        texture_array,
                                                        count);
      status = cuda_status(cudaGetLastError());
    }
    // Warm the carrier kernel (loads its module) with a launch that has no patches.
    if (is_ok(status)) {
      ClutterCarriersKernelArgs warm{};
      clutter_carriers_kernel<<<1, 1, 0, stream>>>(warm);
      status = cuda_status(cudaGetLastError());
    }
    // Wait even after a failed launch, so no host vector is read after return.
    const Status completion = cuda_status(cudaStreamSynchronize(stream));
    if (is_ok(status)) status = completion;
    if (!is_ok(status)) return status;
    regions_ = device_region_array;
    tables_ = table_array;
    patches_ = patch_array;
    statistic_ = statistic_array;
    texture_ = texture_array;
    patch_count_ = count;
    phasors_ = phasors;
    return success();
  }

  Status ClutterField::launch_rows(const SourceRows& rows,
                                   const CarrierOutputs& out,
                                   const ReceiveSpan& span,
                                   cudaStream_t stream) const noexcept {
    if (rows.rows < 0) return failure(StatusCode::invalid_argument, "negative clutter row count");
    if (rows.rows == 0 || patch_count_ == 0) {
      // Still publish the anchor, as the point mechanism does for an empty partition.
      if (!out.anchor || !rows.anchor) return success();
      return cuda_status(cudaMemcpyAsync(out.anchor,
                                         rows.anchor,
                                         3 * sizeof(double),
                                         cudaMemcpyDeviceToDevice,
                                         stream));
    }
    ClutterCarriersKernelArgs args{};
    args.regions = regions_;
    args.tables = tables_;
    args.patches = patches_;
    args.statistic = statistic_;
    args.texture = texture_;
    args.count = patch_count_;
    args.phasors = phasors_;
    args.rows = rows;
    args.out = out;
    args.span = span;
    const std::int32_t chunks = (rows.rows + kRowChunk - 1) / kRowChunk;
    const dim3 grid(static_cast<unsigned>((patch_count_ + kThreads - 1) / kThreads),
                    static_cast<unsigned>(std::min<std::int32_t>(chunks, 65535)));
    clutter_carriers_kernel<<<grid, kThreads, 0, stream>>>(args);
    return cuda_status(cudaGetLastError());
  }

}  // namespace curf::land_clutter
