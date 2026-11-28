// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// wake.shared_physics.core.<check>: the shared sea-surface physics in
// src/common/include/curf/core/sea_surface/, evaluated on the host and in a device
// kernel, against the FP64 references of shared_physics_reference.hpp and closed forms:
//   eos            film_modulus_n_m, film_coverage, film_modulus_cap_n_m
//   damping        marangoni_damping_ratio, its limits on the device
//   permittivity   sea_water_permittivity (host), maxwell_garnett_permittivity,
//                  bubbly_water_permittivity, foam_permittivity
//   reflectivity   normal_reflectivity, spm_coefficient, bubble_bragg_factor,
//                  bubble_reflectivity_factor: values, the exact 1 at beta = 0, monotone in beta
//   khcc           khcc_wind and KhccSpectrum (clean and damped) against the reference
//   host_device    every function above, device against host
// One GPU (logical device 0), selected by the caller's CUDA_VISIBLE_DEVICES.

#include <cuda_runtime.h>

#include <cmath>
#include <complex>
#include <curf/core/types.hpp>
#include <curf/simulation/environment/sea_surface/effective_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>
#include <curf/simulation/environment/sea_surface/marangoni_damping.hpp>
#include <curf/simulation/environment/sea_surface/sea_reflectivity.hpp>
#include <curf/simulation/environment/sea_surface/sea_water_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/short_wave_spectrum.hpp>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "shared_physics_reference.hpp"
#include "test_support.hpp"

namespace {

  namespace ss = curf::sea_surface;
  namespace shared = wake_shared_physics;
  using curf::c128;
  using sea_clutter_test::CheckLog;

  // eos, damping, permittivity and reflectivity: FP64 closed forms of a few operations each; the
  // reference's arithmetic differs in order only, so 1e-13 relative (about 500 ulp) bounds them.
  // khcc: see khcc().
  constexpr double kClosedFormRelative = 1e-13;
  // host_device: the same function on the device and the host differs only through libm rounding.
  constexpr double kHostDeviceRelative = 1e-14;

  c128 to_c128(std::complex<double> value) { return {value.real(), value.imag()}; }
  std::complex<double> to_std(c128 value) { return {value.real(), value.imag()}; }

  bool cuda_ok(CheckLog& log, const std::string& what, cudaError_t error) {
    return error == cudaSuccess || log.is_true(what, false, cudaGetErrorString(error));
  }

  template <typename T>
  struct Device {
    T* data = nullptr;
    std::size_t count = 0;
    ~Device() {
      if (data != nullptr) cudaFree(data);
    }
    bool upload(CheckLog& log, const std::vector<T>& host) {
      count = host.size();
      return cuda_ok(log,
                     "allocate",
                     cudaMalloc(reinterpret_cast<void**>(&data),
                                sizeof(T) * std::max<std::size_t>(count, 1))) &&
             cuda_ok(log,
                     "upload",
                     cudaMemcpy(data, host.data(), sizeof(T) * count, cudaMemcpyHostToDevice));
    }
    bool allocate(CheckLog& log, std::size_t n) {
      count = n;
      return cuda_ok(
          log,
          "allocate",
          cudaMalloc(reinterpret_cast<void**>(&data), sizeof(T) * std::max<std::size_t>(n, 1)));
    }
    bool download(CheckLog& log, std::vector<T>& host) const {
      host.resize(count);
      return cuda_ok(log, "kernel", cudaDeviceSynchronize()) &&
             cuda_ok(log,
                     "download",
                     cudaMemcpy(host.data(), data, sizeof(T) * count, cudaMemcpyDeviceToHost));
    }
  };

  double relative(double measured, double expected) {
    if (measured == expected) return 0.0;
    return std::abs(measured - expected) /
           std::max(std::abs(expected), std::numeric_limits<double>::min());
  }
  double relative(std::complex<double> measured, std::complex<double> expected) {
    if (measured == expected) return 0.0;
    return std::abs(measured - expected) / std::abs(expected);
  }

  // ---- Device kernels: one per function family ----

  __global__ void eos_kernel(const double* gamma, int n, double* modulus, double* coverage) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    modulus[i] = ss::film_modulus_n_m(gamma[i]);
    coverage[i] = ss::film_coverage(modulus[i]);
  }

  __global__ void damping_kernel(const double* k, const double* modulus, int n, double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ss::marangoni_damping_ratio(k[i], modulus[i]);
  }

  // Per (water, fraction): MG(water, 1, beta), bubbly, foam, |R(0)|^2 of the bubbly water, the
  // Bragg factor (HH, VV) and the reflectivity factor at the incidence.
  struct MixInput {
    c128 water;
    double fraction;
    double incidence_rad;
  };
  struct MixOutput {
    c128 maxwell_garnett;
    c128 bubbly;
    c128 foam;
    double reflectivity;
    double coefficient_hh;
    double coefficient_vv;
    double bragg_hh;
    double bragg_vv;
    double reflectivity_factor;
  };

  __host__ __device__ MixOutput mix(const MixInput& in) {
    MixOutput out;
    out.maxwell_garnett = ss::maxwell_garnett_permittivity(in.water, c128{1.0, 0.0}, in.fraction);
    out.bubbly = ss::bubbly_water_permittivity(in.water, in.fraction);
    out.foam = ss::foam_permittivity(in.water, in.fraction);
    out.reflectivity = ss::normal_reflectivity(out.bubbly);
    out.coefficient_hh = ss::spm_coefficient(in.incidence_rad, out.bubbly, false);
    out.coefficient_vv = ss::spm_coefficient(in.incidence_rad, out.bubbly, true);
    out.bragg_hh = ss::bubble_bragg_factor(in.incidence_rad, in.water, in.fraction, false);
    out.bragg_vv = ss::bubble_bragg_factor(in.incidence_rad, in.water, in.fraction, true);
    out.reflectivity_factor = ss::bubble_reflectivity_factor(in.water, in.fraction);
    return out;
  }

  __global__ void mix_kernel(const MixInput* in, int n, MixOutput* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = mix(in[i]);
  }

  struct SpectrumInput {
    double wind_speed_mps;
    double modulus_n_m;
    double k_rad_m;
    double phi_rad;
    int wind_index;  // into the per-wind breaking-source tables (the clean wind's J)
  };
  struct SpectrumOutput {
    double friction_mps;
    double roughness_m;
    double growth;
    double saturation;
  };

  __host__ __device__ SpectrumOutput spectrum_at(const SpectrumInput& in,
                                                 ss::KhccTransitionTable table,
                                                 const ss::KhccBreakingSourceTable* sources) {
    const ss::KhccWind wind = ss::khcc_wind(in.wind_speed_mps);
    const ss::KhccSpectrum spectrum{wind, table, in.modulus_n_m, sources[in.wind_index]};
    return {wind.friction_mps,
            wind.roughness_m,
            spectrum.growth(in.k_rad_m),
            spectrum.saturation(in.k_rad_m, in.phi_rad)};
  }

  __global__ void spectrum_kernel(const SpectrumInput* in,
                                  int n,
                                  ss::KhccTransitionTable table,
                                  const ss::KhccBreakingSourceTable* sources,
                                  SpectrumOutput* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = spectrum_at(in[i], table, sources);
  }

  int launch_blocks(int n) { return (n + 127) / 128; }

  // ---- Checks ----

  int eos(bool device_only) {
    CheckLog log(device_only ? "wake.shared_physics.core.host_device(eos)"
                             : "wake.shared_physics.core.eos");
    std::vector<double> gamma =
        {0.0, -1e-9, 1e-12, 1e-8, 1e-7, 1e-6, 4.15e-6, 8.0e-6, 8.22e-6, 8.3027e-6, 2e-5};
    Device<double> d_gamma, d_modulus, d_coverage;
    if (!d_gamma.upload(log, gamma) || !d_modulus.allocate(log, gamma.size()) ||
        !d_coverage.allocate(log, gamma.size()))
      return log.finish();
    eos_kernel<<<1, 128>>>(d_gamma.data,
                           static_cast<int>(gamma.size()),
                           d_modulus.data,
                           d_coverage.data);
    std::vector<double> modulus, coverage;
    if (!d_modulus.download(log, modulus) || !d_coverage.download(log, coverage))
      return log.finish();
    double worst_reference = 0.0, worst_device = 0.0, worst_inverse = 0.0;
    for (std::size_t i = 0; i < gamma.size(); ++i) {
      const double host = ss::film_modulus_n_m(gamma[i]);
      const double expected = shared::film_modulus(std::max(gamma[i], 0.0));
      worst_reference =
          std::max(worst_reference, expected == 0.0 ? std::abs(host) : relative(host, expected));
      worst_device =
          std::max(worst_device, host == 0.0 ? std::abs(modulus[i]) : relative(modulus[i], host));
      const double x = std::min(std::max(gamma[i], 0.0) / shared::kGammaInf, shared::kCoverageCap);
      worst_inverse = std::max(worst_inverse, std::abs(ss::film_coverage(host) - x));
    }
    if (!device_only) {
      log.at_most("film_modulus_n_m against the Langmuir reference (relative)",
                  worst_reference,
                  kClosedFormRelative);
      log.at_most("film_coverage inverts the isotherm below the cap (absolute x)",
                  worst_inverse,
                  1e-14);
      log.near_rel("film_modulus_cap_n_m = E(x = 0.99)",
                   ss::film_modulus_cap_n_m(),
                   shared::kModulusCap,
                   kClosedFormRelative);
      log.is_true("film_modulus_n_m(NaN) is NaN", std::isnan(ss::film_modulus_n_m(std::nan(""))));
      log.is_true("film_modulus_n_m(0) is +0", ss::film_modulus_n_m(0.0) == 0.0);
    }
    log.at_most("film_modulus_n_m device against host", worst_device, kHostDeviceRelative);
    return log.finish();
  }

  int damping(bool device_only) {
    CheckLog log(device_only ? "wake.shared_physics.core.host_device(damping)"
                             : "wake.shared_physics.core.damping");
    std::vector<double> k, modulus;
    for (int i = 0; i <= 60; ++i) {
      for (int e = 0; e <= 40; ++e) {
        k.push_back(std::pow(10.0, 3.3 * i / 60.0));
        modulus.push_back(e == 0 ? 0.0 : std::pow(10.0, -12.0 + 24.0 * (e - 1) / 39.0));
      }
    }
    // The resonance and the cap at the stored Bragg wavenumbers.
    for (const shared::DampingPeakRow& row : shared::kStoredDampingPeaks) {
      k.push_back(row.k_bragg);
      modulus.push_back(shared::resonance_modulus(row.k_bragg));
      k.push_back(row.k_bragg);
      modulus.push_back(shared::kModulusCap);
    }
    const int n = static_cast<int>(k.size());
    Device<double> d_k, d_modulus, d_out;
    if (!d_k.upload(log, k) || !d_modulus.upload(log, modulus) || !d_out.allocate(log, k.size()))
      return log.finish();
    damping_kernel<<<launch_blocks(n), 128>>>(d_k.data, d_modulus.data, n, d_out.data);
    std::vector<double> device;
    if (!d_out.download(log, device)) return log.finish();
    double worst_reference = 0.0, worst_device = 0.0, worst_low = 0.0, worst_high = 0.0,
           smallest = 2.0;
    bool exact_one = true;
    for (int i = 0; i < n; ++i) {
      const double host = ss::marangoni_damping_ratio(k[i], modulus[i]);
      worst_reference =
          std::max(worst_reference, relative(host, shared::damping_ratio(k[i], modulus[i])));
      worst_device = std::max(worst_device, relative(device[i], host));
      if (modulus[i] == 0.0) exact_one = exact_one && host == 1.0 && device[i] == 1.0;
      if (modulus[i] > 0.0 && modulus[i] < 1.1e-12)
        worst_low = std::max(worst_low, std::abs(device[i] - 1.0));
      if (modulus[i] > 0.9e12)
        worst_high =
            std::max(worst_high, std::abs(device[i] / shared::inextensible_ratio(k[i]) - 1.0));
      smallest = std::min(smallest, device[i]);
    }
    if (!device_only) {
      log.at_most("marangoni_damping_ratio against the FP64 reference (relative)",
                  worst_reference,
                  kClosedFormRelative);
      log.is_true("y(E = 0) = 1 exactly, host and device", exact_one);
      log.at_most("|y(1e-12) - 1| on the device", worst_low, 1e-6);
      log.at_most("|y(1e12) / y_inext - 1| on the device", worst_high, 1e-6);
      log.at_least("y >= 1 on the device grid", smallest, 1.0);
      double worst_resonance = 0.0;
      for (const shared::DampingPeakRow& row : shared::kStoredDampingPeaks) {
        const double y =
            ss::marangoni_damping_ratio(row.k_bragg, shared::resonance_modulus(row.k_bragg));
        worst_resonance =
            std::max(worst_resonance,
                     std::abs(y / (2.0 * shared::inextensible_ratio(row.k_bragg)) - 1.0));
      }
      log.at_most("resonance identity: y = 2 y_inext at X = 1", worst_resonance, 1e-12);
    }
    log.at_most("marangoni_damping_ratio device against host", worst_device, kHostDeviceRelative);
    return log.finish();
  }

  std::vector<MixInput> mix_inputs() {
    std::vector<MixInput> inputs;
    const double fractions[] =
        {0.0, 1e-7, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 0.5, 0.64, 0.8, 0.95, 0.99};
    for (const double hz : {shared::kXBandHz, shared::kCBandHz, 1.3e9, 35.75e9}) {
      const c128 water = to_c128(shared::sea_water_permittivity(hz));
      for (const double fraction : fractions) {
        for (const double degrees : {0.0, 15.0, 20.0, 30.0, 45.0, 60.0, 65.0, 80.0}) {
          inputs.push_back({water, fraction, degrees * shared::kPi / 180.0});
        }
      }
    }
    return inputs;
  }

  int permittivity() {
    CheckLog log("wake.shared_physics.core.permittivity");
    double worst_water = 0.0;
    for (const double hz :
         {shared::kXBandHz, shared::kCBandHz, 1.3e9, 3.0e9, 9.6e9, 10.0e9, 35.75e9}) {
      for (const double t : {-2.0, 15.0, 29.0}) {
        for (const double s : {0.0, 35.0, 40.0}) {
          worst_water = std::max(worst_water,
                                 relative(ss::sea_water_permittivity(hz, t, s),
                                          shared::sea_water_permittivity(hz, t, s)));
        }
      }
    }
    log.at_most("sea_water_permittivity against the Meissner-Wentz port (relative)",
                worst_water,
                kClosedFormRelative);
    log.is_true("the default sea water is 15 C, 35 psu",
                ss::kSeaTemperature_c == 15.0 && ss::kSeaSalinity_psu == 35.0);
    double worst_mg = 0.0, worst_bubbly = 0.0, worst_foam = 0.0;
    bool exact_zero = true;
    for (const MixInput& in : mix_inputs()) {
      const MixOutput out = mix(in);
      const std::complex<double> water = to_std(in.water);
      worst_mg = std::max(
          worst_mg,
          relative(to_std(out.maxwell_garnett), shared::maxwell_garnett(water, 1.0, in.fraction)));
      worst_bubbly =
          std::max(worst_bubbly,
                   relative(to_std(out.bubbly), shared::bubbly_water(water, in.fraction)));
      worst_foam =
          std::max(worst_foam, relative(to_std(out.foam), shared::foam(water, in.fraction)));
      if (in.fraction == 0.0) exact_zero = exact_zero && out.bubbly == in.water;
    }
    log.at_most("maxwell_garnett_permittivity against the reference (relative)",
                worst_mg,
                kClosedFormRelative);
    log.at_most("bubbly_water_permittivity against MG(eps_MW, 1, beta)",
                worst_bubbly,
                kClosedFormRelative);
    log.at_most("foam_permittivity against MG(1, eps_MW, 1 - beta_foam)",
                worst_foam,
                kClosedFormRelative);
    log.is_true("bubbly_water_permittivity(water, 0) returns water bitwise", exact_zero);
    log.is_true("kBubbleVoidFractionMax = 0.64", ss::kBubbleVoidFractionMax == shared::kBetaMax);
    return log.finish();
  }

  int reflectivity(bool device_only) {
    CheckLog log(device_only ? "wake.shared_physics.core.host_device(reflectivity)"
                             : "wake.shared_physics.core.reflectivity");
    const std::vector<MixInput> inputs = mix_inputs();
    const int n = static_cast<int>(inputs.size());
    Device<MixInput> d_in;
    Device<MixOutput> d_out;
    if (!d_in.upload(log, inputs) || !d_out.allocate(log, inputs.size())) return log.finish();
    mix_kernel<<<launch_blocks(n), 128>>>(d_in.data, n, d_out.data);
    std::vector<MixOutput> device;
    if (!d_out.download(log, device)) return log.finish();
    double worst_reference = 0.0, worst_device = 0.0;
    bool exact_one = true;
    for (int i = 0; i < n; ++i) {
      const MixInput& in = inputs[i];
      const MixOutput host = mix(in);
      const std::complex<double> water = to_std(in.water);
      const std::complex<double> bubbly = shared::bubbly_water(water, in.fraction);
      const double expected[] = {
          shared::normal_reflectivity(bubbly),
          std::norm(shared::spm_g(in.incidence_rad, bubbly, false)),
          std::norm(shared::spm_g(in.incidence_rad, bubbly, true)),
          shared::bubble_bragg_factor(in.incidence_rad, water, in.fraction, false),
          shared::bubble_bragg_factor(in.incidence_rad, water, in.fraction, true),
          shared::bubble_reflectivity_factor(water, in.fraction)};
      const double measured[] = {host.reflectivity,
                                 host.coefficient_hh,
                                 host.coefficient_vv,
                                 host.bragg_hh,
                                 host.bragg_vv,
                                 host.reflectivity_factor};
      const double on_device[] = {device[i].reflectivity,
                                  device[i].coefficient_hh,
                                  device[i].coefficient_vv,
                                  device[i].bragg_hh,
                                  device[i].bragg_vv,
                                  device[i].reflectivity_factor};
      for (int j = 0; j < 6; ++j) {
        // The bubble factors are only defined up to beta_max; they are checked there.
        if (j >= 3 && in.fraction > shared::kBetaMax) continue;
        worst_reference = std::max(worst_reference, relative(measured[j], expected[j]));
        worst_device = std::max(worst_device, relative(on_device[j], measured[j]));
      }
      if (in.fraction == 0.0) {
        exact_one = exact_one && host.bragg_hh == 1.0 && host.bragg_vv == 1.0 &&
                    host.reflectivity_factor == 1.0 && device[i].bragg_hh == 1.0 &&
                    device[i].bragg_vv == 1.0 && device[i].reflectivity_factor == 1.0;
      }
    }
    if (!device_only) {
      log.at_most(
          "reflectivity, SPM coefficients and bubble factors against the wake study port "
          "(relative)",
          worst_reference,
          kClosedFormRelative);
      log.is_true("bubble factors: every factor is exactly 1 at beta = 0 (host and device)",
                  exact_one);
      // Non-increasing in beta on 300 log nodes (a hard requirement; bubbles_study's grid).
      bool monotone = true;
      for (const double hz : {shared::kXBandHz, shared::kCBandHz}) {
        const c128 water = to_c128(shared::sea_water_permittivity(hz));
        for (const double degrees : {15.0, 20.0, 30.0, 45.0, 60.0, 65.0}) {
          const double theta = degrees * shared::kPi / 180.0;
          double previous[3] = {1.0, 1.0, 1.0};
          for (int b = 0; b < 300; ++b) {
            const double beta =
                std::pow(10.0, -7.0 + (std::log10(shared::kBetaMax) + 7.0) * b / 299.0);
            const double value[3] = {ss::bubble_bragg_factor(theta, water, beta, false),
                                     ss::bubble_bragg_factor(theta, water, beta, true),
                                     ss::bubble_reflectivity_factor(water, beta)};
            for (int j = 0; j < 3; ++j) {
              monotone = monotone && value[j] <= previous[j] + 1e-15;
              previous[j] = value[j];
            }
          }
        }
      }
      log.is_true("bubble factors: non-increasing in beta (X, C; HH, VV; 15-65 deg)", monotone);
    }
    log.at_most("reflectivity and bubble factors device against host",
                worst_device,
                kHostDeviceRelative);
    return log.finish();
  }

  // khcc. The core table is the sea-clutter build's (16384 Hermite panels, under 1e-9 of f); the
  // reference integrates f to about 1e-15. ln B moves by at most 0.8 |ln(b/2) - ln C_beta bar|
  // 1e-9, about 1e-8, so 1e-7 leaves a 10x margin; the absolute 1e-12 covers B near a growth root,
  // where B ~ beta^(1/n) amplifies rounding of beta.
  constexpr double kSpectrumRelative = 1e-7;
  constexpr double kSpectrumAbsolute = 1e-12;
  constexpr double kSpectrumHostDeviceRelative = 1e-12;
  constexpr double kSpectrumHostDeviceAbsolute = 1e-15;

  const std::vector<double> kSpectrumWinds = {2.5, 3.0, 5.0, 7.0, 10.0, 15.0};

  std::vector<SpectrumInput> spectrum_inputs() {
    std::vector<SpectrumInput> inputs;
    for (std::size_t w = 0; w < kSpectrumWinds.size(); ++w) {
      for (const double modulus : {0.0, 1e-5, 1e-3, 1e-2, 0.035, 0.1, 1.0, 1.9693}) {
        for (int i = 0; i <= 60; ++i) {
          const double k = std::pow(10.0, -0.5 + 4.0 * i / 60.0);  // 0.3 to 3000 rad/m
          for (const double phi : {0.0, 0.6, 1.9, shared::kPi})
            inputs.push_back({kSpectrumWinds[w], modulus, k, phi, static_cast<int>(w)});
        }
      }
    }
    return inputs;
  }

  int khcc(bool device_only) {
    CheckLog log(device_only ? "wake.shared_physics.core.host_device(khcc)"
                             : "wake.shared_physics.core.khcc");
    std::vector<double> cumulative(ss::kKhccTransitionPanels + 1),
        density(ss::kKhccTransitionPanels + 1);
    ss::build_khcc_transition_table(cumulative.data(), density.data());
    Device<double> d_cumulative, d_density;
    if (!d_cumulative.upload(log, cumulative) || !d_density.upload(log, density))
      return log.finish();
    const ss::KhccTransitionTable host_table{cumulative.data(), density.data()};
    const ss::KhccTransitionTable device_table{d_cumulative.data, d_density.data};
    // Each wind's breaking source J by the core host builder, on the host and the device.
    std::vector<std::vector<double>> host_sources(kSpectrumWinds.size(),
                                                  std::vector<double>(ss::kKhccSourceNodeCount));
    std::vector<Device<double>> device_sources(kSpectrumWinds.size());
    std::vector<ss::KhccBreakingSourceTable> host_tables, device_tables;
    for (std::size_t w = 0; w < kSpectrumWinds.size(); ++w) {
      ss::build_khcc_breaking_source_table(ss::khcc_wind(kSpectrumWinds[w]),
                                           host_table,
                                           host_sources[w].data());
      if (!device_sources[w].upload(log, host_sources[w])) return log.finish();
      host_tables.push_back({host_sources[w].data()});
      device_tables.push_back({device_sources[w].data});
    }
    Device<ss::KhccBreakingSourceTable> d_tables;
    if (!d_tables.upload(log, device_tables)) return log.finish();
    if (!device_only) {
      // J against the reference's J at the shared source-grid nodes (same grid, angles and
      // trapezoid): the transition tables differ by <= 1e-9 in f, so ln B by about 1e-8 and
      // (B/alpha)^(n+1) by about 6e-8; 1e-6 relative, floor 1e-12 of J(k_wb) where J ~ 0.
      double worst_source = 0.0;
      for (std::size_t w = 0; w < kSpectrumWinds.size(); ++w) {
        const auto reference = shared::scr::shared_spectrum(kSpectrumWinds[w]);
        const double total = host_sources[w].back();
        for (int node = 0; node < ss::kKhccSourceNodeCount; ++node) {
          const double expected =
              reference->source_integral(ss::khcc_source_node_wavenumber_rad_m(node));
          worst_source = std::max(worst_source,
                                  std::abs(host_sources[w][node] - expected) -
                                      1e-6 * std::abs(expected) - 1e-12 * total);
        }
      }
      log.at_most(
          "the core host J against the reference J at every source node (beyond 1e-6 rel + 1e-12 "
          "J(k_wb))",
          worst_source,
          0.0);
    }
    const std::vector<SpectrumInput> inputs = spectrum_inputs();
    const int n = static_cast<int>(inputs.size());
    Device<SpectrumInput> d_in;
    Device<SpectrumOutput> d_out;
    if (!d_in.upload(log, inputs) || !d_out.allocate(log, inputs.size())) return log.finish();
    spectrum_kernel<<<launch_blocks(n), 128>>>(d_in.data,
                                               n,
                                               device_table,
                                               d_tables.data,
                                               d_out.data);
    std::vector<SpectrumOutput> device;
    if (!d_out.download(log, device)) return log.finish();

    double worst_wind = 0.0, worst_growth = 0.0, worst_saturation = 0.0, worst_device = 0.0;
    bool clean_branch = true;
    std::string where;
    std::map<std::pair<double, double>, std::unique_ptr<shared::DampedSpectrum>> references;
    for (int i = 0; i < n; ++i) {
      const SpectrumInput& in = inputs[i];
      const SpectrumOutput host = spectrum_at(in, host_table, host_tables.data());
      std::unique_ptr<shared::DampedSpectrum>& cached =
          references[{in.wind_speed_mps, in.modulus_n_m}];
      if (!cached)
        cached = std::make_unique<shared::DampedSpectrum>(in.wind_speed_mps, in.modulus_n_m);
      const shared::DampedSpectrum& reference = *cached;
      worst_wind = std::max({worst_wind,
                             relative(host.friction_mps, reference.wind().friction_mps),
                             relative(host.roughness_m, reference.wind().roughness_m)});
      const double growth = reference.effective_growth(in.k_rad_m, 0.0);
      worst_growth = std::max(worst_growth,
                              std::abs(host.growth - growth) /
                                  (std::abs(growth) + 4.0 * shared::kWaterViscosity * in.k_rad_m *
                                                          in.k_rad_m / shared::omega(in.k_rad_m)));
      const double b = reference.saturation(in.k_rad_m, in.phi_rad);
      const double excess = std::abs(host.saturation - b) - kSpectrumAbsolute;
      const double error =
          excess <= 0.0 ? 0.0 : excess / std::max(b, std::numeric_limits<double>::min());
      if (error > worst_saturation) {
        worst_saturation = error;
        where = "U10 " + std::to_string(in.wind_speed_mps) + " E " +
                std::to_string(in.modulus_n_m) + " k " + std::to_string(in.k_rad_m) + " phi " +
                std::to_string(in.phi_rad);
      }
      const double device_excess =
          std::abs(device[i].saturation - host.saturation) - kSpectrumHostDeviceAbsolute;
      worst_device =
          std::max(worst_device, device_excess <= 0.0 ? 0.0 : device_excess / host.saturation);
      if (in.modulus_n_m == 0.0) {
        // E = 0 takes the clean expression: the viscous term is not multiplied by a ratio.
        const ss::KhccSpectrum damped{ss::khcc_wind(in.wind_speed_mps),
                                      host_table,
                                      0.0,
                                      host_tables[in.wind_index]};
        clean_branch = clean_branch && damped.growth(in.k_rad_m) == host.growth;
      }
    }
    if (!device_only) {
      log.at_most("khcc_wind u* and z0 against the reference (relative)", worst_wind, 1e-13);
      log.at_most(
          "growth beta_nu along the wind against the damped reference (relative to |W| + |V y|)",
          worst_growth,
          1e-12);
      log.at_most(
          "saturation B_K against the damped reference (relative beyond 1e-12 absolute; worst at " +
              where + ")",
          worst_saturation,
          kSpectrumRelative);
      log.is_true("E = 0 growth is the clean growth bitwise", clean_branch);
    }
    log.at_most("saturation device against host (relative beyond 1e-15 absolute)",
                worst_device,
                kSpectrumHostDeviceRelative);
    return log.finish();
  }

  int host_device() {
    const int results[] = {eos(true), damping(true), reflectivity(true), khcc(true)};
    int failed = 0;
    for (const int result : results) failed |= result;
    std::cout << "wake.shared_physics.core.host_device" << (failed ? ": FAILED" : ": passed")
              << '\n';
    return failed;
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: curf_wake_shared_physics_core_test <check>\n";
    return 2;
  }
  const std::string check = argv[1];
  if (check == "eos") return eos(false);
  if (check == "damping") return damping(false);
  if (check == "permittivity") return permittivity();
  if (check == "reflectivity") return reflectivity(false);
  if (check == "khcc") return khcc(false);
  if (check == "host_device") return host_device();
  std::cerr << "unknown check " << check << '\n';
  return 2;
}
