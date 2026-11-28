// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Device checks: the reflectivity tables uploaded with DeviceReflectivityTables and
// evaluated by sigma0() in a kernel, and billingsley_ac_velocity() on the device, against
// the FP64 reference (reference.hpp) and the host evaluation.

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdio>
#include <curf/core/rng.hpp>
#include <curf/simulation/land/internal_motion.hpp>
#include <curf/simulation/land/reflectivity.hpp>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "device_tables.hpp"
#include "reference.hpp"

namespace lc = curf::land_clutter;
using namespace land_clutter_test;

namespace {

  __global__ void evaluate_sigma0(const lc::ReflectivityTable* tables,
                                  const double* grazing_rad,
                                  int points,
                                  int table_count,
                                  double* out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= points * table_count) return;
    const int table = index / points;
    out[index] = lc::sigma0(tables[table], grazing_rad[index % points]);
  }

  __global__ void evaluate_velocity(const double* betas,
                                    const double* uniforms,
                                    int points,
                                    int beta_count,
                                    double* out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= points * beta_count) return;
    out[index] = lc::billingsley_ac_velocity(betas[index / points], uniforms[index % points]);
  }

  bool cuda_ok(cudaError_t error, const char* what) {
    if (error == cudaSuccess) return true;
    std::printf("FAIL %s: %s\n", what, cudaGetErrorString(error));
    return false;
  }

  template <class T>
  struct DeviceArray {
    T* data = nullptr;
    explicit DeviceArray(const std::vector<T>& host) {
      cuda_ok(cudaMalloc(&data, host.size() * sizeof(T)), "cudaMalloc");
      cuda_ok(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
              "copy");
    }
    explicit DeviceArray(std::size_t count) {
      cuda_ok(cudaMalloc(&data, count * sizeof(T)), "cudaMalloc");
    }
    ~DeviceArray() { cudaFree(data); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    std::vector<T> read(std::size_t count) const {
      std::vector<T> host(count);
      cuda_ok(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "readback");
      return host;
    }
  };

  // One table per check entry, with the reference sigma0 at a grazing angle in degrees.
  struct Case {
    std::string name;
    lc::ReflectivityTable table;
    std::function<double(double)> reference;
  };

  std::vector<Case> all_cases(CheckLog& log) {
    std::vector<Case> cases;
    const auto& presets = reference_presets();
    for (int p = 0; p < lc::kTerrainPresetCount; ++p) {
      for (int b = 0; b < lc::kBandCount; ++b) {
        lc::ReflectivitySpec spec;
        spec.kind = lc::ReflectivitySpec::Kind::preset;
        spec.preset = static_cast<lc::TerrainPreset>(p);
        Case c{std::string(presets[p].name) + "/" + std::to_string(b), {}, {}};
        log.expect(curf::is_ok(lc::build_reflectivity_table(spec, kNominalHz[b], c.table)), c.name);
        c.reference = [&presets, p, b](double degrees) {
          return reference_preset_sigma0(presets[p], b, degrees);
        };
        cases.push_back(std::move(c));
      }
    }
    lc::ReflectivitySpec gamma;
    gamma.kind = lc::ReflectivitySpec::Kind::gamma;
    gamma.gamma_db = -12.0;
    Case gamma_case{"gamma -12 dB", {}, [](double degrees) {
                      return std::pow(10.0, -1.2) * sin_deg(degrees);
                    }};
    log.expect(curf::is_ok(lc::build_reflectivity_table(gamma, 1.0e9, gamma_case.table)), "gamma");
    cases.push_back(std::move(gamma_case));

    // 64 nodes on [0, 90], unevenly spaced, with a rough dB profile.
    lc::ReflectivitySpec user;
    user.kind = lc::ReflectivitySpec::Kind::table;
    std::vector<std::pair<double, double>> nodes;
    for (int i = 0; i < lc::kMaxReflectivityAnchors; ++i) {
      const double s = i / 63.0;
      const double degrees = 90.0 * s * s;
      const double db = -45.0 + 30.0 * s + 3.0 * std::sin(7.0 * i);
      user.grazing_deg.push_back(degrees);
      user.sigma0_db.push_back(db);
      nodes.emplace_back(degrees, db);
    }
    Case user_case{"user 64 nodes", {}, [nodes](double degrees) {
                     return std::pow(10.0, 0.1 * interpolate_db(nodes, degrees));
                   }};
    log.expect(curf::is_ok(lc::build_reflectivity_table(user, 1.0e9, user_case.table)),
               "user table");
    cases.push_back(std::move(user_case));
    return cases;
  }

  int device_reflectivity() {
    CheckLog log;
    const std::vector<Case> cases = all_cases(log);
    std::vector<lc::ReflectivityTable> tables;
    for (const Case& c : cases) tables.push_back(c.table);
    constexpr int points = 10001;
    std::vector<double> degrees(points);
    std::vector<double> radians(points);
    for (int i = 0; i < points; ++i) {
      degrees[i] = 90.0 * i / (points - 1);
      radians[i] = lc::radians_from_degrees(degrees[i]);
    }
    cudaStream_t stream = nullptr;
    if (!cuda_ok(cudaStreamCreate(&stream), "stream")) return 1;
    lc::DeviceReflectivityTables device;
    log.expect(curf::is_ok(device.upload(tables, stream)), "upload");
    log.expect(device.size() == tables.size(), "uploaded size");
    const int table_count = static_cast<int>(tables.size());
    DeviceArray<double> grazing(radians);
    DeviceArray<double> out(static_cast<std::size_t>(points) * table_count);
    const int total = points * table_count;
    evaluate_sigma0<<<(total + 255) / 256, 256, 0, stream>>>(device.data(),
                                                             grazing.data,
                                                             points,
                                                             table_count,
                                                             out.data);
    if (!cuda_ok(cudaGetLastError(), "launch") || !cuda_ok(cudaStreamSynchronize(stream), "sync"))
      return 1;
    const std::vector<double> values = out.read(total);
    double to_reference = 0.0;
    double to_host = 0.0;
    for (int t = 0; t < table_count; ++t) {
      for (int i = 0; i < points; ++i) {
        const double measured = values[static_cast<std::size_t>(t) * points + i];
        to_reference =
            std::fmax(to_reference, relative_error(measured, cases[t].reference(degrees[i])));
        to_host = std::fmax(to_host, relative_error(measured, lc::sigma0(tables[t], radians[i])));
      }
    }
    std::printf("%d tables x %d grazing angles\n", table_count, points);
    log.bound("device sigma0 vs FP64 reference, relative", to_reference, 1e-13);
    log.bound("device sigma0 vs host sigma0, relative", to_host, 1e-13);
    cudaStreamDestroy(stream);
    return log.result();
  }

  int device_ac_velocity() {
    CheckLog log;
    const std::vector<double> betas{4.35, 6.74, 23.0};
    std::vector<double> uniforms;
    for (int k = 1; k <= 999; ++k) uniforms.push_back(k / 1000.0);
    const int points = static_cast<int>(uniforms.size());
    const int total = points * static_cast<int>(betas.size());
    DeviceArray<double> beta_device(betas);
    DeviceArray<double> uniform_device(uniforms);
    DeviceArray<double> out(total);
    cudaStream_t stream = nullptr;
    if (!cuda_ok(cudaStreamCreate(&stream), "stream")) return 1;
    evaluate_velocity<<<(total + 255) / 256, 256, 0, stream>>>(beta_device.data,
                                                               uniform_device.data,
                                                               points,
                                                               static_cast<int>(betas.size()),
                                                               out.data);
    const bool ran =
        cuda_ok(cudaGetLastError(), "launch") && cuda_ok(cudaStreamSynchronize(stream), "sync");
    cudaStreamDestroy(stream);
    if (!ran) return 1;
    const std::vector<double> values = out.read(total);
    double relative = 0.0;
    double absolute = 0.0;
    for (std::size_t b = 0; b < betas.size(); ++b) {
      for (int i = 0; i < points; ++i) {
        const double expected = reference_ac_velocity(betas[b], uniforms[i]);
        const double measured = values[b * points + i];
        if (std::fabs(expected) < 1e-3)
          absolute = std::fmax(absolute, std::fabs(measured - expected));
        else
          relative = std::fmax(relative, relative_error(measured, expected));
      }
    }
    log.bound("device velocity vs FP64 reference, relative", relative, 1e-13);
    log.bound("device velocity near v = 0, abs", absolute, 1e-15);
    return log.result();
  }

  int device_upload_refusals() {
    CheckLog log;
    cudaStream_t stream = nullptr;
    if (!cuda_ok(cudaStreamCreate(&stream), "stream")) return 1;
    lc::DeviceReflectivityTables device;
    log.expect(device.upload({}, stream).code == curf::StatusCode::invalid_argument,
               "empty upload refused");
    lc::ReflectivitySpec spec;
    spec.kind = lc::ReflectivitySpec::Kind::gamma;
    std::vector<lc::ReflectivityTable> tables(2);
    spec.gamma_db = -10.0;
    log.expect(curf::is_ok(lc::build_reflectivity_table(spec, 1.0e9, tables[0])), "build");
    tables[1] = tables[0];
    log.expect(curf::is_ok(device.upload(tables, stream)) && device.size() == 2, "first upload");
    spec.gamma_db = -20.0;
    std::vector<lc::ReflectivityTable> replacement(1);
    log.expect(curf::is_ok(lc::build_reflectivity_table(spec, 1.0e9, replacement[0])), "build");
    log.expect(curf::is_ok(device.upload(replacement, stream)) && device.size() == 1, "re-upload");
    const std::vector<double> grazing{lc::radians_from_degrees(30.0)};
    DeviceArray<double> grazing_device(grazing);
    DeviceArray<double> out(1);
    evaluate_sigma0<<<1, 32, 0, stream>>>(device.data(), grazing_device.data, 1, 1, out.data);
    if (!cuda_ok(cudaGetLastError(), "launch") || !cuda_ok(cudaStreamSynchronize(stream), "sync"))
      return 1;
    log.bound("re-uploaded table evaluates gamma -20 dB at 30 deg, relative",
              relative_error(out.read(1)[0], 0.01 * 0.5),
              1e-13);
    cudaStreamDestroy(stream);
    return log.result();
  }

  // On the device: a NaN grazing angle gives NaN and negative angles clamp to 0; the
  // velocity guard returns 0 for beta <= 0 or NaN, and the open-uniform extremes stay finite.
  int device_nan_and_guards() {
    CheckLog log;
    std::vector<Case> cases = all_cases(log);
    std::vector<lc::ReflectivityTable> tables;
    for (const Case& c : cases) tables.push_back(c.table);
    cudaStream_t stream = nullptr;
    if (!cuda_ok(cudaStreamCreate(&stream), "stream")) return 1;
    lc::DeviceReflectivityTables device;
    log.expect(curf::is_ok(device.upload(tables, stream)), "upload");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> grazing{nan, -0.1, -inf, 0.0};
    const int points = static_cast<int>(grazing.size());
    const int table_count = static_cast<int>(tables.size());
    const int total = points * table_count;
    DeviceArray<double> grazing_device(grazing);
    DeviceArray<double> sigma(total);
    evaluate_sigma0<<<(total + 255) / 256, 256, 0, stream>>>(device.data(),
                                                             grazing_device.data,
                                                             points,
                                                             table_count,
                                                             sigma.data);

    const std::vector<double> betas{0.0, -1.0, nan, 4.35, 23.0};
    const std::vector<double> uniforms{curf::rng::open_uniform_from_word(0u),
                                       0.3,
                                       0.7,
                                       curf::rng::open_uniform_from_word(0xffffffffu)};
    const int velocity_points = static_cast<int>(uniforms.size());
    const int velocity_total = velocity_points * static_cast<int>(betas.size());
    DeviceArray<double> beta_device(betas);
    DeviceArray<double> uniform_device(uniforms);
    DeviceArray<double> velocity(velocity_total);
    evaluate_velocity<<<1, 32, 0, stream>>>(beta_device.data,
                                            uniform_device.data,
                                            velocity_points,
                                            static_cast<int>(betas.size()),
                                            velocity.data);
    if (!cuda_ok(cudaGetLastError(), "launch") || !cuda_ok(cudaStreamSynchronize(stream), "sync"))
      return 1;
    const std::vector<double> sigma_values = sigma.read(total);
    for (int t = 0; t < table_count; ++t) {
      const double* row = &sigma_values[static_cast<std::size_t>(t) * points];
      log.expect(std::isnan(row[0]), cases[t].name + ": NaN grazing gives NaN on the device");
      log.expect(row[1] == row[3] && row[2] == row[3], cases[t].name + ": negative clamps to 0");
      log.expect(row[3] == lc::sigma0(tables[t], 0.0), cases[t].name + ": grazing 0 matches host");
    }
    const std::vector<double> velocity_values = velocity.read(velocity_total);
    double worst = 0.0;
    for (std::size_t b = 0; b < betas.size(); ++b) {
      for (int i = 0; i < velocity_points; ++i) {
        const double measured = velocity_values[b * velocity_points + i];
        if (b < 3) {
          log.expect(measured == 0.0, "guard returns 0 for beta " + std::to_string(betas[b]));
        } else {
          log.expect(std::isfinite(measured), "finite at the open-uniform extremes");
          worst = std::fmax(worst,
                            relative_error(measured, reference_ac_velocity(betas[b], uniforms[i])));
        }
      }
    }
    log.bound("device velocity at the open-uniform extremes vs reference, relative", worst, 1e-13);
    cudaStreamDestroy(stream);
    return log.result();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"device_reflectivity", device_reflectivity},
      {"device_ac_velocity", device_ac_velocity},
      {"device_upload_refusals", device_upload_refusals},
      {"device_nan_and_guards", device_nan_and_guards},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::fprintf(stderr, "usage: curf_land_clutter_device_test <check>\n");
    return 2;
  }
  return found->second();
}
