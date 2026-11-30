// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GPU checks of IEnvironmentModel::spectral_moments on curf.ocean_surface.sea
// (docs/explanation/simulation/physics/ocean-surface.md, "Spectral moments"):
//   matches_quadrature   the six band moments of the sea's expected spectrum against an
//                        independent 1-D quadrature written here, for bands inside and beyond the
//                        raster's k_max, an empty band and H_s^2/16;
//   error_paths          invalid bands and output tensors give invalid_argument.
// Arguments: the check name and the plug-in path; ctest registers
// ocean_surface.spectral_moments.<check>. Uses one GPU (the caller's CUDA_VISIBLE_DEVICES).

#include <algorithm>
#include <array>
#include <cmath>
#include <curf/core/constants.hpp>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <string>
#include <vector>

#include "model_support.hpp"

namespace {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  using support::CheckLog;

  // The moments set the sea-clutter tilt band's slope variances, which the specular term
  // amplifies by up to tan^2(theta)/(2 s^2) <= 30 where its share matters; 1e-5 keeps that below
  // 1/10 of the sea-clutter table budget.
  constexpr double kMomentTolerance = 1e-5;
  constexpr double kPi = std::numbers::pi;

  std::string plugin_path;

  // ---- Expected values: 1-D quadrature over omega ----
  // JONSWAP (peak widths 0.07/0.09) normalized to H_s^2/16, cos-2s spreading with the
  // Mitsuyasu/Goda s(omega), deep water omega^2 = g k. Over k_low <= |k| < k_high the moments are
  // integrals over omega with <cos 2 dtheta> = s(s-1)/((s+1)(s+2)) of cos-2s spreading.

  double gauss8(const std::function<double(double)>& f, double low, double high) {
    static const double nodes[4] = {0.183434642495649805,
                                    0.525532409916328986,
                                    0.796666477413626740,
                                    0.960289856497536232};
    static const double weights[4] = {0.362683783378361983,
                                      0.313706645877887287,
                                      0.222381034453374471,
                                      0.101228536290376259};
    const double center = 0.5 * (low + high);
    const double half = 0.5 * (high - low);
    double sum = 0.0;
    for (int index = 0; index < 4; ++index) {
      sum += weights[index] * (f(center - half * nodes[index]) + f(center + half * nodes[index]));
    }
    return half * sum;
  }

  double integrate_split(const std::function<double(double)>& f,
                         double low,
                         double high,
                         std::vector<double> splits,
                         double width) {
    if (!(high > low)) return 0.0;
    splits.push_back(low);
    splits.push_back(high);
    std::sort(splits.begin(), splits.end());
    double sum = 0.0;
    for (std::size_t index = 0; index + 1 < splits.size(); ++index) {
      const double a = std::max(splits[index], low);
      const double b = std::min(splits[index + 1], high);
      if (!(b > a)) continue;
      const int panels = std::max(1, static_cast<int>(std::ceil((b - a) / width)));
      for (int panel = 0; panel < panels; ++panel) {
        sum += gauss8(f, a + (b - a) * panel / panels, a + (b - a) * (panel + 1) / panels);
      }
    }
    return sum;
  }

  double pm_shape(double x) {
    if (!(x > 0.0)) return 0.0;
    const double inverse4 = 1.0 / (x * x * x * x);
    const double exponent = 1.25 * inverse4;
    return exponent < 745.0 ? 5.0 * inverse4 / x * std::exp(-exponent) : 0.0;
  }
  double peak_shape(double x) {
    const double sigma = x <= 1.0 ? 0.07 : 0.09;
    return std::exp(-(x - 1.0) * (x - 1.0) / (2.0 * sigma * sigma));
  }

  std::array<double, 6> expected_moments(const os::SeaParameters& sea,
                                         double k_low,
                                         double k_high) {
    std::array<double, 6> result{};
    if (!(k_high > k_low)) return result;
    const double peak = sea.peak_angular_frequency_rad_s;
    const double log_gamma = std::log(sea.gamma);
    const double excess = integrate_split(
        [&](double x) { return pm_shape(x) * std::expm1(peak_shape(x) * log_gamma); },
        1.0 - 12.0 * 0.07,
        1.0 + 12.0 * 0.09,
        {1.0},
        0.002);
    const double normalization = 1.0 / (1.0 + excess);  // the PM shape integrates to 1
    const double variance = sea.hs_m * sea.hs_m / 16.0;
    const double low = std::log(std::sqrt(curf::kStandardGravity * std::max(k_low, 0.0)) / peak);
    const double high = std::log(std::sqrt(curf::kStandardGravity * k_high) / peak);
    const double start = std::isfinite(low) ? low : std::log(0.05);  // the PM shape is 0 below
    const std::vector<double> splits = {std::log(1.0 - 12.0 * 0.07),
                                        0.0,
                                        std::log(1.0 + 12.0 * 0.09)};
    for (int index = 0; index < 6; ++index) {
      result[index] = integrate_split(
          [&](double u) {
            const double x = std::exp(u);
            const double omega = peak * x;
            const double density = normalization * variance * pm_shape(x) *
                                   std::exp(peak_shape(x) * log_gamma) * x;  // S d omega
            const double s = x <= 1.0 ? sea.spreading_s_max * std::pow(x, 5.0)
                                      : sea.spreading_s_max * std::pow(x, -2.5);
            const double cos2 = s * (s - 1.0) / ((s + 1.0) * (s + 2.0));
            const double w2 = omega * omega;
            const double k2 = (w2 / curf::kStandardGravity) * (w2 / curf::kStandardGravity);
            switch (index) {
              case 0:
                return density * k2 * 0.5 * (1.0 + cos2);
              case 1:
                return density * k2 * 0.5 * (1.0 - cos2);
              case 2:
                return density * w2 * 0.5 * (1.0 + cos2);
              case 3:
                return density * w2 * 0.5 * (1.0 - cos2);
              case 4:
                return density * w2;
              default:
                return density;
            }
          },
          start,
          high,
          splits,
          0.01);
    }
    return result;
  }

  // ---- The model ----

  os::SeaInputs sea_inputs() {
    os::SeaInputs inputs;
    inputs.epoch_gps_ns = 0;
    inputs.seed = 7;
    inputs.sea_state = 4;
    inputs.direction_deg = 30.0;
    inputs.current_mps[0] = 0.3;
    inputs.current_mps[1] = -0.1;
    inputs.choppiness = 1.0;
    inputs.region.center_m[0] = 0.0;
    inputs.region.center_m[1] = 0.0;
    inputs.region.extent_m[0] = 300.0;
    inputs.region.extent_m[1] = 300.0;
    inputs.region.spacing_m = 1.0;  // raster k_max = pi rad/m
    inputs.second_order.enabled = false;
    return inputs;
  }

  struct Setup {
    support::SeaModelPlugin plugin;
    support::ModelRuntime runtime;
    support::CreatedModel model;
  };

  bool prepare(CheckLog& log, Setup& setup, const os::SeaInputs& inputs) {
    if (!setup.plugin.load(log, plugin_path) || !setup.runtime.create(log)) return false;
    const support::CreateOutcome outcome =
        setup.plugin.create(support::sea_yaml(inputs), setup.model);
    return log.is_true("create the sea model", curf::is_ok(outcome.status), outcome.detail()) &&
           log.is_true("the model is an IEnvironmentModel", setup.model.environment() != nullptr) &&
           log.status_ok("prepare",
                         setup.model.handle.object->prepare(setup.runtime.run_context())) &&
           setup.runtime.lease_workspace(log, *setup.model.handle.object);
  }

  curf::Status call(Setup& setup, double k_low, double k_high, const curf::TensorView& out) {
    return setup.model.environment()->spectral_moments(curf::SpectralBand{k_low, k_high},
                                                       out,
                                                       setup.runtime.context());
  }

  bool moments(CheckLog& log,
               Setup& setup,
               double k_low,
               double k_high,
               std::array<double, 6>& host) {
    support::DeviceArray<double> device;
    if (!device.allocate(log, 6)) return false;
    const curf::TensorView out = support::device_view(device.data(), curf::DType::f64, {6});
    if (!log.status_ok(
            "spectral_moments [" + std::to_string(k_low) + ", " + std::to_string(k_high) + ")",
            call(setup, k_low, k_high, out)))
      return false;
    return support::cuda_ok(log,
                            "download",
                            cudaMemcpyAsync(host.data(),
                                            device.data(),
                                            sizeof(double) * 6,
                                            cudaMemcpyDeviceToHost,
                                            setup.runtime.stream())) &&
           support::cuda_ok(log, "synchronize", cudaStreamSynchronize(setup.runtime.stream()));
  }

  int matches_quadrature() {
    CheckLog log("matches_quadrature");
    Setup setup;
    const os::SeaInputs inputs = sea_inputs();
    if (!prepare(log, setup, inputs)) return log.finish();
    os::SeaParameters parameters;
    if (!log.status_ok("resolve_sea_parameters", os::resolve_sea_parameters(inputs, parameters)))
      return log.finish();
    const char* names[6] = {"slope along", "slope across", "u along", "u across", "w", "elevation"};
    // Inside the raster band, across it, and beyond it (the sea-clutter intermediate band).
    const std::vector<std::array<double, 2>> bands = {{0.0, kPi},
                                                      {0.5 * kPi, 2.0 * kPi},
                                                      {2.0 * kPi, 50.56},
                                                      {1e-3, 1e3}};
    for (const auto& band : bands) {
      std::array<double, 6> measured{};
      if (!moments(log, setup, band[0], band[1], measured)) continue;
      const std::array<double, 6> expected = expected_moments(parameters, band[0], band[1]);
      for (int index = 0; index < 6; ++index) {
        log.near_rel(std::string(names[index]) + " on [" + std::to_string(band[0]) + ", " +
                         std::to_string(band[1]) + ")",
                     measured[index],
                     expected[index],
                     kMomentTolerance);
      }
    }
    // An empty band gives zeros; the full band's elevation variance is H_s^2/16.
    std::array<double, 6> empty{};
    if (moments(log, setup, 2.0 * kPi, 2.0 * kPi, empty)) {
      for (int index = 0; index < 6; ++index) {
        log.near_abs(std::string("empty band ") + names[index], empty[index], 0.0, 0.0);
      }
    }
    std::array<double, 6> full{};
    if (moments(log, setup, 0.0, 1e4, full)) {
      log.near_rel("elevation variance over [0, 1e4) = H_s^2/16",
                   full[5],
                   parameters.hs_m * parameters.hs_m / 16.0,
                   kMomentTolerance);
    }
    return log.finish();
  }

  int error_paths() {
    CheckLog log("error_paths");
    Setup setup;
    if (!prepare(log, setup, sea_inputs())) return log.finish();
    support::DeviceArray<double> device;
    if (!device.allocate(log, 6)) return log.finish();
    const curf::TensorView good = support::device_view(device.data(), curf::DType::f64, {6});
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<std::pair<std::string, std::array<double, 2>>> bad_bands = {
        {"negative k_lo", {-1.0, 2.0}},
        {"k_hi < k_lo", {3.0, 2.0}},
        {"NaN k_lo", {nan, 2.0}},
        {"NaN k_hi", {1.0, nan}},
        {"infinite k_hi", {1.0, inf}}};
    for (const auto& [name, band] : bad_bands) {
      log.status_code(name,
                      call(setup, band[0], band[1], good),
                      curf::StatusCode::invalid_argument);
    }
    std::vector<double> host(6);
    const std::vector<std::pair<std::string, curf::TensorView>> bad_outputs = {
        {"f32 output", support::device_view(device.data(), curf::DType::f32, {6})},
        {"shape [5]", support::device_view(device.data(), curf::DType::f64, {5})},
        {"rank 2", support::device_view(device.data(), curf::DType::f64, {2, 3})},
        {"host output",
         support::tensor_view(host.data(), curf::DType::f64, curf::Device::host, {6})},
        {"null data", support::device_view(nullptr, curf::DType::f64, {6})}};
    for (const auto& [name, view] : bad_outputs) {
      log.status_code(name, call(setup, 1.0, 2.0, view), curf::StatusCode::invalid_argument);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::map<std::string, std::function<int()>> checks = {
      {"matches_quadrature", matches_quadrature},
      {"error_paths", error_paths},
  };
  if (argc != 3 || checks.find(argv[1]) == checks.end()) {
    std::cerr << "usage: " << argv[0] << " <check> <plugin path>\n";
    return 2;
  }
  plugin_path = argv[2];
  return checks.at(argv[1])();
}
