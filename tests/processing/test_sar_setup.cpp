// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "curf/coordinates/surface.hpp"
#include "curf/signal/sar_setup.hpp"
#include "curf/tensor.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using curf_test::require;
  using L = long double;
  using V = std::array<L, 3>;
  namespace signal = curf::signal;

  /** @brief Native aligned data with independently specified separated endpoints. */
  struct Fixture {
    static constexpr std::int64_t pulses = 128;
    std::vector<double> tx, rx, ref, f0, df, mid;
    std::array<curf::TensorDescriptor, 6> views;
    signal::SarApertureInputs inputs;

    Fixture()
        : tx(pulses * 3),
          rx(pulses * 3),
          ref(pulses * 3),
          f0(pulses, 9.6e9),
          df(pulses, 1e5),
          mid(pulses * 3, -99),
          views{curf::make_tensor_descriptor(tx.data(),
                                             std::array<std::int64_t, 2>{pulses, 3},
                                             DLDevice{kDLCPU, 0}),
                curf::make_tensor_descriptor(rx.data(),
                                             std::array<std::int64_t, 2>{pulses, 3},
                                             DLDevice{kDLCPU, 0}),
                curf::make_tensor_descriptor(ref.data(),
                                             std::array<std::int64_t, 2>{pulses, 3},
                                             DLDevice{kDLCPU, 0}),
                curf::make_tensor_descriptor(f0.data(),
                                             std::array<std::int64_t, 1>{pulses},
                                             DLDevice{kDLCPU, 0}),
                curf::make_tensor_descriptor(df.data(),
                                             std::array<std::int64_t, 1>{pulses},
                                             DLDevice{kDLCPU, 0}),
                curf::make_tensor_descriptor(mid.data(),
                                             std::array<std::int64_t, 2>{pulses, 3},
                                             DLDevice{kDLCPU, 0})},
          inputs{&views[0].dl_tensor(),
                 &views[1].dl_tensor(),
                 &views[2].dl_tensor(),
                 &views[3].dl_tensor(),
                 &views[4].dl_tensor(),
                 64,
                 65} {
      for (std::int64_t p = 0; p < pulses; ++p) {
        const auto y = (p - 63) * 2.;
        tx[p * 3] = rx[p * 3] = 6978137;
        tx[p * 3 + 1] = y - 20;
        rx[p * 3 + 1] = y + 20;
        tx[p * 3 + 2] = rx[p * 3 + 2] = 800000;
        ref[p * 3] = 6378137;
        f0[p] += p * 0.008;
        df[p] -= p * 0.016 / 63;
      }
    }
  };

  /** @brief Independent high-precision total distances, converted to half-path error. */
  L distance(V a, V b) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                     (a[2] - b[2]) * (a[2] - b[2]));
  }

  V position(const std::vector<double>& v, int p) { return {v[p * 3], v[p * 3 + 1], v[p * 3 + 2]}; }

  /** @brief Bounds cover independent product/arc samples and nonzero separated-endpoint error. */
  void bounds(const Fixture& f, const signal::SarImageSetup& setup) {
    L worst = 0;
    const auto& s = setup.surface;
    const auto& polar = setup.autofocus.grid;
    constexpr L a = 6378137.L, b = a * (1 - 1.L / 298.257223563L);
    for (int r = 0; r < 5; ++r)
      for (int c = 0; c < 5; ++c) {
        const L y = (c / 4.L - 0.5L) * (s.columns - 1) * s.column_spacing_m;
        const L z = (r / 4.L - 0.5L) * (s.rows - 1) * s.row_spacing_m;
        const V product{a * std::sqrt(1 - y * y / (a * a) - z * z / (b * b)), y, z};
        const L radius = polar.range_center_m +
                         (r * (polar.rows - 1) / 4.L - polar.rows / 2) * polar.range_step_m;
        const L theta =
            (c * (polar.columns - 1) / 4.L - polar.columns / 2) * polar.bearing_step_rad;
        V auxiliary{};
        for (int j = 0; j < 3; ++j)
          auxiliary[j] = polar.apex_m[j] + radius * (std::cos(theta) * polar.look_direction[j] +
                                                     std::sin(theta) * polar.cross_direction[j]);
        for (const auto x : {product, auxiliary})
          for (int p = 0; p < Fixture::pulses; ++p) {
            const auto tx = position(f.tx, p), rx = position(f.rx, p), ref = position(f.ref, p),
                       mid = position(f.mid, p);
            const L exact =
                (distance(tx, x) + distance(rx, x) - distance(tx, ref) - distance(rx, ref)) * 0.5L;
            const L approximate = distance(mid, x) - distance(mid, ref);
            for (int k : {0, 63}) {
              const L native_frequency = static_cast<L>(f.f0[p]) + k * static_cast<L>(f.df[p]);
              const L common_frequency = static_cast<L>(f.f0[0]) + k * static_cast<L>(f.df[0]);
              const L phase = 4 * std::numbers::pi_v<L> *
                              std::abs(native_frequency * exact - common_frequency * approximate) /
                              299792458.L;
              require(phase <= setup.diagnostics.combined_phase_bound_rad + 1e-8L,
                      "Combined phase bound missed independent native-axis/two-leg truth");
            }
            const L error = std::abs(exact - approximate);
            worst = std::max(worst, error);
            require(error <= setup.diagnostics.midpoint_range_bound_m + 2e-12L,
                    "Analytical midpoint bound missed an independently evaluated point");
          }
      }
    require(worst > 1e-9, "Separated-endpoint fixture did not exercise midpoint error");
  }

  void affine_advisories() {
    Fixture f;
    curf_image_grid grid{};
    grid.frame.frame_type = CURF_COORDINATE_FRAME_ECEF;
    grid.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
    grid.origin_m[0] = 6378137;
    grid.origin_m[1] = -120;
    grid.origin_m[2] = -80;
    grid.row_step_m[1] = 4;
    grid.row_step_m[2] = 40;
    grid.column_step_m[1] = 40;
    grid.rows = 5;
    grid.columns = 7;
    constexpr double rf = 10e9, spacing = 0.25;
    constexpr double limit = CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD;
    constexpr auto midpoint = CURF_BACKPROJECTION_EFFECTIVE_CENTER;
    constexpr auto tx_rx = CURF_BACKPROJECTION_EXPLICIT_TX_RX;

    const auto assess = [&](curf_backprojection_model model,
                            curf_backprojection_advisory expected,
                            const char* warning,
                            double phase_limit = CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD) {
      std::ostringstream warnings;
      const auto result = signal::assess_affine_backprojection(f.inputs.transmit_position_m,
                                                               f.inputs.receive_position_m,
                                                               f.inputs.reference_position_m,
                                                               grid,
                                                               rf,
                                                               spacing,
                                                               model,
                                                               phase_limit,
                                                               warnings);
      require(result.advisory == expected,
              "Affine setup classified the selected model incorrectly");
      const auto text = warnings.str();
      require(warning ? text.find(warning) != std::string::npos &&
                            text.find("range bins") != std::string::npos &&
                            std::count(text.begin(), text.end(), '\n') == 1
                      : text.empty(),
              "Affine setup emitted the wrong warning");
      return result;
    };
    const auto low = assess(midpoint, CURF_BACKPROJECTION_ADVISORY_NONE, nullptr);
    assess(tx_rx,
           CURF_BACKPROJECTION_ADVISORY_EXPLICIT_TX_RX_COST,
           "faster midpoint",
           low.midpoint_phase_bound_rad);

    // Give just one pulse a large baseline. The assessment must bound all pulses.
    f.rx[1] += 200000;
    const auto high =
        assess(midpoint, CURF_BACKPROJECTION_ADVISORY_MIDPOINT_ACCURACY, "slower explicit Tx/Rx");
    assess(tx_rx, CURF_BACKPROJECTION_ADVISORY_NONE, nullptr);
    require(high.midpoint_phase_bound_rad > limit &&
                high.midpoint_bin_bound >= high.midpoint_range_bound_m / spacing,
            "Affine setup reported inconsistent phase or bin bounds");
    for (int row = 0; row < grid.rows; ++row)
      for (int column = 0; column < grid.columns; ++column) {
        const V x{6378137, -120 + 4.L * row + 40.L * column, -80 + 40.L * row};
        const auto tx = position(f.tx, 0), rx = position(f.rx, 0), ref = position(f.ref, 0);
        const V mid{tx[0] / 2 + rx[0] / 2, tx[1] / 2 + rx[1] / 2, tx[2] / 2 + rx[2] / 2};
        const L exact =
            (distance(tx, x) - distance(tx, ref) + distance(rx, x) - distance(rx, ref)) * 0.5L;
        const L approximate = distance(mid, x) - distance(mid, ref);
        require(std::abs(exact - approximate) <= high.midpoint_range_bound_m,
                "Affine range bound missed an independently evaluated pixel");
      }

    f.tx[0] = f.rx[0] = f.ref[0];
    f.tx[1] = 1;
    f.rx[1] = 2;
    f.tx[2] = f.rx[2] = 0;
    const auto unbounded =
        assess(midpoint, CURF_BACKPROJECTION_ADVISORY_MIDPOINT_ACCURACY, "slower explicit Tx/Rx");
    require(std::isinf(unbounded.midpoint_phase_bound_rad), "Unenclosed geometry was certified");
    assess(tx_rx, CURF_BACKPROJECTION_ADVISORY_NONE, nullptr);

    // A failed enclosure must not bypass input validation for later pulses.
    f.ref.back() = std::numeric_limits<double>::quiet_NaN();
    const auto inputs = f.inputs.native();
    auto untouched = high;
    require(curf_assess_affine_backprojection(inputs.transmit_position_m,
                                              inputs.receive_position_m,
                                              inputs.reference_position_m,
                                              &grid,
                                              rf,
                                              spacing,
                                              limit,
                                              midpoint,
                                              &untouched,
                                              nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                untouched.midpoint_phase_bound_rad == high.midpoint_phase_bound_rad,
            "Malformed affine input published a partial assessment");
  }

  /** @brief Check semantic composition and transactional failures using both language interfaces.
   */
  void components() {
    Fixture f;
    auto request = signal::make_sar_image_request(33, 39, 16, 16);
    const auto setup = signal::derive_sar_image_setup(f.inputs, f.views[5].dl_tensor(), request);
    const auto aperture = signal::prepare_midpoint_sar_aperture(f.inputs, f.views[5].dl_tensor());
    const auto surface = curf::coordinates::derive_wgs84_surface(
        {aperture.reference_m[0], aperture.reference_m[1], aperture.reference_m[2]},
        {aperture.displacement_m[0], aperture.displacement_m[1], aperture.displacement_m[2]},
        33,
        39,
        16,
        16);
    const auto pga =
        signal::derive_uniform_pga_setup(f.views[5].dl_tensor(),
                                         surface,
                                         aperture.sampling.phase_reference_frequency_hz,
                                         128,
                                         std::max(aperture.sampling.range_spacing_m, 16.));
    const auto report = signal::assess_sar_setup(f.inputs, surface, pga, request.limits);
    require(report.refusal_flags == 0 &&
                report.combined_phase_bound_rad == setup.diagnostics.combined_phase_bound_rad &&
                pga.pulse_step_m == setup.autofocus.pulse_step_m &&
                pga.grid.bearing_step_rad == setup.autofocus.grid.bearing_step_rad,
            "Independent components differ from composed setup");
    bounds(f, setup);
    // Offset/permuted caller output must preserve padding and represent the same midpoint values.
    std::vector<double> padding(Fixture::pulses * 6 + 2, -99);
    auto permuted =
        curf::make_tensor_descriptor(padding.data(),
                                     std::array<std::int64_t, 2>{Fixture::pulses, 3},
                                     std::array<std::int64_t, 2>{2, Fixture::pulses * 2},
                                     DLDevice{kDLCPU, 0},
                                     sizeof(double));
    const auto strided = signal::prepare_midpoint_sar_aperture(f.inputs, permuted.dl_tensor());
    require(strided.frequency_deviation_hz == aperture.frequency_deviation_hz && padding[0] == -99,
            "Strided host preparation changed metadata or padding");
    for (int p = 0; p < Fixture::pulses; ++p)
      for (int j = 0; j < 3; ++j)
        require(padding[1 + p * 2 + j * Fixture::pulses * 2] == f.mid[p * 3 + j],
                "Permuted midpoint output is wrong");

    curf_error error = CURF_ERROR_INIT;
    signal::SarImageSetup output{};
    output.surface.rows = 999;
    const auto native_inputs = f.inputs.native();
    signal::SarSetupDiagnostics diagnostics{};
    std::fill(f.mid.begin(), f.mid.end(), -99);
    request.limits.approximation_phase_rad = report.combined_phase_bound_rad * 0.99;
    require(curf_derive_sar_image_setup(&native_inputs,
                                        &f.views[5].dl_tensor(),
                                        &output,
                                        &diagnostics,
                                        &request,
                                        &error) == CURF_ERROR_NOT_SUPPORTED &&
                diagnostics.refusal_flags & CURF_SAR_SETUP_PHASE_EXCEEDED,
            "Threshold override did not refuse with a numerical report");
    require(output.surface.rows == 999 && f.mid[0] == -99,
            "Refusal published partial processing inputs");
    request.limits.approximation_phase_rad = report.combined_phase_bound_rad;
    require(curf_derive_sar_image_setup(&native_inputs,
                                        &f.views[5].dl_tensor(),
                                        &output,
                                        &diagnostics,
                                        &request,
                                        &error) == CURF_SUCCESS,
            "Exact threshold boundary changed");
    auto forged = pga;
    forged.trajectory_error_samples += 1;
    require(curf_assess_sar_setup(&native_inputs,
                                  &surface,
                                  &forged,
                                  &diagnostics,
                                  &request.limits,
                                  &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Forged model measurements were trusted");
    f.f0[1] = std::numeric_limits<double>::quiet_NaN();
    output.surface.rows = 999;
    require(curf_derive_sar_image_setup(&native_inputs,
                                        &f.views[5].dl_tensor(),
                                        &output,
                                        &diagnostics,
                                        &request,
                                        &error) == CURF_ERROR_INVALID_ARGUMENT &&
                output.surface.rows == 999,
            "Nonfinite input modified setup");
    f.f0[1] = 9.6e9;
    require(curf_prepare_midpoint_sar_aperture(&native_inputs,
                                               &f.views[0].dl_tensor(),
                                               &output.aperture,
                                               &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Native/output alias was admitted");
    f.rx = f.tx;  // Vector capacity/storage is unchanged; descriptor pointers remain stable.
    const auto coincident =
        signal::derive_sar_image_setup(f.inputs,
                                       f.views[5].dl_tensor(),
                                       signal::make_sar_image_request(33, 39, 16, 16));
    require(coincident.diagnostics.midpoint_range_bound_m == 0,
            "Coincident endpoint limit is nonzero");
  }

  /** @brief A two-leg counterexample prevents replacing whole-domain bounds with corner samples. */
  void interior_extremum() {
    const V tx{-50, 0, 1000}, rx{50, 0, 1000}, mid{0, 0, 1000}, ref{2000, 0, 0};
    const auto error = [&](V x) {
      return (distance(tx, x) + distance(rx, x) - distance(tx, ref) - distance(rx, ref)) / 2 -
             (distance(mid, x) - distance(mid, ref));
    };
    const auto interior = std::abs(error({0, 0, 0}));
    for (L x : {-100.L, 100.L})
      for (L y : {-100.L, 100.L})
        require(interior > std::abs(error({x, y, 0})) + 0.02L,
                "Independent fixture no longer demonstrates an interior midpoint-error maximum");
  }

  /** @brief Exercise explicit controls and report an unenclosable scene without publishing it. */
  void product_setup() {
    Fixture f;
    using signal::BackprojectionModel;
    auto request = signal::make_sar_product_request(15, 17, 16, 12);
    require(request.approximation_phase_rad == CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD,
            "Wrong product phase default");
    const auto midpoint = signal::derive_sar_product_setup(f.inputs,
                                                           request,
                                                           BackprojectionModel::effective_center,
                                                           nullptr,
                                                           f.views[5].dl_tensor());
    const auto exact =
        signal::derive_sar_product_setup(f.inputs, request, BackprojectionModel::explicit_tx_rx);
    require(f.mid[0] == f.tx[0] && f.mid[1] == (f.tx[1] + f.rx[1]) / 2,
            "Success did not publish midpoint positions");
    require(exact.surface.center_m[0] == midpoint.surface.center_m[0] &&
                exact.surface.column_direction[1] == midpoint.surface.column_direction[1] &&
                exact.diagnostics.common_axis_phase_bound_rad > 0 &&
                exact.diagnostics.common_axis_phase_bound_rad ==
                    exact.diagnostics.combined_phase_bound_rad &&
                exact.diagnostics.midpoint_phase_bound_rad == 0,
            "Models should share the surface and report the applicable bounds");

    signal::SarSetupDiagnostics refusal{};
    const auto expect_refusal =
        [&](curf_status status, std::uint32_t flag, BackprojectionModel model) {
          try {
            signal::derive_sar_product_setup(f.inputs, request, model, &refusal);
          } catch (const curf::Error& error) {
            require(error.status() == status && (refusal.refusal_flags & flag) == flag,
                    "Wrong product setup failure");
            return;
          }
          throw std::runtime_error("Product setup unexpectedly succeeded");
        };
    request.approximation_phase_rad = 0;
    expect_refusal(CURF_ERROR_NOT_SUPPORTED,
                   CURF_SAR_SETUP_PHASE_EXCEEDED,
                   BackprojectionModel::explicit_tx_rx);
    std::fill(f.f0.begin(), f.f0.end(), f.f0.front());
    std::fill(f.df.begin(), f.df.end(), f.df.front());
    const auto strict =
        signal::derive_sar_product_setup(f.inputs, request, BackprojectionModel::explicit_tx_rx);
    require(strict.diagnostics.common_axis_phase_bound_rad == 0, "Exact axes failed strict limit");

    for (std::int64_t p = 0; p < Fixture::pulses; ++p) f.rx[3 * p + 1] = -f.tx[3 * p + 1];
    expect_refusal(CURF_ERROR_INVALID_ARGUMENT, 0, BackprojectionModel::explicit_tx_rx);
    request.flags =
        CURF_SAR_IMAGE_HAS_CENTER | CURF_SAR_IMAGE_HAS_HEIGHT | CURF_SAR_IMAGE_HAS_DIRECTION;
    request.center_m[0] = 6378137;
    request.center_m[1] = 123;
    request.height_m = 45;
    request.column_direction[2] = 1;
    const auto oriented =
        signal::derive_sar_product_setup(f.inputs, request, BackprojectionModel::explicit_tx_rx);
    require(oriented.surface.height_m == 45 && oriented.surface.center_m[1] > 122 &&
                oriented.surface.column_direction[2] > .99,
            "Product overrides did not control the surface");

    std::copy_n(f.ref.data(), 3, f.tx.data());
    expect_refusal(CURF_ERROR_NOT_SUPPORTED,
                   CURF_SAR_SETUP_DISTANCE_DOMAIN,
                   BackprojectionModel::explicit_tx_rx);
    const auto raw = f.inputs.native();
    auto output = oriented;
    std::fill(f.mid.begin(), f.mid.end(), -99);
    curf_error error = CURF_ERROR_INIT;
    require(curf_derive_sar_product_setup(&raw,
                                          &f.views[5].dl_tensor(),
                                          &output,
                                          &refusal,
                                          &request,
                                          CURF_BACKPROJECTION_EFFECTIVE_CENTER,
                                          &error) == CURF_ERROR_NOT_SUPPORTED &&
                output.surface.height_m == 45 && f.mid.front() == -99,
            "A refused product request published geometry");
    request.rows = 0;
    const auto prior_flags = refusal.refusal_flags;
    require(curf_derive_sar_product_setup(&raw,
                                          nullptr,
                                          &output,
                                          &refusal,
                                          &request,
                                          CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                          &error) == CURF_ERROR_INVALID_ARGUMENT &&
                output.surface.rows == oriented.surface.rows &&
                refusal.refusal_flags == prior_flags,
            "Malformed product setup changed caller outputs");
  }

  void overrides_and_domain() {
    Fixture f;
    auto request = signal::make_sar_image_request(9, 11, 3, 4);
    // Inactive optional fields must not constrain the default path.
    request.height_m = std::numeric_limits<double>::quiet_NaN();
    auto setup = signal::derive_sar_image_setup(f.inputs, f.views[5].dl_tensor(), request);
    require(std::abs(setup.surface.height_m) < 1e-6, "Default SRP height is incorrect");
    request.flags = CURF_SAR_IMAGE_HAS_HEIGHT | CURF_SAR_IMAGE_HAS_DIRECTION;
    request.height_m = 1234;
    request.column_direction[2] = 1;
    setup = signal::derive_sar_image_setup(f.inputs, f.views[5].dl_tensor(), request);
    require(setup.surface.height_m == 1234 && setup.surface.column_direction[2] > 0.999,
            "Explicit height/orientation overrides were ignored");
    auto positions = f.views[5].dl_tensor();
    std::array<std::int64_t, 2> odd_shape{127, 3};
    positions.shape = odd_shape.data();
    const auto odd =
        signal::derive_uniform_pga_setup(positions,
                                         setup.surface,
                                         setup.aperture.sampling.phase_reference_frequency_hz,
                                         127,
                                         4);
    require(odd.grid.columns == 127 && odd.pulse_origin_m == -63 * odd.pulse_step_m,
            "Standalone odd-aperture setup needs unrelated native arrays");
    // A near-platform reference is valid metadata but cannot enclose the entire auxiliary domain.
    for (int p = 0; p < Fixture::pulses; ++p) {
      f.ref[p * 3] = 6978037;
      f.ref[p * 3 + 1] = f.mid[p * 3 + 1];
      f.ref[p * 3 + 2] = 800000;
    }
    request = signal::make_sar_image_request(9, 11, 3, 4);
    request.flags = CURF_SAR_IMAGE_HAS_CENTER;
    request.center_m[0] = 6378137;
    signal::SarSetupDiagnostics report{};
    curf_error error = CURF_ERROR_INIT;
    std::fill(f.mid.begin(), f.mid.end(), -99);
    const auto native_inputs = f.inputs.native();
    require(curf_derive_sar_image_setup(&native_inputs,
                                        &f.views[5].dl_tensor(),
                                        &setup,
                                        &report,
                                        &request,
                                        &error) == CURF_ERROR_NOT_SUPPORTED &&
                (report.refusal_flags & CURF_SAR_SETUP_DISTANCE_DOMAIN) &&
                std::isinf(report.midpoint_range_bound_m) && f.mid[0] == -99,
            "Unenclosed domain did not refuse transactionally with an infinite bound");
  }
}  // namespace

int main() {
  try {
    require(cuInit(0) == CUDA_SUCCESS, "Driver initialization failed");
    CUcontext before = nullptr, after = nullptr;
    require(cuCtxGetCurrent(&before) == CUDA_SUCCESS, "Initial context query failed");
    components();
    affine_advisories();
    overrides_and_domain();
    product_setup();
    interior_extremum();
    require(cuCtxGetCurrent(&after) == CUDA_SUCCESS && before == after,
            "Host setup changed CUDA context");
    std::cout << "SAR setup components, two-leg bounds and transactional checks passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
