// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <curf/signal/sar.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <numbers>
#include <sar/two_leg/image.hpp>
#include <stdexcept>
#include <vector>

#include "sar/two_leg/plan.hpp"
#include "tests/processing/consumers/common/cuda.hpp"

namespace {
  using namespace curf;
  using curf_example::Buffer;
  using curf_example::check;
  using curf_example::Stream;
  namespace native = curf::scene::detail;
  using Wide = std::complex<long double>;
  constexpr auto pi = std::numbers::pi_v<long double>;

  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }

  void ok(Status status) { require(is_ok(status), status.message); }

  void compression_guards(cudaStream_t stream) {
    namespace bp = native::backprojection;
    Buffer<c128> spectra(4, stream);
    Buffer<c64> profiles(4, stream);
    const auto unused_inverse = [](void*, c128*) noexcept { return curf::success(); };
    const auto rejected = [&](int samples, int length, int rows, int capacity, c128* spectrum) {
      bp::Grid grid{};
      grid.frequency_count = samples;
      grid.fft_length = length;
      grid.pulse_count = rows;
      const Status status = bp::compress_range_profiles(stream,
                                                        nullptr,
                                                        nullptr,
                                                        nullptr,
                                                        nullptr,
                                                        {},
                                                        1e9,
                                                        1e6,
                                                        grid,
                                                        capacity,
                                                        spectrum,
                                                        profiles.data(),
                                                        nullptr,
                                                        unused_inverse);
      require(status.code == StatusCode::invalid_argument,
              "Native compression accepted an invalid layout");
    };
    rejected(-1, 4, 1, 1, spectra.data());
    rejected(5, 4, 1, 1, spectra.data());
    rejected(4, 4, 1, 1, nullptr);
    rejected(4, 4, 2, 1, spectra.data());
    require(
        bp::Plan::inverse_callback(nullptr, spectra.data()).code == StatusCode::invalid_argument,
        "SAR inverse callback accepted a null plan");
  }

  void compression(cudaStream_t stream) {
    // Tolerances fixed before comparison: FP64 DFT agreement at 2e-12 of
    // the coefficient absolute sum; the native c64 publication at 2e-6.
    for (const int n : {1, 2, 3, 4, 7, 8}) {
      for (const int length : {n, n + 1, 32}) {
        for (const double clock_cycles : {0.0, 0.125}) {
          constexpr int batch = 3, first = 1, contributing = 2;
          Buffer<c64> history(batch * n, stream), matched(n, stream),
              profiles(batch * length, stream);
          Buffer<double> frequency(n, stream), pulses(batch, stream);
          Buffer<c128> prepared(batch * n, stream), canonical(batch * length, stream),
              spectra(batch * length, stream);
          std::fill_n(spectra.data(), batch * length, c128{999, 999});
          std::fill_n(profiles.data(), batch * length, c64{999, 999});
          for (int p = 0; p < batch; ++p) pulses[p] = 0.5 + p * 0.25;
          for (int k = 0; k < n; ++k) {
            frequency[k] = 0.5 + (k % 3) * 0.25;
            matched[k] = {0.75f, -0.25f};
          }
          for (int p = 0; p < batch; ++p)
            for (int k = 0; k < n; ++k)
              history[p * n + k] = {float(1 + p + k) / 8, float(p - k) / 16};
          std::vector<Wide> expected_input(batch * n);
          for (int p = 0; p < batch; ++p)
            for (int k = 0; k < n; ++k) {
              Wide value{};
              if (p < contributing) {
                const auto z = history[(p + first) * n + k], w = matched[k];
                value = Wide(z.real(), z.imag()) * std::conj(Wide(w.real(), w.imag())) *
                        static_cast<long double>(pulses[p + first] * frequency[k]) *
                        std::polar(1.0L, -2 * pi * clock_cycles);
              }
              expected_input[p * n + k] = value;
              prepared[p * n + k] = {double(value.real()), double(value.imag())};
            }

          native::backprojection::Grid grid{};
          grid.frequency_count = n;
          grid.fft_length = length;
          grid.first_pulse = first;
          grid.pulse_count = contributing;
          native::PhaseClock clock{};
          clock.cycles = clock_cycles;
          native::backprojection::Plan plan;
          ok(plan.make(length, batch));
          Buffer<unsigned char> workspace(std::max<std::size_t>(1, plan.workspace_bytes), stream);
          ok(plan.attach(workspace.data(), stream));
          ok(native::backprojection::compress_range_profiles(
              stream,
              history.data(),
              pulses.data(),
              frequency.data(),
              matched.data(),
              clock,
              1e9,
              1e6,
              grid,
              batch,
              spectra.data(),
              profiles.data(),
              &plan,
              native::backprojection::Plan::inverse_callback));

          std::int64_t in_shape[]{batch, n}, out_shape[]{batch, length};
          DLTensor input{prepared.data(),
                         {kDLCUDAManaged, 0},
                         2,
                         {kDLComplex, 128, 1},
                         in_shape,
                         nullptr,
                         0};
          DLTensor output{canonical.data(),
                          {kDLCUDAManaged, 0},
                          2,
                          {kDLComplex, 128, 1},
                          out_shape,
                          nullptr,
                          0};
          curf_error error = CURF_ERROR_INIT;
          require(curf_sar_range_compress(&input,
                                          nullptr,
                                          &output,
                                          nullptr,
                                          length,
                                          CURF_FFT_FORWARD,
                                          stream,
                                          &error) == CURF_SUCCESS,
                  error.message);
          check(cudaStreamSynchronize(stream));
          ok(plan.close());
          for (int p = 0; p < batch; ++p) {
            long double absolute_sum = 1;
            for (int k = 0; k < n; ++k) absolute_sum += std::abs(expected_input[p * n + k]);
            for (int j = 0; j < length; ++j) {
              Wide checked_dft{}, simulator_dft{};
              for (int k = 0; k < n; ++k) {
                const auto coefficient = expected_input[p * n + k];
                const auto radians_per_bin = 2 * pi * (k - n / 2) / length;
                checked_dft +=
                    coefficient * std::polar(1.0L, radians_per_bin * (j - (length - 1) / 2.0L));
                simulator_dft += coefficient * std::polar(1.0L, radians_per_bin * (j - length / 2));
              }
              const auto a = canonical[p * length + j];
              const auto b = profiles[p * length + j];
              require(std::abs(Wide(a.real(), a.imag()) - checked_dft) <= 2e-12L * absolute_sum,
                      "imported compression disagrees with independent DFT");
              if (std::abs(Wide(b.real(), b.imag()) - simulator_dft) > 2e-6L * absolute_sum)
                std::fprintf(stderr,
                             "N=%d F=%d row=%d bin=%d native error=%.9Lg\n",
                             n,
                             length,
                             p,
                             j,
                             std::abs(Wide(b.real(), b.imag()) - simulator_dft));
              require(std::abs(Wide(b.real(), b.imag()) - simulator_dft) <= 2e-6L * absolute_sum,
                      "native compression disagrees with simulator DFT");
            }
          }
        }
      }
    }
  }

  long double distance(const std::array<long double, 3>& sensor, long double x) {
    return std::sqrt((sensor[0] - x) * (sensor[0] - x) + sensor[1] * sensor[1] +
                     sensor[2] * sensor[2]);
  }

  void anchored_continuation(cudaStream_t stream) {
    namespace bp = native::backprojection;
    constexpr int pulse_count = 5, batch_size = 2, bins = 32;
    constexpr double frequency_hz = 1e9, scale = 1.0 / pulse_count;
    Buffer<c64> profiles(batch_size * bins, stream), image(1, stream);
    Buffer<c128> accumulator(1, stream);
    Buffer<double> tx(3 * pulse_count, stream), rx(3 * pulse_count, stream),
        srp(3 * pulse_count, stream);
    for (int pulse = 0; pulse < pulse_count; ++pulse) {
      tx[3 * pulse] = -20 + pulse;
      rx[3 * pulse] = 35 + 2 * pulse;
      srp[3 * pulse] = 0.125 * (pulse + 1);
      tx[3 * pulse + 1] = rx[3 * pulse + 1] = srp[3 * pulse + 1] = 0;
      tx[3 * pulse + 2] = 100;
      rx[3 * pulse + 2] = 120;
      srp[3 * pulse + 2] = 0;
    }

    bp::Grid grid{{1, 0, 0}, {0, 1, 0}, 1, 1, 1, 1, 1, bins, frequency_hz, 1e9, scale, 0, 0};
    accumulator[0] = {};
    Wide expected{};
    for (int first = 0; first < pulse_count; first += batch_size) {
      // Poison the unused row of the final batch. Geometry always uses the
      // absolute pulse number, while profile rows are local to this batch.
      std::fill_n(profiles.data(), batch_size * bins, c64{999, 999});
      grid.first_pulse = first;
      grid.pulse_count = std::min(batch_size, pulse_count - first);
      for (int row = 0; row < grid.pulse_count; ++row) {
        const int pulse = first + row;
        const c64 value{static_cast<float>(pulse + 1), -0.25f * pulse};
        std::fill_n(profiles.data() + row * bins, bins, value);
        const std::array<long double, 3> tx_position{tx[3 * pulse], 0, tx[3 * pulse + 2]},
            rx_position{rx[3 * pulse], 0, rx[3 * pulse + 2]};
        const long double reference_x = srp[3 * pulse];
        const long double path = distance(tx_position, 0) - distance(tx_position, reference_x) +
                                 distance(rx_position, 0) - distance(rx_position, reference_x);
        expected += Wide(value.real(), value.imag()) *
                    std::polar(1.0L, 2 * pi * frequency_hz * path / 299792458.0L);
      }
      ok(bp::backproject_anchored(stream,
                                  profiles.data(),
                                  tx.data(),
                                  rx.data(),
                                  srp.data(),
                                  grid,
                                  accumulator.data(),
                                  image.data()));
      check(cudaStreamSynchronize(stream));
      const c128 sum = accumulator[0];
      require(std::abs(Wide(sum.real(), sum.imag()) - expected) < 2e-12L,
              "Native anchored accumulator disagrees with the independent partial sum");
      const c64 published{static_cast<float>(sum.real() * scale),
                          static_cast<float>(sum.imag() * scale)};
      require(image[0] == published,
              "Native anchored partial image must use full-collection scale");
    }
  }

  void bistatic_exception(cudaStream_t stream) {
    constexpr int samples = 3, pixels = 2;
    Buffer<c64> history(samples, stream), matched(samples, stream), image(pixels, stream);
    // With odd length, checked and simulator range axes coincide.
    constexpr int profile_length = 33;
    Buffer<c64> profiles(profile_length, stream), imported_image(pixels, stream),
        anchored_image(pixels, stream);
    Buffer<c128> anchored_sum(pixels, stream);
    Buffer<double> antenna(3, stream);
    Buffer<double> tx(3, stream), rx(3, stream), srp(3, stream), frequency(samples, stream),
        pulses(1, stream), state(4 * pixels, stream);
    for (int i = 0; i < samples; ++i) {
      history[i] = matched[i] = {1, 0};
      frequency[i] = 1;
    }
    pulses[0] = 1;
    for (int i = 0; i < 3; ++i) {
      tx[i] = i == 0 ? -50 : i == 2 ? 100 : 0;
      rx[i] = i == 0 ? 50 : i == 2 ? 100 : 0;
      srp[i] = 0;
    }
    native::ImageGrid
        grid{{1, 0, 0}, {0, 1, 0}, 10, 1, 1e9, 1e6, 1.0 / samples, pixels, 1, samples, 0, 1, {}};
    std::int64_t history_shape[]{1, samples}, profile_shape[]{1, profile_length},
        position_shape[]{1, 3}, image_shape[]{1, pixels};
    DLTensor input{history.data(),
                   {kDLCUDAManaged, 0},
                   2,
                   {kDLComplex, 64, 1},
                   history_shape,
                   nullptr,
                   0};
    DLTensor profile{profiles.data(),
                     {kDLCUDAManaged, 0},
                     2,
                     {kDLComplex, 64, 1},
                     profile_shape,
                     nullptr,
                     0};
    DLTensor positions{antenna.data(),
                       {kDLCUDAManaged, 0},
                       2,
                       {kDLFloat, 64, 1},
                       position_shape,
                       nullptr,
                       0};
    DLTensor references{srp.data(),
                        {kDLCUDAManaged, 0},
                        2,
                        {kDLFloat, 64, 1},
                        position_shape,
                        nullptr,
                        0};
    DLTensor output{imported_image.data(),
                    {kDLCUDAManaged, 0},
                    2,
                    {kDLComplex, 64, 1},
                    image_shape,
                    nullptr,
                    0};
    curf_image_grid imported_grid{};
    imported_grid.frame.frame_type = CURF_COORDINATE_FRAME_SCENE_LOCAL;
    imported_grid.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
    imported_grid.row_step_m[1] = 1;
    imported_grid.column_step_m[0] = 10;
    imported_grid.rows = 1;
    imported_grid.columns = pixels;
    curf_sar_range_profile_sampling sampling{};
    require(curf_derive_sar_range_sampling(&sampling, 1e9, 1e6, samples, profile_length, nullptr) ==
                CURF_SUCCESS,
            "derive imported sampling");
    require(curf_sar_range_compress(&input,
                                    nullptr,
                                    &profile,
                                    nullptr,
                                    profile_length,
                                    CURF_FFT_FORWARD,
                                    stream,
                                    nullptr) == CURF_SUCCESS,
            "prepare imported profile for formation comparison");
    check(cudaStreamSynchronize(stream));
    for (const bool monostatic : {true, false}) {
      if (monostatic)
        rx[0] = tx[0];
      else
        rx[0] = 50;
      for (int i = 0; i < 4 * pixels; ++i) state[i] = 0;
      ok(native::refocus(1,
                         stream,
                         history.data(),
                         tx.data(),
                         rx.data(),
                         srp.data(),
                         frequency.data(),
                         pulses.data(),
                         matched.data(),
                         grid,
                         image.data(),
                         state.data()));
      check(cudaStreamSynchronize(stream));
      const std::array<long double, 3> tx_pos{tx[0], tx[1], tx[2]}, rx_pos{rx[0], rx[1], rx[2]};
      const std::array<long double, 3> midpoint{(tx[0] + rx[0]) / 2, 0, 100};
      for (int i = 0; i < 3; ++i) antenna[i] = static_cast<double>(midpoint[i]);
      // The checked Double route uses the origin supplied by imported range compression.
      require(curf_backproject(&profile,
                               &positions,
                               &references,
                               nullptr,
                               &imported_grid,
                               &output,
                               sampling.range_spacing_m,
                               sampling.range_origin_m,
                               sampling.phase_reference_frequency_hz,
                               CURF_BACKPROJECTION_DIRECT_FP64,
                               stream,
                               nullptr) == CURF_SUCCESS,
              "imported effective-centre image");
      check(cudaStreamSynchronize(stream));
      // Exercise native anchored formation on a finer grid that satisfies its locality
      // admission. The non-reference pixel is the block anchor on this 1x2 grid.
      constexpr double step = .5;
      const native::backprojection::Grid anchored_grid{{1, 0, 0},
                                                       {0, 1, 0},
                                                       step,
                                                       1,
                                                       pixels,
                                                       1,
                                                       samples,
                                                       profile_length,
                                                       sampling.phase_reference_frequency_hz,
                                                       299792458.0 / (2 * sampling.range_spacing_m),
                                                       1.0 / samples,
                                                       0,
                                                       1};
      for (int i = 0; i < pixels; ++i) anchored_sum[i] = {};
      ok(native::backprojection::backproject_anchored(stream,
                                                      profiles.data(),
                                                      tx.data(),
                                                      rx.data(),
                                                      srp.data(),
                                                      anchored_grid,
                                                      anchored_sum.data(),
                                                      anchored_image.data()));
      check(cudaStreamSynchronize(stream));
      const auto anchor_path = distance(tx_pos, step) - distance(tx_pos, 0) +
                               distance(rx_pos, step) - distance(rx_pos, 0);
      Wide anchor_expected{};
      for (int k = 0; k < samples; ++k)
        anchor_expected +=
            std::polar(1.0L / samples, 2 * pi * (1e9L + k * 1e6L) * anchor_path / 299792458.0L);
      const auto interpolation_bound = 1 - std::cos(pi * (samples / 2) / profile_length);
      require(std::abs(Wide(anchored_image[1].real(), anchored_image[1].imag()) -
                       anchor_expected) <= interpolation_bound + 2e-6L,
              "Native anchored formation disagrees with the independent frequency sum");
      require(std::abs(Wide(anchored_image[0].real(), anchored_image[0].imag()) - Wide(1, 0)) <=
                  interpolation_bound + 2e-6L,
              "Native anchored formation disagrees away from its anchor");
      const auto exact_path =
          distance(tx_pos, 10) - distance(tx_pos, 0) + distance(rx_pos, 10) - distance(rx_pos, 0);
      const auto midpoint_path = 2 * (distance(midpoint, 10) - distance(midpoint, 0));
      Wide expected{}, approximation{};
      for (int k = 0; k < samples; ++k) {
        const auto f = 1e9L + k * 1e6L;
        expected += std::polar(1.0L / samples, 2 * pi * f * exact_path / 299792458.0L);
        approximation += std::polar(1.0L / samples, 2 * pi * f * midpoint_path / 299792458.0L);
      }
      require(std::abs(Wide(image[1].real(), image[1].imag()) - expected) <= 2e-6L,
              "separate-Tx/Rx formation disagrees with independent path oracle");
      const Wide imported = Wide(imported_image[1].real(), imported_image[1].imag()) /
                            static_cast<long double>(samples);
      require(std::abs(imported - approximation) <= interpolation_bound + 1e-4L,
              "imported formation disagrees with its effective-centre oracle");
      if (monostatic)
        require(std::abs(imported - expected) <= interpolation_bound + 1e-4L,
                "imported and native monostatic paths disagree");
      else {
        require(std::abs(expected - approximation) > 0.1L,
                "bistatic exception lacks numerical evidence");
        require(std::abs(imported - expected) > 0.09L,
                "imported effective centre unexpectedly preserves bistatic phase");
      }
    }
  }
}  // namespace

int main() {
  try {
    Stream stream;
    compression_guards(stream.value);
    compression(stream.value);
    bistatic_exception(stream.value);
    anchored_continuation(stream.value);
    std::puts("DSP SAR contracts and bistatic exception: PASS");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
