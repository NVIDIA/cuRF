// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <curf/features.h>
#include <curf/signal/sar.h>
#include <matx.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "sar/two_leg/plan.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using curf_test::Buffer;
  using curf_test::check;
  using curf_test::L;
  using curf_test::pi;
  using curf_test::polar;
  using curf_test::require;
  using curf_test::speed;
  using curf_test::Z;
  using Complex = cuda::std::complex<float>;
  using Layout = cuda::std::array<matx::index_t, 2>;
  using Compute = matx::SarBpComputeType;
  constexpr double frequency = 9.6e9, spacing = .25;

  struct Fixture {
    const char* name;
    int side, pulses, bins;
    double standoff, base, height;
    bool crop = false, weighted_strided = false, size_sweep = false;
  };

  struct ReferencePixel {
    int row, column;
    Z value{};
    L mass = 0;
  };

  struct Route {
    std::string name;
    std::function<void()> submit;
    const std::vector<ReferencePixel>* oracle = nullptr;
    bool image_reference = false;
    L worst_error = 0;
    double image_nrmse = 0;
    std::vector<float> device_ms;
    std::vector<double> completion_ms, submission_ms;
    double first_completion_ms = 0;
  };

  template <typename T>
  auto compact_view(Buffer<T>& buffer, Layout shape) {
    return matx::detail::tensor_impl_t<T, 2>(buffer.data, shape);
  }

  using Point = std::array<L, 3>;
  constexpr int native_bins = 1024, frequencies = 9, pulse_batch = 16;
  constexpr double rf_step = static_cast<double>(speed) / (2 * native_bins * spacing);
  constexpr double first_rf = frequency - (frequencies / 2) * rf_step;
  constexpr double minimum_leg_range = 10000;

  Point point_at(const double* values, int row) {
    return {values[row * 3], values[row * 3 + 1], values[row * 3 + 2]};
  }

  Complex synthetic_sample(int pulse, int bin) {
    const float amplitude = 1 + .1f * std::cos(.13f * bin + .17f * pulse);
    const float phase = .08f * bin + .013f * pulse;
    return {amplitude * std::cos(phase), amplitude * std::sin(phase)};
  }

  // Each accumulator receives one pulse and its one-way-equivalent range offset.
  template <typename Integrate>
  std::vector<ReferencePixel> sample_pixels(int side,
                                            int pulses,
                                            Buffer<double3>& pixels,
                                            const double* transmit,
                                            const double* references,
                                            const double* receive,
                                            Integrate integrate) {
    std::vector<ReferencePixel> oracle;
    for (int y = 0; y <= 8; ++y)
      for (int x = 0; x <= 8; ++x) {
        // Offset the interior lattice so ECEF rounding cannot hide between
        // samples aligned with the float coordinate spacing.
        const int row = y * (side - 1) / 8 + (side > 16 && y > 0 && y < 8 ? x % 3 : 0);
        const int column = x * (side - 1) / 8 + (side > 16 && x > 0 && x < 8 ? y % 3 : 0);
        ReferencePixel entry{row, column};
        const auto pixel = pixels[entry.row * side + entry.column];
        const Point target{pixel.x, pixel.y, pixel.z};
        for (int p = 0; p < pulses; ++p) {
          const Point reference = point_at(references, p);
          const Point tx = point_at(transmit, p);
          L delta = curf_test::distance(tx, target) - curf_test::distance(tx, reference);
          if (receive) {
            const Point rx = point_at(receive, p);
            delta =
                (delta + curf_test::distance(rx, target) - curf_test::distance(rx, reference)) / 2;
          }
          integrate(entry, p, delta);
        }
        oracle.push_back(entry);
      }
    return oracle;
  }

  void require_native(curf::Status status) { require(curf::is_ok(status), status.message); }

  // Execute the simulator's native formation chains with preallocated stage resources.
  class NativeTwoLeg {
   public:
    NativeTwoLeg(int side,
                 int pulses,
                 double pixel_spacing,
                 const curf_image_grid& grid,
                 const double* transmit,
                 const double* receive,
                 const double* references,
                 cudaStream_t stream)
        : side_(side),
          pulses_(pulses),
          pixel_spacing_(pixel_spacing),
          stream_(stream),
          tx_(pulses * 3),
          rx_(pulses * 3),
          srp_(pulses * 3),
          history_(pulses * frequencies),
          matched_(frequencies),
          frequency_weights_(frequencies),
          pulse_weights_(pulses),
          exact_state_(4 * side * side),
          anchored_state_(side * side),
          spectra_(pulse_batch * native_bins),
          profile_(pulse_batch * native_bins) {
      for (int p = 0; p < pulses; ++p) {
        pulse_weights_[p] = 1;
        for (int axis = 0; axis < 3; ++axis) {
          const auto index = p * 3 + axis;
          tx_[index] = transmit[index] - grid.origin_m[axis];
          rx_[index] = receive[index] - grid.origin_m[axis];
          srp_[index] = references[index] - grid.origin_m[axis];
        }
        for (int k = 0; k < frequencies; ++k)
          history_[p * frequencies + k] = synthetic_sample(p, k);
      }
      for (int k = 0; k < frequencies; ++k) {
        frequency_weights_[k] = 1;
        matched_[k] = {1, 0};
      }
      try {
        require_native(plan_.make(native_bins, pulse_batch));
        workspace_ = std::make_unique<Buffer<std::byte>>(plan_.workspace_bytes);
        require_native(plan_.attach(workspace_->data, stream));
      } catch (...) {
        if (!curf::is_ok(plan_.close())) (void)workspace_.release();
        throw;
      }
    }

    ~NativeTwoLeg() {
      if (cudaStreamSynchronize(stream_) != cudaSuccess || !curf::is_ok(plan_.close()))
        (void)workspace_.release();
    }

    void exact(Complex* image) {
      namespace sar = curf::scene::detail;
      const sar::ImageGrid grid{{1, 0, 0},
                                {0, 1, 0},
                                pixel_spacing_,
                                pixel_spacing_,
                                first_rf,
                                rf_step,
                                1,
                                side_,
                                side_,
                                frequencies,
                                0,
                                pulses_,
                                {}};
      check(cudaMemsetAsync(exact_state_.data, 0, exact_state_.size * sizeof(double), stream_));
      const auto blocks = static_cast<unsigned>(std::min((side_ * side_ + 127) / 128, 65535));
      require_native(sar::refocus(blocks,
                                  stream_,
                                  history_.data,
                                  tx_.data,
                                  rx_.data,
                                  srp_.data,
                                  frequency_weights_.data,
                                  pulse_weights_.data,
                                  matched_.data,
                                  grid,
                                  image,
                                  exact_state_.data));
    }

    void anchored(Complex* image) {
      namespace bp = curf::scene::detail::backprojection;
      check(cudaMemsetAsync(anchored_state_.data,
                            0,
                            anchored_state_.size * sizeof(curf::c128),
                            stream_));
      for (int first = 0; first < pulses_; first += pulse_batch) {
        const bp::Grid grid{{1, 0, 0},
                            {0, 1, 0},
                            pixel_spacing_,
                            pixel_spacing_,
                            side_,
                            side_,
                            frequencies,
                            native_bins,
                            frequency,
                            static_cast<double>(speed) / (2 * spacing),
                            1,
                            first,
                            std::min(pulse_batch, pulses_ - first)};
        require_native(bp::compress_range_profiles(stream_,
                                                   history_.data,
                                                   pulse_weights_.data,
                                                   frequency_weights_.data,
                                                   matched_.data,
                                                   {},
                                                   first_rf,
                                                   rf_step,
                                                   grid,
                                                   pulse_batch,
                                                   spectra_.data,
                                                   profile_.data,
                                                   &plan_,
                                                   bp::Plan::inverse_callback));
        require_native(bp::backproject_anchored(stream_,
                                                profile_.data,
                                                tx_.data,
                                                rx_.data,
                                                srp_.data,
                                                grid,
                                                anchored_state_.data,
                                                image));
      }
    }

   private:
    int side_, pulses_;
    double pixel_spacing_;
    cudaStream_t stream_;
    Buffer<double> tx_, rx_, srp_;
    Buffer<Complex> history_, matched_;
    Buffer<double> frequency_weights_, pulse_weights_, exact_state_;
    Buffer<curf::c128> anchored_state_, spectra_;
    Buffer<Complex> profile_;
    curf::scene::detail::backprojection::Plan plan_;
    std::unique_ptr<Buffer<std::byte>> workspace_;
  };

  void benchmark(const Fixture& fixture, cudaStream_t stream, int trials, bool focused) {
    const auto& [name, side, pulses, bins, standoff, base, height, crop, weighted, size_sweep] =
        fixture;
    const double pixel_spacing = size_sweep ? 128.0 / side : .25;
    const std::int64_t bin_stride = weighted ? 2 : 1;
    const std::int64_t pulse_stride = bins * bin_stride + (weighted ? 3 : 0);
    const double origin = -static_cast<double>(bins / 2) * spacing + (crop ? 3.125 : 0);
    // Upstream evaluates bins relative to (K-1)/2. Shift its reference range
    // and restore the common carrier phase for an even-length or cropped profile.
    const double bias = origin + (bins - 1) * .5 * spacing;
    const L carrier = 4 * pi * frequency / speed;
    const Z correction = polar(carrier * bias);
    Buffer<Complex> profiles(pulses * pulse_stride), image(side * side);
    Buffer<Complex> packed(weighted ? pulses * bins : 0);
    Buffer<double> positions(pulses * 3), references(pulses * 3), ranges(pulses);
    Buffer<float> weights(pulses);
    Buffer<double> transmit(size_sweep ? pulses * 3 : 0), receive(size_sweep ? pulses * 3 : 0);
    Buffer<double3> pixels(side * side);
    const curf::coordinates::CoordinateFrame frame(
        base ? curf::coordinates::CoordinateFrameType::ecef
             : curf::coordinates::CoordinateFrameType::scene_local,
        curf::coordinates::Ellipsoid::wgs84);
    const curf::coordinates::ImageGrid grid(
        frame,
        {base - side / 2 * pixel_spacing, -side / 2 * pixel_spacing, height},
        {0, pixel_spacing, 0},
        {pixel_spacing, 0, 0},
        side,
        side);
    for (int row = 0; row < side; ++row)
      for (int column = 0; column < side; ++column) {
        const auto point = grid.position(row, column);
        pixels[row * side + column] = {point[0], point[1], point[2]};
      }
    // Prepare odd-length profiles on the same delay grid as the simulator's even FFT.
    // The extra periodic endpoint keeps the MatX half-bin convention out of the sweep.
    std::vector<Z> phases(size_sweep ? bins * frequencies : 0);
    if (size_sweep) {
      for (int b = 0; b < bins; ++b)
        for (int k = 0; k < frequencies; ++k)
          phases[b * frequencies + k] =
              polar(2 * pi * (k - frequencies / 2) * (b - bins / 2) / native_bins);
    }
    for (int p = 0; p < pulses; ++p) {
      const double x = .9 * standoff + .125 * (p % 3), y = .25 * (p % 31 - 15);
      const double z = height + .45 * standoff;
      positions[p * 3] = base + x;
      positions[p * 3 + 1] = y;
      positions[p * 3 + 2] = z;
      references[p * 3] = base;
      references[p * 3 + 2] = height;
      ranges[p] = std::hypot(positions[p * 3] - base, y, z - height) + bias;
      weights[p] = weighted ? .5f + (p % 9) * .125f : 1;
      if (size_sweep) {
        for (int axis = 0; axis < 3; ++axis) {
          const auto index = p * 3 + axis;
          const double offset = axis == 1 ? 250 : 0;
          transmit[index] = positions[index] - offset;
          receive[index] = positions[index] + offset;
        }
      }
      std::array<Z, frequencies> coefficients{};
      if (size_sweep)
        for (int k = 0; k < frequencies; ++k) {
          const auto sample = synthetic_sample(p, k);
          coefficients[k] = Z(sample.real(), sample.imag());
        }
      for (int b = 0; b < bins; ++b) {
        Complex value = synthetic_sample(p, b);
        if (size_sweep) {
          Z sum{};
          for (int k = 0; k < frequencies; ++k)
            sum += coefficients[k] * phases[b * frequencies + k];
          value = {static_cast<float>(sum.real()), static_cast<float>(sum.imag())};
        }
        profiles[p * pulse_stride + b * bin_stride] = value;
      }
    }

    const auto profile_sum = [&](ReferencePixel& entry, int p, L delta) {
      const L bin = (delta - origin) / spacing;
      if (bin < 0 || bin >= bins - 1) return;
      const auto lower = static_cast<int>(bin);
      const L alpha = bin - lower;
      const auto a = profiles[p * pulse_stride + lower * bin_stride];
      const auto b = profiles[p * pulse_stride + (lower + 1) * bin_stride];
      const Z sample = ((1 - alpha) * Z(a.real(), a.imag()) + alpha * Z(b.real(), b.imag())) *
                       static_cast<L>(weights[p]);
      entry.value += sample * polar(carrier * delta);
      entry.mass += std::abs(sample);
    };
    const auto oracle =
        sample_pixels(side, pulses, pixels, positions.data, references.data, nullptr, profile_sum);

    // The checked C API sees the same payloads as upstream MatX.
    std::int64_t profile_shape[]{pulses, bins}, profile_strides[]{pulse_stride, bin_stride};
    std::int64_t geometry_shape[]{pulses, 3}, output_shape[]{side, side}, weight_shape[]{pulses};
    constexpr DLDevice device{kDLCUDAManaged, 0};
    constexpr DLDataType c64{kDLComplex, 64, 1}, f64{kDLFloat, 64, 1}, f32{kDLFloat, 32, 1};
    const DLTensor input{profiles.data, device, 2, c64, profile_shape, profile_strides, 0},
        tx{positions.data, device, 2, f64, geometry_shape, nullptr, 0},
        reference{references.data, device, 2, f64, geometry_shape, nullptr, 0},
        output{image.data, device, 2, c64, output_shape, nullptr, 0},
        pulse_weights{weights.data, device, 1, f32, weight_shape, nullptr, 0};

    const auto submit_checked = [&](curf_backprojection_backend id, curf_error* error) {
      return curf_backproject(&input,
                              &tx,
                              &reference,
                              weighted ? &pulse_weights : nullptr,
                              &grid.c_record(),
                              &output,
                              spacing,
                              origin,
                              frequency,
                              id,
                              stream,
                              error);
    };
    std::vector<Route> routes;
    struct CheckedBackend {
      curf_backprojection_backend selector;
      const char* id;
      bool experimental = false;
    };
    constexpr std::array checked_backends{
        CheckedBackend{CURF_BACKPROJECTION_DIRECT_FP64, "direct_fp64"},
        CheckedBackend{CURF_BACKPROJECTION_DIRECT_MIXED, "direct_mixed"},
        CheckedBackend{CURF_BACKPROJECTION_DIRECT_FP64_PHASE_LUT, "direct_fp64_phase_lut"},
        CheckedBackend{CURF_BACKPROJECTION_DIRECT_MIXED_PHASE_LUT, "direct_mixed_phase_lut"},
        CheckedBackend{CURF_BACKPROJECTION_DIRECT_FP32, "direct_fp32"},
        CheckedBackend{CURF_BACKPROJECTION_DIRECT_FP32_PHASE_LUT, "direct_fp32_phase_lut"},
        CheckedBackend{CURF_BACKPROJECTION_DIRECT_COMPENSATED_PHASE_LUT,
                       "direct_compensated_phase_lut"},
        CheckedBackend{CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST, "block_taylor_fast"},
        CheckedBackend{CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED,
                       "block_taylor_expanded_fused",
                       true},
        CheckedBackend{CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED_PHASE_LUT_VECTORIZED,
                       "block_taylor_expanded_fused_phase_lut_vectorized",
                       true},
    };
    for (const auto& backend : checked_backends) {
      const auto id = backend.selector;
      if (backend.experimental && !CURF_HAS_EXPERIMENTAL_BACKPROJECTION) {
        require(submit_checked(id, nullptr) == CURF_ERROR_NOT_SUPPORTED,
                "Expected disabled experimental backend to reject this workload");
        std::printf("%s,%s,unsupported,,,,,,,,\n", name, backend.id);
        continue;
      }
      routes.push_back({backend.id,
                        [&, id] {
                          curf_error error = CURF_ERROR_INIT;
                          const auto status = submit_checked(id, &error);
                          curf_test::c_success(status, error);
                        },
                        nullptr,
                        false});
    }

    const auto add_checked_options = [&](const char* label, curf_midpoint_height_mode z) {
      routes.push_back({label, [&, z] {
                          const curf_midpoint_options options{CURF_MIDPOINT_TAYLOR_FAST,
                                                              CURF_MIDPOINT_PHASE_LUT,
                                                              CURF_MIDPOINT_TAYLOR_THIRD_ORDER,
                                                              z};
                          curf_error error = CURF_ERROR_INIT;
                          const auto status = curf_backproject_with_midpoint_options(
                              &input,
                              &tx,
                              &reference,
                              weighted ? &pulse_weights : nullptr,
                              &grid.c_record(),
                              &output,
                              spacing,
                              origin,
                              frequency,
                              &options,
                              stream,
                              &error);
                          curf_test::c_success(status, error);
                        }});
    };
    add_checked_options("block_taylor_fast_third_order", CURF_MIDPOINT_HEIGHT_VARIABLE);
    add_checked_options(height == 0 ? "block_taylor_fast_third_order_zero_z"
                                    : "block_taylor_fast_third_order_fixed_z",
                        height == 0 ? CURF_MIDPOINT_HEIGHT_ZERO : CURF_MIDPOINT_HEIGHT_FIXED);

    const auto shape = Layout{pulses, bins};
    const matx::detail::tensor_impl_t<Complex, 2> samples(profiles.data,
                                                          Layout{pulses, bins},
                                                          Layout{pulse_stride, bin_stride});
    const auto antenna = compact_view(positions, Layout{pulses, 3});
    const auto voxels = compact_view(pixels, Layout{side, side});
    auto result = compact_view(image, Layout{side, side});
    const auto zero = matx::zeros<Complex>(Layout{side, side});
    const matx::detail::tensor_impl_t<double, 1> reference_ranges(
        ranges.data,
        cuda::std::array<matx::index_t, 1>{pulses});
    const auto upstream = [&]<typename... Properties>(Compute compute, bool lut) {
      const matx::SarBpParams params{
          compute,
          lut ? matx::SarBpFeature::PhaseLUTOptimization : matx::SarBpFeature::None,
          frequency,
          spacing};
      const auto launch = [&](auto source) {
        const auto op =
            matx::experimental::sar_bp(zero, source, antenna, voxels, reference_ranges, params);
        (result = op.template props<Properties...>()).run(stream);
      };
      if (weighted) {
        auto packed_samples = compact_view(packed, shape);
        const matx::detail::tensor_impl_t<float, 1> taper(
            weights.data,
            cuda::std::array<matx::index_t, 1>{pulses});
        (packed_samples = samples * matx::clone<2>(taper, {matx::matxKeepDim, bins})).run(stream);
        launch(packed_samples);
      } else {
        launch(samples);
      }
      if (bias != 0)
        (result = result * Complex(static_cast<float>(correction.real()),
                                   static_cast<float>(correction.imag())))
            .run(stream);
      check(cudaGetLastError());
    };
    const auto add = [&](const char* label, Compute compute, bool lut) {
      routes.push_back({label, [&, compute, lut] { upstream(compute, lut); }});
    };
    // Use the same upstream FP64 reference in the before and after binaries.
    routes.insert(routes.begin(),
                  {"matx_double", [&] { upstream(Compute::Double, false); }, nullptr, true});
    add("matx_double_lut", Compute::Double, true);
    add("matx_mixed", Compute::Mixed, false);
    add("matx_mixed_lut", Compute::Mixed, true);
    add("matx_float", Compute::Float, false);
    add("matx_float_lut", Compute::Float, true);
    add("matx_floatfloat_lut", Compute::FloatFloat, true);
    add("matx_taylor2", Compute::TaylorFast, true);
    routes.push_back({"matx_taylor3", [&] {
                        upstream.template operator()<matx::PropSarBpTaylorFastAddThirdOrder>(
                            Compute::TaylorFast,
                            true);
                      }});
    routes.push_back(
        {height == 0 ? "matx_taylor3_zero_z" : "matx_taylor3_fixed_z", [&] {
           if (height == 0)
             upstream.template operator()<matx::PropSarBpTaylorFastAddThirdOrder,
                                          matx::PropSarBpPixelZIsZero>(Compute::TaylorFast, true);
           else
             upstream.template operator()<matx::PropSarBpTaylorFastAddThirdOrder,
                                          matx::PropSarBpPixelZIsFixed>(Compute::TaylorFast, true);
         }});

    // Exercise explicit legs with the same profile payload and 500 m of Tx/Rx separation.
    const DLTensor tx_view{transmit.data, device, 2, f64, geometry_shape, nullptr, 0};
    const DLTensor rx_view{receive.data, device, 2, f64, geometry_shape, nullptr, 0};
    std::vector<ReferencePixel> txrx_oracle, frequency_oracle;
    std::unique_ptr<NativeTwoLeg> native;
    if (size_sweep) {
      txrx_oracle = sample_pixels(side,
                                  pulses,
                                  pixels,
                                  transmit.data,
                                  references.data,
                                  receive.data,
                                  profile_sum);
      for (const auto id :
           {CURF_BACKPROJECTION_DIRECT_FP64, CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64}) {
        routes.push_back({id == CURF_BACKPROJECTION_DIRECT_FP64 ? "explicit_tx_rx_direct_fp64"
                                                                : "block_taylor_two_leg_fp64",
                          [&, id] {
                            const curf_backprojection_config config{
                                CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                id,
                                id == CURF_BACKPROJECTION_DIRECT_FP64 ? 0.0 : minimum_leg_range};
                            curf_error error = CURF_ERROR_INIT;
                            const auto status = curf_backproject_configured(&input,
                                                                            &tx_view,
                                                                            &rx_view,
                                                                            &reference,
                                                                            nullptr,
                                                                            &grid.c_record(),
                                                                            &output,
                                                                            spacing,
                                                                            origin,
                                                                            frequency,
                                                                            &config,
                                                                            stream,
                                                                            &error);
                            curf_test::c_success(status, error);
                          },
                          &txrx_oracle,
                          id == CURF_BACKPROJECTION_DIRECT_FP64});
      }

      const auto frequency_sum = [&](ReferencePixel& entry, int p, L delta) {
        for (int k = 0; k < frequencies; ++k) {
          const auto sample = synthetic_sample(p, k);
          const Z value(sample.real(), sample.imag());
          const L rf = first_rf + static_cast<L>(k) * rf_step;
          entry.value += value * polar(4 * pi * rf * delta / speed);
          entry.mass += std::abs(value);
        }
      };
      frequency_oracle = sample_pixels(side,
                                       pulses,
                                       pixels,
                                       transmit.data,
                                       references.data,
                                       receive.data,
                                       frequency_sum);
      native = std::make_unique<NativeTwoLeg>(side,
                                              pulses,
                                              pixel_spacing,
                                              grid.c_record(),
                                              transmit.data,
                                              receive.data,
                                              references.data,
                                              stream);
      routes.push_back({"sim_exact", [&] { native->exact(image.data); }, &frequency_oracle, true});
      routes.push_back(
          {"sim_backprojection", [&] { native->anchored(image.data); }, &frequency_oracle});
    }

    if (focused) {
      std::erase_if(routes, [](const Route& route) {
        return !route.image_reference && route.name != "direct_fp64" &&
               route.name != "direct_mixed" && route.name != "block_taylor_fast" &&
               route.name != "block_taylor_fast_third_order" &&
               route.name != "block_taylor_two_leg_fp64" && route.name != "sim_backprojection";
      });
    }

    Buffer<Complex> baseline(image.size);
    Buffer<double> norm_squared(1);
    const auto reference_image = compact_view(baseline, Layout{side, side});
    matx::detail::tensor_impl_t<double, 0> energy(norm_squared.data,
                                                  cuda::std::array<matx::index_t, 0>{});
    const auto squared_norm = [&](auto values) {
      const auto real = matx::as_type<double>(matx::real(values));
      const auto imaginary = matx::as_type<double>(matx::imag(values));
      (energy = matx::sum(real * real + imaginary * imaginary)).run(stream);
      check(cudaStreamSynchronize(stream));
      return norm_squared[0];
    };
    double reference_energy = 0;
    for (auto& route : routes) {
      const auto first_start = std::chrono::steady_clock::now();
      route.submit();
      check(cudaStreamSynchronize(stream));
      route.first_completion_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - first_start)
              .count();
      for (const auto& point : (route.oracle ? *route.oracle : oracle)) {
        const auto actual = image[point.row * side + point.column];
        const L error =
            std::abs(Z(actual.real(), actual.imag()) - point.value) / std::max<L>(1, point.mass);
        require(std::isfinite(error), "Nonfinite benchmark output");
        route.worst_error = std::max(route.worst_error, error);
      }
      {
        if (route.image_reference) {
          check(cudaMemcpyAsync(baseline.data,
                                image.data,
                                image.size * sizeof(Complex),
                                cudaMemcpyDeviceToDevice,
                                stream));
          reference_energy = squared_norm(reference_image);
          require(std::isfinite(reference_energy) && reference_energy > 0,
                  "Invalid reference image energy");
        } else {
          const auto difference =
              matx::as_type<curf::c128>(result) - matx::as_type<curf::c128>(reference_image);
          route.image_nrmse = std::sqrt(squared_norm(difference) / reference_energy);
          require(std::isfinite(route.image_nrmse), "Nonfinite image NRMSE");
        }
      }
      route.submit();
      check(cudaStreamSynchronize(stream));
    }

    cudaEvent_t start{}, finish{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&finish));
    for (int round = 0; round < trials; ++round) {
      for (std::size_t i = 0; i < routes.size(); ++i) {
        auto& route = routes[round % 2 ? routes.size() - i - 1 : i];
        const auto begin = std::chrono::steady_clock::now();
        check(cudaEventRecord(start, stream));
        const auto submit_start = std::chrono::steady_clock::now();
        route.submit();
        const auto submitted = std::chrono::steady_clock::now();
        route.submission_ms.push_back(
            std::chrono::duration<double, std::milli>(submitted - submit_start).count());
        check(cudaEventRecord(finish, stream));
        check(cudaEventSynchronize(finish));
        const auto elapsed = std::chrono::steady_clock::now() - begin;
        float device_ms = 0;
        check(cudaEventElapsedTime(&device_ms, start, finish));
        route.device_ms.push_back(device_ms);
        route.completion_ms.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
      }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(finish));
    for (auto& route : routes) {
      std::sort(route.device_ms.begin(), route.device_ms.end());
      std::sort(route.completion_ms.begin(), route.completion_ms.end());
      std::sort(route.submission_ms.begin(), route.submission_ms.end());
      std::printf("%s,%s,ok,%.6f,%.6f,%.6f,%.6f,%.9Lg,%.9g,%.6f,%.6f\n",
                  name,
                  route.name.c_str(),
                  route.device_ms[trials / 2],
                  route.completion_ms[trials / 2],
                  route.device_ms.front(),
                  route.device_ms.back(),
                  route.worst_error,
                  route.image_nrmse,
                  route.first_completion_ms,
                  route.submission_ms[trials / 2]);
    }
    std::fflush(stdout);
    matx::ClearCaches();
    check(cudaStreamSynchronize(stream));
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    constexpr const char* usage =
        "Usage: curf_midpoint_suite [--size-sweep] [--focused] [--trials ODD_COUNT]";
    bool size_sweep = false, focused = false;
    int trial_count = 0;
    for (int arg = 1; arg < argc; ++arg) {
      const std::string_view flag(argv[arg]);
      if (flag == "--size-sweep") {
        require(!size_sweep, usage);
        size_sweep = true;
      } else if (flag == "--focused") {
        require(!focused, usage);
        focused = true;
      } else {
        require(flag == "--trials" && trial_count == 0 && arg + 1 < argc, usage);
        const std::string_view value(argv[++arg]);
        const auto result = std::from_chars(value.data(), value.data() + value.size(), trial_count);
        require(result.ec == std::errc{} && result.ptr == value.data() + value.size() &&
                    trial_count > 0 && trial_count % 2 == 1,
                "Trial count must be a positive odd integer");
      }
    }
    const int trials = trial_count != 0 ? trial_count : (size_sweep ? 3 : 7);
    const curf_test::Stream stream;
    std::puts(
        "fixture,backend,status,event_ms,completion_ms,event_min_ms,event_max_ms,"
        "sampled_max_normalized_error,image_nrmse,first_completion_ms,submission_ms");
    constexpr Fixture fixtures[]{
        {"far_local", 512, 1024, 1025, 11200, 0, 0},
        {"near_local", 65, 128, 257, 100, 0, 0},
        {"far_ecef", 257, 512, 513, 11200, 6378137, 1000},
        {"cropped_even", 129, 128, 256, 5000, 0, 0, true},
        {"weighted_strided", 257, 256, 513, 5000, 0, 0, false, true},
    };
    constexpr Fixture sizes[]{
        {"small_256", 256, 32, native_bins + 1, 11200, 0, 0, false, false, true},
        {"medium_1024", 1024, 32, native_bins + 1, 11200, 0, 0, false, false, true},
        {"large_8192", 8192, 32, native_bins + 1, 11200, 0, 0, false, false, true},
    };
    if (size_sweep) {
      for (const auto& fixture : sizes)
        if (!focused || fixture.side <= 1024) benchmark(fixture, stream.value, trials, focused);
    } else {
      for (const auto& fixture : fixtures)
        if (!focused || std::string_view(fixture.name) != "weighted_strided")
          benchmark(fixture, stream.value, trials, focused);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
