// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <complex>
#include <cstdio>
#include <limits>
#include <numbers>

#include "curf/coordinates/angles_device.hpp"
#include "curf/signal/steering.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf_test;
  using namespace curf::coordinates;
  using namespace curf::signal;

  template <typename Call>
  void rejects(Call call, curf_status expected) {
    try {
      call();
    } catch (const curf::Error& error) {
      require(error.status() == expected, "Unexpected steering failure status");
      return;
    }
    require(false, "Expected steering failure");
  }

  template <typename T>
  void exercise(cudaStream_t stream) {
    using Sample = std::complex<T>;
    using Index = std::int64_t;
    constexpr DLDevice device{kDLCUDAManaged, 0};
    const ArrayGeometry array{{{2, .5, 0}, {2, 0, 0}, {2, 1, 0}}, 2};
    Buffer<T> direction(20), taper(3), angles(8), roundtrip(8);
    Buffer<Sample> samples(26);
    Buffer<std::uint8_t> masks(7);
    const auto in = curf::make_tensor_descriptor(direction.data,
                                                 std::array<Index, 2>{3, 3},
                                                 std::array<Index, 2>{6, 2},
                                                 device,
                                                 sizeof(T));
    const auto out = curf::make_tensor_descriptor(samples.data,
                                                  std::array<Index, 2>{3, 3},
                                                  std::array<Index, 2>{3, 8},
                                                  device,
                                                  sizeof(Sample));
    const auto valid = curf::make_tensor_descriptor(masks.data,
                                                    std::array<Index, 1>{3},
                                                    std::array<Index, 1>{2},
                                                    device,
                                                    1);
    const auto gains = vector_view(taper, 3);
    direction[1] = T(0.6);
    direction[3] = T(0.8);
    direction[7] = T(2);
    direction[13] = std::numeric_limits<T>::quiet_NaN();
    taper[0] = T(2);
    taper[1] = T(-3);
    taper[2] = T(.5);
    const auto sizing = steering_vectors_requirements<T>(array, in.dl_tensor(), gains.dl_tensor());
    require(
        sizing.steering.storage_bytes == 9 * sizeof(Sample) && sizing.validity.storage_bytes == 3,
        "Steering sizes");
    const auto submit = [&] {
      steering_vectors<T>(array,
                          in.dl_tensor(),
                          gains.dl_tensor(),
                          out.dl_tensor(),
                          valid.dl_tensor(),
                          stream);
    };
    submit();
    check(cudaStreamSynchronize(stream));
    require(masks[1] == 1 && masks[3] == 0 && masks[5] == 0, "Direction validity");
    for (Index c = 0; c < 3; ++c) {
      // Independent propagation phase of an off-boresight plane wave.
      const double phase = std::numbers::pi * (1.2 + 0.8 * array.positions[c].y);
      const auto predicted = std::polar(1., phase) * static_cast<double>(taper[c]);
      require(std::abs(std::complex<double>(samples[1 + 8 * c]) - predicted) < 2e-6,
              "Steering phase and taper");
      require(samples[4 + 8 * c] == Sample{} && samples[7 + 8 * c] == Sample{},
              "Invalid directions are zero");
    }
    const WindowSpec window(WindowType::hamming,
                            30,
                            std::nullopt,
                            4,
                            .5,
                            WindowNormalization::none);
    steering_vectors<T>(array, in.dl_tensor(), out.dl_tensor(), valid.dl_tensor(), window, stream);
    check(cudaStreamSynchronize(stream));
    require(std::abs(std::abs(samples[1]) - 1) < 2e-6 &&
                std::abs(std::abs(samples[9]) - .08) < 2e-6 &&
                std::abs(std::abs(samples[17]) - .08) < 2e-6,
            "Generated taper follows physical channel order");
    auto irregular = array;
    irregular.positions[1].x += .25;
    rejects(
        [&] {
          steering_vectors<T>(irregular,
                              in.dl_tensor(),
                              out.dl_tensor(),
                              valid.dl_tensor(),
                              window,
                              stream);
        },
        CURF_ERROR_INVALID_ARGUMENT);
    const auto folded = uniform_rectangular(3, 3, .5, .75, 2);
    Buffer<Sample> weights(9);
    Buffer<T> one_direction(3);
    Buffer<std::uint8_t> one_mask(1);
    one_direction[0] = 1;
    const auto one =
        curf::make_tensor_descriptor(one_direction.data, std::array<Index, 2>{1, 3}, device);
    const auto weights_view =
        curf::make_tensor_descriptor(weights.data, std::array<Index, 2>{1, 9}, device);
    const auto flag = vector_view(one_mask, 1);
    steering_vectors<T>(folded,
                        one.dl_tensor(),
                        weights_view.dl_tensor(),
                        flag.dl_tensor(),
                        window,
                        stream);
    check(cudaStreamSynchronize(stream));
    require(one_mask[0] == 1 && std::abs(weights[0] - Sample(.0064, 0)) < 2e-6 &&
                std::abs(weights[4] - Sample(1, 0)) < 2e-6,
            "Separable rectangular taper");
    auto wrong = out.dl_tensor();
    wrong.dtype.bits = sizeof(T) == 4 ? 128 : 64;
    rejects([&] { steering_vectors<T>(array, in.dl_tensor(), wrong, valid.dl_tensor(), stream); },
            CURF_ERROR_INVALID_ARGUMENT);
    auto alias = valid.dl_tensor();
    alias.data = out.dl_tensor().data;
    alias.byte_offset = sizeof(Sample);
    require(curf_steering_vectors(array_view(array),
                                  &in.dl_tensor(),
                                  nullptr,
                                  &out.dl_tensor(),
                                  &alias,
                                  nullptr,
                                  stream,
                                  nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Steering output and validity must be disjoint");

    const auto scan = curf::make_tensor_descriptor(angles.data, std::array<Index, 2>{3, 2}, device);
    const auto inverse =
        curf::make_tensor_descriptor(roundtrip.data, std::array<Index, 2>{3, 2}, device);
    angles[0] = T(.25);
    angles[1] = T(.1);
    angles[2] = std::numeric_limits<T>::infinity();
    angles[4] = T(-.5);
    angles[5] = T(.2);
    const AngleConvention enu{AnglePreset::geodetic_enu};
    angles_to_directions<T>(scan.dl_tensor(), in.dl_tensor(), valid.dl_tensor(), enu, stream);
    directions_to_angles<T>(in.dl_tensor(), inverse.dl_tensor(), valid.dl_tensor(), enu, stream);
    check(cudaStreamSynchronize(stream));
    require(masks[1] == 1 && masks[3] == 0 && masks[5] == 1 &&
                std::abs(roundtrip[0] - angles[0]) < 2e-6 &&
                std::abs(roundtrip[5] - angles[5]) < 2e-6,
            "Batched convention round trip");

    const AngleConvention cosine{AnglePreset::direction_cosine};
    angles[0] = T(.6);
    angles[1] = std::nextafter(T(.8), T(1));
    angles[2] = T(.8);
    angles[3] = T(.8);
    angles_to_directions<T>(scan.dl_tensor(), in.dl_tensor(), valid.dl_tensor(), cosine, stream);
    check(cudaStreamSynchronize(stream));
    require(masks[1] == 1 && direction[1] == 0 && masks[3] == 0,
            "Disk boundary allows rounding error while rejecting out-of-disk rows");

    direction[1] = 0;
    direction[3] = T(.6);
    direction[5] = std::nextafter(T(.8), T(1));
    direction[7] = T(-1);
    direction[9] = 0;
    direction[11] = 0;
    directions_to_angles<T>(in.dl_tensor(), inverse.dl_tensor(), valid.dl_tensor(), cosine, stream);
    check(cudaStreamSynchronize(stream));
    require(masks[1] == 1 && masks[3] == 0 && std::abs(roundtrip[0] - T(.6)) < T(2e-6) &&
                std::abs(roundtrip[1] - T(.8)) < T(2e-6),
            "Grazing direction survives inverse conversion while the backward row is masked");
    angles_to_directions<T>(inverse.dl_tensor(), in.dl_tensor(), valid.dl_tensor(), cosine, stream);
    check(cudaStreamSynchronize(stream));
    require(
        masks[1] == 1 && std::abs(direction[1]) < std::sqrt(std::numeric_limits<T>::epsilon()) &&
            std::abs(direction[3] - T(.6)) < T(2e-6) && std::abs(direction[5] - T(.8)) < T(2e-6),
        "Rounded grazing direction cosines survive the forward conversion");

    direction[1] = 0;
    direction[3] = std::numeric_limits<T>::epsilon();
    direction[5] = 1;
    direction[7] = 0;
    direction[9] = 0;
    direction[11] = 1;
    directions_to_angles<T>(in.dl_tensor(),
                            inverse.dl_tensor(),
                            valid.dl_tensor(),
                            radar_boresight,
                            stream);
    check(cudaStreamSynchronize(stream));
    require(masks[1] == 1 && masks[3] == 1 &&
                std::abs(roundtrip[0] - std::numbers::pi_v<T> / 2) < T(2e-6) && roundtrip[2] == 0,
            "Near-zenith azimuth is preserved and the exact pole uses zero");

    const auto empty_in =
        curf::make_tensor_descriptor(static_cast<T*>(nullptr), std::array<Index, 2>{0, 3}, device);
    const auto empty_out = curf::make_tensor_descriptor(static_cast<Sample*>(nullptr),
                                                        std::array<Index, 2>{0, 3},
                                                        device);
    const auto empty_mask = curf::make_tensor_descriptor(static_cast<std::uint8_t*>(nullptr),
                                                         std::array<Index, 1>{0},
                                                         device);
    steering_vectors<T>(array,
                        empty_in.dl_tensor(),
                        empty_out.dl_tensor(),
                        empty_mask.dl_tensor(),
                        stream);
  }
  void batched_angles(cudaStream_t stream) {
    using Index = std::int64_t;
    constexpr DLDevice device{kDLCUDAManaged, 0};
    Buffer<float> in(32), out(40);
    Buffer<std::uint8_t> flags(16);
    const auto angles = curf::make_tensor_descriptor(in.data,
                                                     std::array<Index, 4>{2, 1, 3, 2},
                                                     std::array<Index, 4>{4, 1, 10, 2},
                                                     device,
                                                     sizeof(float));
    const auto directions = curf::make_tensor_descriptor(out.data,
                                                         std::array<Index, 4>{2, 1, 3, 3},
                                                         std::array<Index, 4>{20, 1, 4, 1},
                                                         device,
                                                         sizeof(float));
    const auto validity = curf::make_tensor_descriptor(flags.data,
                                                       std::array<Index, 3>{2, 1, 3},
                                                       std::array<Index, 3>{2, 1, 5},
                                                       device,
                                                       1);
    for (Index b = 0; b < 2; ++b)
      for (Index a = 0; a < 3; ++a)
        in[1 + 4 * b + 10 * a] = (b == 0 ? -1.f : 1.f) * static_cast<float>(a) * .35f;
    angles_to_directions<float>(angles.dl_tensor(),
                                directions.dl_tensor(),
                                validity.dl_tensor(),
                                radar_boresight,
                                stream);
    check(cudaStreamSynchronize(stream));
    for (Index b = 0; b < 2; ++b)
      for (Index a = 0; a < 3; ++a) {
        require(flags[1 + 2 * b + 5 * a] == 1 &&
                    std::abs(out[2 + 20 * b + 4 * a] - std::sin(in[1 + 4 * b + 10 * a])) < 2e-6f,
                "Permuted, offset angle batch indices");
      }
    const auto angle = vector_view(in, 2);
    const auto direction = vector_view(out, 3);
    const auto valid = curf::make_tensor_descriptor(flags.data, std::array<Index, 0>{}, device);
    in[0] = 0;
    in[1] = 0;
    angles_to_directions<float>(angle.dl_tensor(),
                                direction.dl_tensor(),
                                valid.dl_tensor(),
                                radar_boresight,
                                stream);
    check(cudaStreamSynchronize(stream));
    require(out[0] == 1 && flags[0] == 1, "Single angle pair uses scalar validity");
  }

  void steering_capture(cudaStream_t stream) {
    using Index = std::int64_t;
    using Complex = std::complex<float>;
    constexpr DLDevice device{kDLCUDAManaged, 0};
    constexpr Index inline_count = 256, staged_count = inline_count + 1;
    Buffer<float> vector(3), coefficients(staged_count);
    Buffer<Complex> output(staged_count);
    Buffer<std::uint8_t> flags(1);
    vector[0] = 1;
    for (Index i = 0; i < staged_count; ++i) coefficients[i] = 1;
    const auto input =
        curf::make_tensor_descriptor(vector.data, std::array<Index, 2>{1, 3}, device);
    const auto mask = vector_view(flags, 1);
    const auto gain = vector_view(coefficients, inline_count);
    const auto result =
        curf::make_tensor_descriptor(output.data, std::array<Index, 2>{1, inline_count}, device);
    cudaGraph_t graph{};
    {
      const auto array = uniform_linear(inline_count, .25, {1, 0, 0}, {}, 1);
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      steering_vectors<float>(array,
                              input.dl_tensor(),
                              gain.dl_tensor(),
                              result.dl_tensor(),
                              mask.dl_tensor(),
                              stream);
      check(cudaStreamEndCapture(stream, &graph));
    }
    std::size_t inline_nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &inline_nodes));
    require(inline_nodes == 1, "Inline steering captures only its compute kernel");
    cudaGraphExec_t executable{};
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (float sign : {1.f, -1.f}) {
      vector[0] = sign;
      coefficients[1] = sign > 0 ? 1.f : 2.f;
      check(cudaGraphLaunch(executable, stream));
      check(cudaStreamSynchronize(stream));
      require(flags[0] == 1 && std::abs(output[1] - Complex(0, sign * coefficients[1])) < 2e-6f,
              "Inline replay observes direction and taper updates with copied positions");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));

    const auto small = uniform_linear(inline_count, .25, {1, 0, 0}, {}, 1);
    vector[0] = 1;
    for (const auto window_type : {WindowType::chebyshev, WindowType::taylor}) {
      const WindowSpec window(window_type);
      const auto submit = [&] {
        steering_vectors<float>(small,
                                input.dl_tensor(),
                                result.dl_tensor(),
                                mask.dl_tensor(),
                                window,
                                stream);
      };
      submit();
      check(cudaStreamSynchronize(stream));
      const Complex expected = output[1];
      output[1] = {};
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      submit();
      check(cudaStreamEndCapture(stream, &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      check(cudaGraphLaunch(executable, stream));
      check(cudaStreamSynchronize(stream));
      require(std::abs(expected) > 0 && output[1] == expected,
              "Host-generated window is copied into the captured steering launch");
      check(cudaGraphExecDestroy(executable));
      check(cudaGraphDestroy(graph));
    }

    const auto array = uniform_linear(staged_count, .25, {1, 0, 0}, {}, 1);
    const auto staged =
        curf::make_tensor_descriptor(output.data, std::array<Index, 2>{1, staged_count}, device);
    const auto execute = [&] {
      steering_vectors<float>(array,
                              input.dl_tensor(),
                              staged.dl_tensor(),
                              mask.dl_tensor(),
                              stream);
    };
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    rejects(execute, CURF_ERROR_NOT_SUPPORTED);
    check(cudaStreamEndCapture(stream, &graph));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    check(cudaGraphDestroy(graph));
    require(nodes == 0, "Staged rejection submits no graph nodes");
    vector[0] = 1;
    execute();
    check(cudaStreamSynchronize(stream));
    require(flags[0] == 1 && std::abs(output[1] - Complex(0, 1)) < 2e-6f, "Staged fallback phase");
  }

}  // namespace

int main() {
  try {
    Stream stream;
    exercise<float>(stream.value);
    exercise<double>(stream.value);
    batched_angles(stream.value);
    steering_capture(stream.value);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
