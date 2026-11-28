// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/fmcw_axes.hpp"
#include "curf/coordinates/lattice.hpp"
#include "curf/coordinates/pulsed_axes.hpp"
#include "curf/coordinates/transform_device.hpp"
#include "curf/interop/matx.hpp"
#include "curf/signal/accumulator.hpp"
#include "curf/signal/autofocus.hpp"
#include "curf/signal/beamforming.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/covariance.hpp"
#include "curf/signal/ddm.hpp"
#include "curf/signal/eigensystem.hpp"
#include "curf/signal/notch.hpp"
#include "curf/signal/phase_mapping.hpp"
#include "curf/signal/pulse_compression.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/sar_setup.hpp"
#include "curf/signal/snapshot.hpp"
#include "curf/signal/spectral.hpp"
#include "curf/signal/steering.hpp"
#include "curf/signal/subspace.hpp"
#include "curf/signal/tdm.hpp"
#include "curf/tensor.hpp"
#ifdef CURF_TEST_MATX_IO
#include "curf/io/cphd_device.hpp"
#endif
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17): installed C++20 consumer.
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

// A method with the right spelling must never register a foreign tensor implicitly.
struct Lookalike {
  [[maybe_unused]] DLManagedTensorVersioned* ToDlPackVersioned() { return nullptr; }
};

namespace {
  namespace s = curf::signal;
  namespace c = curf::coordinates;
  using Complex = cuda::std::complex<float>;
  using View = curf::TensorInput;

  void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
  }

  void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  void ddm(cudaStream_t stream) {
    auto source = matx::make_tensor<Complex>({1, 4, 1});
    auto split = matx::make_tensor<Complex>({2, 1, 2, 1});
    auto power = matx::make_tensor<float>({2, 1});
    auto codes = matx::make_tensor<Complex>({2, 4});
    auto corr = matx::make_tensor<Complex>({2, 1, 4, 1});
    auto selection = matx::make_tensor<std::int64_t>({1, 2});
    auto samples = matx::make_tensor<Complex>({1, 2, 1});
    auto validity = matx::make_tensor<std::uint8_t>({1, 1});
    auto status = matx::make_tensor<std::uint32_t>({1});
    for (int k = 0; k < 4; ++k) {
      source(0, k, 0) = {static_cast<float>(k + 1), 0};
      for (int tx = 0; tx < 2; ++tx) codes(tx, k) = {1, 0};
    }
    selection(0, 0) = 0;
    selection(0, 1) = 0;
    const auto bands = s::DdmBandSpec::uniform(2);
    const std::array<c::Position, 2> tx{{{0, 0, 0}, {1, 0, 0}}};
    const std::array<c::Position, 1> rx{};
    s::demultiplex_ddm_bands<float>(source, split, bands, 1, 0, stream);
    s::fold_ddm_power<float>(source, power, bands, 0, 1, stream);
    s::correlate_ddm_codes<float>(source, codes, corr, 1, 0, stream);
    s::gather_ddm_snapshots<float>(source,
                                   selection,
                                   s::assume_principal_interval,
                                   bands,
                                   {tx, rx},
                                   samples,
                                   validity,
                                   status,
                                   {},
                                   {},
                                   {},
                                   stream);
    check(cudaStreamSynchronize(stream));
    require(split(0, 0, 0, 0).real() == 2 && split(1, 0, 0, 0).real() == 4 && power(0, 0) == 20 &&
                corr(1, 0, 0, 0).real() == 1 && status(0) == 0 && validity(0, 0) == 1 &&
                samples(0, 0, 0) == split(0, 0, 0, 0) && samples(0, 1, 0) == split(1, 0, 0, 0),
            "DDM MatX signed band, correlation and sparse adapter");
  }

  using Tensor = decltype(matx::make_tensor<float>({4}));
  using ConstTensor = matx::tensor_t<const float, 1>;
  static_assert(!std::is_constructible_v<curf::TensorInput, Lookalike&>);
  static_assert(!std::is_constructible_v<curf::TensorInput, Tensor>);
  static_assert(std::is_constructible_v<curf::TensorInput, const Tensor&>);
  static_assert(std::is_constructible_v<curf::TensorInput, ConstTensor&>);
  static_assert(!std::is_constructible_v<curf::TensorOutput, ConstTensor&>);
  static_assert(!std::is_constructible_v<curf::TensorOutput, ConstTensor*>);
  static_assert(!std::is_constructible_v<View, Tensor&&>);
  static_assert(!std::is_constructible_v<View, Lookalike&>);
  using Expression = decltype(std::declval<Tensor>() + 1.0f);
  static_assert(!std::is_constructible_v<curf::TensorInput, Expression&>);

  // One function specialization supports each producer combination; no MatX overload is present.
  using ApplyWindow = void (*)(const curf::TensorInput&,
                               const curf::TensorInput&,
                               const curf::TensorOutput&,
                               int,
                               cudaStream_t);
  static_assert(std::is_same_v<decltype(&s::apply_window<float>), ApplyWindow>);

  template <class Input, class Coefficients, class Output>
  concept AppliesWindow = requires(Input&& input, Coefficients&& coefficients, Output&& output) {
    s::apply_window<float>(std::forward<Input>(input),
                           std::forward<Coefficients>(coefficients),
                           std::forward<Output>(output),
                           0);
  };
  static_assert(AppliesWindow<const DLTensor&, const DLTensor&, const DLTensor&>);
  static_assert(AppliesWindow<Tensor&, const DLTensor&, Tensor&>);
  static_assert(AppliesWindow<const DLTensor&, Tensor&, const DLTensor&>);
  static_assert(AppliesWindow<Tensor&, Tensor&, Tensor&>);
  static_assert(!AppliesWindow<Tensor&, Tensor&, ConstTensor&>);
  static_assert(!AppliesWindow<Lookalike&, Tensor&, Tensor&>);
  static_assert(!AppliesWindow<Tensor, Tensor&, Tensor&>);
  static_assert(!AppliesWindow<Expression&, Tensor&, Tensor&>);

  template <class Input, class Output>
  concept SpectralOutput = requires(Input& input, Output& output) {
    s::range_fft<float>(input, output);
    s::doppler_fft<float>(input, output);
    s::windowed_spectrum<float>(input, output, 0);
  };
  static_assert(SpectralOutput<Tensor, Tensor>);
  static_assert(!SpectralOutput<Tensor, ConstTensor>);
  static_assert(!SpectralOutput<Tensor, Lookalike>);

  /** @brief Host producer export and host window execution must not establish a CUDA context. */
  void host_metadata() {
    CUcontext before = nullptr, after = nullptr;
    require(cuInit(0) == CUDA_SUCCESS && cuCtxGetCurrent(&before) == CUDA_SUCCESS,
            "Driver initialization");
    auto coefficients = matx::make_tensor<float>({8}, matx::MATX_HOST_MALLOC_MEMORY);
    s::generate_window<float>(coefficients, s::WindowSpec{}, s::host_execution{});
    require(cuCtxGetCurrent(&after) == CUDA_SUCCESS && before == after && coefficients(0) == 1,
            "Host argument adaptation created a CUDA context or changed coefficients");
  }

  /** @brief Each compute precision keeps the original explicit C++ checks and output arithmetic. */
  template <class T, class G>
  void formation(cudaStream_t stream) {
    auto profiles = matx::make_tensor<cuda::std::complex<T>>({2, 65});
    auto positions = matx::make_tensor<G>({2, 3});
    auto references = matx::make_tensor<G>({2, 3});
    auto weights = matx::make_tensor<T>({2});
    auto points = matx::make_tensor<G>({2, 3, 3});
    auto image = matx::make_tensor<cuda::std::complex<T>>({2, 3});
    for (int p = 0; p < 2; ++p) {
      weights(p) = 1;
      for (int j = 0; j < 3; ++j) {
        positions(p, j) = j == 1 ? 100 : 0;
        references(p, j) = 0;
      }
      for (int k = 0; k < 65; ++k) profiles(p, k) = {1, 0};
    }
    c::CoordinateFrame frame(c::CoordinateFrameType::scene_local, c::Ellipsoid::wgs84);
    c::ImageGrid grid(frame, {0, 0, 0}, {0.01, 0, 0}, {0, 0.01, 0}, 2, 3);
    const auto backend = s::BackprojectionBackend::direct_fp64;
    c::generate_sample_points<G>(grid, points, stream);
    static_cast<void>(s::backproject_requirements<T, G>(points));
    s::backproject<T,
                   G>(profiles, positions, references, grid, image, 1, -32, 1e6, backend, stream);
    s::backproject<T, G>(profiles,
                         positions,
                         references,
                         weights,
                         grid,
                         image,
                         1,
                         -32,
                         1e6,
                         backend,
                         stream);
    s::backproject<T, G>(profiles,
                         positions,
                         references,
                         points,
                         frame,
                         image,
                         1,
                         -32,
                         1e6,
                         backend,
                         stream);
    View pv(profiles);
    s::backproject<T, G>(pv.tensor(),
                         positions,
                         references,
                         weights,
                         points,
                         frame,
                         image,
                         1,
                         -32,
                         1e6,
                         backend,
                         stream);
    check(cudaStreamSynchronize(stream));
    const auto expected = image(0, 0);
    require(std::abs(expected.real() - 2) < 1e-5 && std::abs(expected.imag()) < 1e-5,
            "Native formation changed the point at the reference");
    if constexpr (std::is_same_v<G, double>) {
      s::backproject<T, G>(profiles,
                           positions,
                           positions,
                           references,
                           grid,
                           image,
                           1,
                           -32,
                           1e6,
                           {s::BackprojectionModel::explicit_tx_rx, backend},
                           weights,
                           stream);
      check(cudaStreamSynchronize(stream));
      require(std::abs(image(0, 0).real() - 2) < 1e-5 && std::abs(image(0, 0).imag()) < 1e-5,
              "Configured Tx/Rx formation changed the reference pixel");
      s::BackprojectionAccumulator<T, G> tx_rx(grid,
                                               {s::BackprojectionModel::explicit_tx_rx, backend},
                                               stream);
      tx_rx.add_pulses(profiles, positions, positions, references, 1, -32, 1e6, weights, stream);
      tx_rx.copy_image(image, stream);
      check(cudaStreamSynchronize(stream));
      require(std::abs(image(0, 0).real() - expected.real()) < 1e-5,
              "MatX retained Tx/Rx snapshot disagrees");
      tx_rx.subtract_pulses(profiles,
                            positions,
                            positions,
                            references,
                            1,
                            -32,
                            1e6,
                            weights,
                            stream);
      tx_rx.copy_image(image, stream);
      check(cudaStreamSynchronize(stream));
      require(cuda::std::abs(image(0, 0)) < 1e-5, "MatX retained Tx/Rx removal disagrees");
      cudaGraph_t two_leg_graph{};
      cudaGraphExec_t two_leg_replay{};
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      tx_rx.add_pulses(profiles, positions, positions, references, 1, -32, 1e6, weights, stream);
      tx_rx.copy_image(image, stream);
      check(cudaStreamEndCapture(stream, &two_leg_graph));
      check(cudaGraphInstantiateWithFlags(&two_leg_replay, two_leg_graph, 0));
      for (int replay = 1; replay <= 2; ++replay) {
        check(cudaGraphLaunch(two_leg_replay, stream));
        check(cudaStreamSynchronize(stream));
        require(std::abs(image(0, 0).real() - replay * expected.real()) < 1e-5,
                "MatX retained Tx/Rx replay lost its cumulative state");
      }
      check(cudaGraphExecDestroy(two_leg_replay));
      check(cudaGraphDestroy(two_leg_graph));
      tx_rx.wait_for_graph_retirement();
      tx_rx.close();
    }
    s::BackprojectionAccumulator<T, G> retained(points, frame, backend, stream);
    retained.replace_grid(points, frame, stream);
    retained.add_pulses(profiles, positions, references, 1, -32, 1e6, stream);
    retained.add_pulses(profiles, positions, references, 1, -32, 1e6, weights, stream);
    retained.subtract_pulses(profiles, positions, references, 1, -32, 1e6, stream);
    retained.copy_image(image, stream);
    check(cudaStreamSynchronize(stream));
    require(std::abs(image(0, 0).real() - expected.real()) < 1e-5, "Native snapshot disagrees");
    retained.subtract_pulses(profiles, positions, references, 1, -32, 1e6, weights, stream);
    retained.copy_image(image, stream);
    check(cudaStreamSynchronize(stream));
    require(std::abs(image(0, 0).real()) < 1e-5, "Native subtraction changed weights");
    // Capture keeps payloads, not temporary export wrappers, alive through graph retirement.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    retained.add_pulses(profiles, positions, references, 1, -32, 1e6, weights, stream);
    retained.copy_image(image, stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
      check(cudaGraphLaunch(executable, stream));
      check(cudaStreamSynchronize(stream));
      require(std::abs(image(0, 0).real() - 2 * (replay + 1)) < 1e-5,
              "Native retained replay lost storage");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    retained.wait_for_graph_retirement();
    retained.close();
    c::PolarAuxiliaryGrid polar(frame, {0, 0, 0}, {0, 1, 0}, {1, 0, 0}, 100, 1, 0.01, 2, 3);
    c::generate_sample_points<G>(polar, points, stream);
    check(cudaStreamSynchronize(stream));
  }

  /** @brief Exercise every conditioning/compression/PGA overload, including selective and mixed
   * views. */
  void processing(cudaStream_t stream) {
    auto input = matx::make_tensor<Complex>({2, 8});
    auto output = matx::make_tensor<Complex>({2, 8});
    auto taps = matx::make_tensor<float>({8});
    auto normalized = matx::make_tensor<float>({8});
    auto status = matx::make_tensor<std::uint32_t>({1});
    auto phase = matx::make_tensor<float>({8});
    auto sharpness = matx::make_tensor<double>({3});
    auto termination = matx::make_tensor<std::int32_t>(cuda::std::array<matx::index_t, 0>{});
    auto accepted = matx::make_tensor<std::int32_t>(cuda::std::array<matx::index_t, 0>{});
    for (int r = 0; r < 2; ++r)
      for (int k = 0; k < 8; ++k) input(r, k) = {1, 0};
    auto host = matx::make_tensor<float>({8}, matx::MATX_HOST_MALLOC_MEMORY);
    s::WindowSpec rectangle;
    s::generate_window<float>(host, rectangle, s::host_execution{});
    s::generate_window<float>(taps, rectangle, stream);
    static_cast<void>(
        s::normalize_window_requirements<float>(taps, s::WindowNormalization::coherent_gain));
    s::normalize_window<float>(taps,
                               normalized,
                               status,
                               s::WindowNormalization::coherent_gain,
                               stream);
    s::normalize_window<float>(taps, normalized, s::WindowNormalization::coherent_gain, stream);
    s::apply_window<float>(input, normalized, output, 1, stream);
    static_cast<void>(s::sar_range_compress_requirements<float>(input));
    s::sar_range_compress<float>(input, output, stream);
    s::sar_range_compress<float>(input,
                                 output,
                                 rectangle,
                                 8,
                                 s::FftNormalization::backward,
                                 stream);
    s::sar_range_compress<float>(input, taps, output, 8, s::FftNormalization::backward, stream);
    static_cast<void>(s::pga_autofocus_requirements<float>(input, 1, 2));
    s::pga_autofocus<float>(input,
                            &output,
                            &phase,
                            &sharpness,
                            &termination,
                            &accepted,
                            1,
                            2,
                            0.5,
                            1,
                            0.1,
                            stream);
    s::pga_autofocus<float>(input, nullptr, &phase, 1, stream);
    s::map_pga_phase<float>(phase, taps, 0, 1, 0, 1, stream);
    View source(input);
    s::apply_phase<float>(source.tensor(), phase, output, 1, s::PhaseSign::add, stream);
    check(cudaStreamSynchronize(stream));
    require(status(0) == 0 && host(0) == 1 && normalized(0) == 1, "Native window result changed");
    // Capture metadata exports may retire immediately; named payload owners remain alive here.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    s::apply_phase<float>(input, phase, output, 1, s::PhaseSign::add, stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
      for (int k = 0; k < 8; ++k) phase(k) = 0;
      for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 8; ++k) input(r, k) = {float(replay + 2), 0};
      check(cudaGraphLaunch(executable, stream));
      check(cudaStreamSynchronize(stream));
      require(output(1, 7) == Complex(float(replay + 2), 0),
              "Native replay retained stale payloads");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    // Qualify the same lazy argument lifetimes for a warmed FFT allocation-node graph.
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    s::sar_range_compress<float>(input, output, stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
      for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 8; ++k) input(r, k) = {float(replay + 4), 0};
      check(cudaGraphLaunch(executable, stream));
      check(cudaStreamSynchronize(stream));
      for (int bin : {0, 4}) {
        constexpr int length = 8;
        Complex expected{};
        for (int sample = 0; sample < length; ++sample) {
          const double angle =
              2 * std::numbers::pi * (sample - length / 2) * (bin - (length - 1) / 2.0) / length;
          expected += Complex(std::cos(angle), std::sin(angle)) * (float(replay + 4) / length);
        }
        require(cuda::std::abs(output(1, bin) - expected) < 2e-6f,
                "MatX FFT replay produced incorrect samples");
      }
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }

  /** @brief F1 accepts native and DLTensor producers together, including borrowed-tap replay. */
  void fmcw(cudaStream_t stream) {
    auto input = matx::make_tensor<Complex>({2, 8});
    auto output = matx::make_tensor<Complex>({2, 8});
    auto filtered = matx::make_tensor<Complex>({2, 8});
    auto taps = matx::make_tensor<float>({8});
    auto axis = matx::make_tensor<float>({2});
    auto flags = matx::make_tensor<std::uint32_t>({1});
    auto powers = matx::make_tensor<float>({2, 8});
    for (int r = 0; r < 2; ++r)
      for (int k = 0; k < 8; ++k) input(r, k) = {1, 0};
    for (int k = 0; k < 8; ++k) taps(k) = 1;
    const View tap_view(taps);
    const View output_view(output);
    s::windowed_spectrum<float>(input, tap_view.tensor(), output, 1, stream);
    check(cudaStreamSynchronize(stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    s::windowed_spectrum<float>(input, taps, output, 1, stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (int replay = 1; replay <= 2; ++replay) {
      for (int k = 0; k < 8; ++k) taps(k) = float(replay);
      check(cudaGraphLaunch(executable, stream));
      check(cudaStreamSynchronize(stream));
      require(output(1, 0) == Complex(8 * float(replay), 0),
              "F1 native FFT replay retained stale borrowed taps");
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    c::generate_velocity_axis<float>(axis, 10e9, .001, stream);
    s::velocity_notch<float>(output_view.tensor(), axis, filtered, flags, stream);
    s::power<float>(filtered, powers, stream);
    check(cudaStreamSynchronize(stream));
    require(flags(0) == 0 && powers(1, 0) == 0 && powers(0, 0) == 256,
            "F1 native/mixed notch or power changed");
  }

  /** @brief Host MatX arrays retain CPHD-independent setup semantics and grouped association. */
  void setup(cudaStream_t stream) {
    auto tx = matx::make_tensor<double>({128, 3}, matx::MATX_HOST_MALLOC_MEMORY);
    auto rx = matx::make_tensor<double>({128, 3}, matx::MATX_HOST_MALLOC_MEMORY);
    auto ref = matx::make_tensor<double>({128, 3}, matx::MATX_HOST_MALLOC_MEMORY);
    auto f0 = matx::make_tensor<double>({128}, matx::MATX_HOST_MALLOC_MEMORY);
    auto df = matx::make_tensor<double>({128}, matx::MATX_HOST_MALLOC_MEMORY);
    auto mid = matx::make_tensor<double>({128, 3}, matx::MATX_HOST_MALLOC_MEMORY);
    for (int p = 0; p < 128; ++p) {
      for (int j = 0; j < 3; ++j) {
        tx(p, j) = rx(p, j) = j == 0 ? 6978137 : j == 1 ? (p - 63) * 2. : 800000;
        ref(p, j) = j == 0 ? 6378137 : 0;
      }
      f0(p) = 9.6e9;
      df(p) = 1e5;
    }
    s::SarApertureInputs inputs{tx, rx, ref, f0, df, 64, 65};
    const auto raw = inputs;
    const auto request = s::make_sar_image_request(8, 8, 1, 1);
    static_cast<void>(s::prepare_midpoint_sar_aperture(inputs, mid));
    static_cast<void>(s::prepare_midpoint_sar_aperture(raw, mid));
    const auto result = s::derive_sar_image_setup(inputs, mid, request);
    static_cast<void>(s::derive_sar_image_setup(raw, mid, request));
    [[maybe_unused]] const auto pga =
        s::derive_uniform_pga_setup(mid, result.surface, 9.6e9, 128, 1);
    static_cast<void>(
        s::assess_sar_setup(inputs, result.surface, result.autofocus, request.limits));
    auto points = matx::make_tensor<double>({8, 8, 3});
    auto status = matx::make_tensor<std::uint32_t>({1});
    c::generate_sample_points(result.surface, points, status, stream);
    check(cudaStreamSynchronize(stream));
    require(status(0) == 0 && mid(0, 0) == tx(0, 0), "Native host setup changed geometry");
  }
#ifdef CURF_TEST_MATX_IO
  /** @brief Native host/device codecs retain independent serialized-fixture values and PVP
   * identity.
   */
  void io(const std::filesystem::path& directory, cudaStream_t stream) {
    namespace cp = curf::io::cphd;
    cp::File file(directory / "valid.cphd");
    auto ids = matx::make_tensor<std::uint64_t>({3}, matx::MATX_HOST_MALLOC_MEMORY);
    cp::read_pvp_field<std::uint64_t>(file, ids, 1, 0, 3, "AddedPVP/Id");
    require(ids(1) == UINT64_MAX - 11, "Native PVP reader lost integer precision");
    std::vector<std::byte> records(file.pvp_record_bytes(3));
    file.read_pvp_records(records, 1, 0, 3);
    cp::decode_pvp_field<std::uint64_t>(records, file.pvp_schema(), ids, "AddedPVP/Id", 3);
    require(ids(2) == UINT64_MAX - 12, "Native PVP decoder changed selection");
    auto host = matx::make_tensor<Complex>({3, 3}, matx::MATX_HOST_MALLOC_MEMORY);
    auto scales = matx::make_tensor<double>({3}, matx::MATX_HOST_MALLOC_MEMORY);
    scales(0) = 0.5;
    scales(1) = 2;
    scales(2) = -1;
    cp::read_signal_host<float>(file, host, 1, 0, 3);
    require(host(1, 0) == Complex(22, -22), "Native host read did not apply AmpSF");
    std::vector<std::byte> stored(file.stored_signal_bytes(1, 3));
    file.read_stored_signal(stored, 1, 0, 3);
    cp::decode_signal_host<float>(stored,
                                  &scales,
                                  host,
                                  cp::SampleFormat::cf8,
                                  3,
                                  3,
                                  cp::AmplitudeScaling::amp_sf);
    require(host(2, 2) == Complex(-12.5, 13), "Native host codec changed scaled samples");
    auto encoded = matx::make_tensor<std::uint8_t>({static_cast<matx::index_t>(stored.size())});
    auto factors = matx::make_tensor<double>({3});
    auto output = matx::make_tensor<Complex>({3, 3});
    for (std::size_t j = 0; j < stored.size(); ++j)
      encoded(static_cast<matx::index_t>(j)) = std::to_integer<std::uint8_t>(stored[j]);
    for (int j = 0; j < 3; ++j) factors(j) = scales(j);
    cp::decode_signal_device<float>(encoded,
                                    &factors,
                                    output,
                                    cp::SampleFormat::cf8,
                                    3,
                                    3,
                                    cp::AmplitudeScaling::amp_sf,
                                    stream);
    check(cudaStreamSynchronize(stream));
    require(output(2, 2) == host(2, 2), "Native GPU codec differs from independent fixture");
    cp::decode_signal_device<float>(encoded,
                                    nullptr,
                                    output,
                                    cp::SampleFormat::cf8,
                                    3,
                                    3,
                                    cp::AmplitudeScaling::none,
                                    stream);
    cp::read_signal_device<float>(file, output, 1, 0, 3, stream);
    check(cudaStreamSynchronize(stream));
    require(output(1, 0) == Complex(22, -22), "Native GPU read lost scales");
    cp::File sar(directory / "sar_valid.cphd");
    auto origin = matx::make_tensor<double>({3}, matx::MATX_HOST_MALLOC_MEMORY);
    const cp::SarMetadataOutputs outputs{nullptr, nullptr, nullptr, origin, nullptr, nullptr};
    cp::read_sar_metadata(sar, outputs, 0, 0, 3);
    require(origin(2) == 9.6e9 + 14, "Native grouped metadata changed field association");
    // The same tensor arguments cover new authoring calls; no MatX-specific overload is needed.
    cp::File source(directory / "author_CF8_FX_-1.cphd");
    const auto path = directory / "matx-written.cphd";
    cp::Writer writer(path, cp::read_product_metadata(source), cp::CreateMode::replace);
    for (int channel = 0; channel < 2; ++channel) {
      const auto info = source.channel(channel);
      std::vector<std::byte> pvp(source.pvp_record_bytes(info.vectors));
      source.read_pvp_records(pvp, channel, 0, info.vectors);
      auto native_factors =
          matx::make_tensor<double>({info.vectors}, matx::MATX_HOST_MALLOC_MEMORY);
      cp::read_pvp_field<double>(source, native_factors, channel, 0, info.vectors, "AmpSF");
      cp::encode_pvp_field<double>(native_factors, source.pvp_schema(), pvp, "AmpSF", info.vectors);
      writer.write_pvp_records(pvp, channel, 0, info.vectors);
      if (channel == 0) {
        auto values =
            matx::make_tensor<Complex>({info.vectors, info.samples}, matx::MATX_HOST_MALLOC_MEMORY);
        cp::read_signal_host<float>(source, values, channel, 0, info.vectors);
        const curf::TensorInput borrowed_factors(native_factors);
        cp::write_signal_host<float>(writer,
                                     values,
                                     &borrowed_factors.tensor(),
                                     channel,
                                     0,
                                     info.vectors);
      } else {
        auto values = matx::make_tensor<Complex>({info.vectors, info.samples});
        cp::read_signal_device<float>(source, values, channel, 0, info.vectors, stream);
        cp::write_signal_device<float>(writer,
                                       values,
                                       channel,
                                       0,
                                       info.vectors,
                                       cp::WriteConversion::exact,
                                       stream);
      }
    }
    for (std::uint64_t i = 0; i < cp::support_array_count(source); ++i) {
      const auto info = cp::support_array_info(source, i);
      std::vector<std::byte> bytes(info.rows * info.columns * info.bytes_per_element);
      cp::read_support_array(source, bytes, i, 0, info.rows);
      writer.write_support_array(bytes, i, 0, info.rows);
    }
    writer.finalize();
    file.close();
  }
#endif
  /** @brief One tensor API accepts all-MatX and mixed DLPack/MatX arguments independently. */
  void scheduled_channels(cudaStream_t stream) {
    using ConstOutput = matx::tensor_t<const float, 2>;
    static_assert(!std::is_constructible_v<curf::TensorOutput, ConstOutput&>);
    auto chronological = matx::make_tensor<float>({4});
    auto separated = matx::make_tensor<float>({2, 2});
    for (int i = 0; i < 4; ++i) chronological(i) = static_cast<float>(i + 1);
    const auto output = curf::make_tensor_descriptor(separated.Data(),
                                                     std::array<std::int64_t, 2>{2, 2},
                                                     DLDevice{kDLCUDAManaged, 0});
    const auto schedule = s::TxSchedule::round_robin(2);
    s::deinterleave_tdm<float>(chronological, output.dl_tensor(), schedule, 0, 0, stream);
    check(cudaStreamSynchronize(stream));
    require(separated(0, 0) == 1 && separated(0, 1) == 3 && separated(1, 0) == 2 &&
                separated(1, 1) == 4,
            "Mixed MatX input and DLPack output for scheduled layout");
  }

  template <typename Output>
  concept SnapshotOutput = requires(const DLTensor& input,
                                    const DLTensor& indices,
                                    const DLTensor& count,
                                    const DLTensor& metadata,
                                    Output& output) {
    s::gather_snapshots<float>(input, indices, count, output, metadata, metadata);
  };
  static_assert(!SnapshotOutput<matx::tensor_t<const Complex, 3>>);

  void mixed_snapshots(cudaStream_t stream) {
    auto spectrum = matx::make_tensor<Complex>({2, 1, 1, 1});
    auto rows = matx::make_tensor<std::int64_t>({1, 2});
    auto counts = matx::make_tensor<std::int64_t>({1});
    auto folds = matx::make_tensor<std::int64_t>({1});
    auto samples = matx::make_tensor<Complex>({1, 2, 1});
    auto validity = matx::make_tensor<std::uint8_t>({1, 1});
    auto status = matx::make_tensor<std::uint32_t>({1});
    spectrum(0, 0, 0, 0) = Complex(2, 0);
    spectrum(1, 0, 0, 0) = Complex(3, 0);
    rows(0, 0) = rows(0, 1) = 0;
    counts(0) = 1;
    folds(0) = 0;
    const auto indices = curf::make_tensor_descriptor(rows.Data(),
                                                      std::array<std::int64_t, 2>{1, 2},
                                                      DLDevice{kDLCUDAManaged, 0});
    const std::array<c::Position, 2> tx{{{0, 0, 0}, {1, 0, 0}}};
    const std::array<c::Position, 1> rx{{{0, 0, 0}}};
    const auto schedule = s::TxSchedule::round_robin(2);
    const auto req = s::gather_tdm_snapshots_requirements<float>(spectrum,
                                                                 indices.dl_tensor(),
                                                                 folds,
                                                                 counts,
                                                                 s::TdmGeometry{tx, rx, schedule});
    require(req.samples.storage_bytes == sizeof(Complex) * 2, "Mixed snapshot sizing");
    s::gather_tdm_snapshots<float>(spectrum,
                                   indices.dl_tensor(),
                                   folds,
                                   counts,
                                   s::TdmGeometry{tx, rx, schedule},
                                   samples,
                                   validity,
                                   status,
                                   s::SpectrumOrdering::centered,
                                   {},
                                   stream);
    check(cudaStreamSynchronize(stream));
    require(status(0) == 0 && validity(0, 0) == 1 && samples(0, 0, 0) == Complex(2, 0) &&
                samples(0, 1, 0) == Complex(3, 0),
            "Mixed MatX and DLPack sparse TDM accepts direct count and fold tensors");
  }

  void mixed_mvdr(cudaStream_t stream) {
    using Complex = cuda::std::complex<float>;
    auto covariance = matx::make_tensor<Complex>({2, 2});
    auto steering = matx::make_tensor<Complex>({1, 2});
    auto spectrum = matx::make_tensor<float>({1});
    auto status = matx::make_tensor<std::uint32_t>({1});
    covariance(0, 0) = covariance(1, 1) = Complex{2, 0};
    covariance(0, 1) = covariance(1, 0) = Complex{};
    steering(0, 0) = Complex{1, 0};
    steering(0, 1) = Complex{0, 1};
    const auto p = curf::make_tensor_descriptor(spectrum.Data(),
                                                std::array<std::int64_t, 1>{1},
                                                DLDevice{kDLCUDAManaged, 0});
    s::PreparedMvdr<float> prepared(covariance, stream);
    prepared.spectrum(steering, p.dl_tensor(), status, stream);
    auto angles = matx::make_tensor<float>({1, 2});
    auto written = matx::make_tensor<std::int64_t>({});
    auto overflow = matx::make_tensor<std::uint8_t>({});
    auto angle_status = matx::make_tensor<std::uint32_t>({});
    const std::array axis{0.};
    prepared.estimate_grid_angles(steering,
                                  axis,
                                  axis,
                                  nullptr,
                                  1,
                                  p.dl_tensor(),
                                  status,
                                  angles,
                                  written,
                                  overflow,
                                  angle_status,
                                  0,
                                  s::PartialAngleResults::require_complete,
                                  curf::coordinates::radar_boresight,
                                  false,
                                  stream);
    prepared.close();
    check(cudaStreamSynchronize(stream));
    require(
        written() == 1 && !overflow() && !angle_status() && angles(0, 0) == 0 && angles(0, 1) == 0,
        "Mixed MatX and DLPack prepared MVDR angle");
    require(status(0) == 0 && std::abs(spectrum(0) - 1.f) < 1e-6f,
            "Mixed MatX and DLPack prepared MVDR");
  }

  void mixed_steering(cudaStream_t stream) {
    using Complex = cuda::std::complex<float>;
    auto directions = matx::make_tensor<float>({1, 3});
    auto steering = matx::make_tensor<Complex>({1, 2});
    auto flags = matx::make_tensor<std::uint8_t>({1});
    directions(0, 0) = 0;
    directions(0, 1) = 1;
    directions(0, 2) = 0;
    const auto mask = curf::make_tensor_descriptor(flags.Data(),
                                                   std::array<std::int64_t, 1>{1},
                                                   DLDevice{kDLCUDAManaged, 0});
    const auto array = c::uniform_linear(2, .25, {0, 1, 0}, {}, 1);
    s::steering_vectors<float>(array, directions, steering, mask.dl_tensor(), stream);
    check(cudaStreamSynchronize(stream));
    require(flags(0) == 1 && std::abs(steering(0, 1).imag() - 1) < 1e-6f,
            "Mixed MatX and DLPack steering");

    auto snapshots = matx::make_tensor<Complex>({1, 2, 1});
    auto covariance = matx::make_tensor<Complex>({1, 2, 2});
    auto conditioned = matx::make_tensor<Complex>({1, 2, 2});
    auto rows = matx::make_tensor<std::int64_t>({1});
    auto valid = matx::make_tensor<std::uint8_t>({1, 1});
    auto looks = matx::make_tensor<std::int64_t>({1});
    auto status = matx::make_tensor<std::uint32_t>({1});
    snapshots(0, 0, 0) = Complex{1, 2};
    snapshots(0, 1, 0) = Complex{2, -1};
    rows(0) = 1;
    valid(0, 0) = 1;
    std::array<std::int64_t, 3> shape{1, 2, 2};
    const DLTensor output{covariance.Data(),
                          {kDLCUDAManaged, 0},
                          3,
                          {kDLComplex, 64, 1},
                          shape.data(),
                          nullptr,
                          0};
    s::covariance<float>(snapshots, valid, rows, output, looks, status, stream);
    s::spatial_smoothing<float>(output,
                                array,
                                rows,
                                conditioned,
                                status,
                                std::array<std::int64_t, 1>{1},
                                false,
                                stream);
    s::forward_backward_average<float>(conditioned, array, output, stream);
    s::diagonal_load_absolute<float>(output, conditioned, 1.f, stream);
    s::diagonal_load_relative<float>(conditioned, rows, output, status, .5f, stream);
    check(cudaStreamSynchronize(stream));
    require(covariance(0, 0, 1) == Complex{0, 5} && covariance(0, 0, 0) == Complex{9, 0} &&
                looks(0) == 1 && status(0) == 0,
            "Mixed MatX and DLPack spatial statistics");
    auto eigenvalues = matx::make_tensor<float>({1, 2});
    auto source_count = matx::make_tensor<std::int32_t>({1});
    auto source_status = matx::make_tensor<std::uint32_t>({1});
    s::covariance_eigendecompose<float>(output, eigenvalues, nullptr, status, stream);
    s::estimate_num_sources_eft<float>(eigenvalues, looks, source_count, source_status, stream);
    check(cudaStreamSynchronize(stream));
    require(std::abs(eigenvalues(0, 0) - 4) < 1e-5f && std::abs(eigenvalues(0, 1) - 14) < 1e-5f &&
                status(0) == 0 && source_count(0) == 0 &&
                source_status(0) == CURF_EFT_INSUFFICIENT_LOOKS,
            "Mixed MatX and DLPack eigensystem and EFT");
    auto music_eigenvalues = matx::make_tensor<float>({1, 2});
    auto eigenvectors = matx::make_tensor<Complex>({1, 2, 2});
    auto music = matx::make_tensor<float>({1, 1});
    music_eigenvalues(0, 0) = 0;
    music_eigenvalues(0, 1) = 1;
    eigenvectors(0, 0, 0) = Complex{0, 0};
    eigenvectors(0, 1, 0) = Complex{1, 0};
    eigenvectors(0, 0, 1) = Complex{1, 0};
    eigenvectors(0, 1, 1) = Complex{0, 0};
    s::music_spectrum_from_eigendecomposition<float>(music_eigenvalues,
                                                     eigenvectors,
                                                     steering,
                                                     mask.dl_tensor(),
                                                     nullptr,
                                                     1,
                                                     music,
                                                     status,
                                                     nullptr,
                                                     stream);
    check(cudaStreamSynchronize(stream));
    require(status(0) == 0 && std::abs(music(0, 0) - 1.f) < 1e-6f, "Mixed MatX/DLPack MUSIC");
    s::music_spectrum_from_eigendecomposition<float>(music_eigenvalues,
                                                     eigenvectors,
                                                     steering,
                                                     source_count,
                                                     music,
                                                     status,
                                                     stream);
    check(cudaStreamSynchronize(stream));
    require(status(0) == 0 && music(0, 0) == 0.f, "Mixed MatX EFT count into MUSIC");
  }

  template <class Input, class Output>
  concept SpatialProjection = requires(Input& samples, Output& output, const DLTensor& weights) {
    s::beamform<float>(samples, weights, output, 0);
  };
  template <class Input, class Output>
  concept BartlettOutput = requires(Input& samples, Output& output, const DLTensor& steering) {
    s::bartlett_spectrum_from_snapshots<float>(samples, steering, output);
  };
  template <class Input, class Output>
  concept MusicOutput =
      requires(Input& values, Output& output, const DLTensor& input, const DLTensor& status) {
        s::music_spectrum_from_eigendecomposition<float>(values, input, input, 1, output, status);
      };
  template <class Input, class Output>
  concept RootMusicOutput = requires(Input& input,
                                     Output& output,
                                     const DLTensor& metadata,
                                     const c::ArrayGeometry& array) {
    s::estimate_root_music_from_covariance<float>(input,
                                                  array,
                                                  {1, 0, 0},
                                                  1,
                                                  output,
                                                  metadata,
                                                  metadata,
                                                  metadata);
  };
  template <class Input, class Output>
  concept EspritOutput = requires(Input& input,
                                  Output& count,
                                  const DLTensor& metadata,
                                  const c::ArrayGeometry& array) {
    s::estimate_esprit_from_covariance<float>(input,
                                              array,
                                              {1, 0, 0},
                                              1,
                                              metadata,
                                              count,
                                              metadata,
                                              metadata);
  };
  template <class Input, class Output>
  concept ListSelectionOutput = requires(Input& input, Output& output, const DLTensor& metadata) {
    s::select_list_angles<float>(input, metadata, 1, output, metadata, metadata, metadata);
  };
  template <class Input, class Output>
  concept GridSelectionOutput = requires(Input& input,
                                         Output& output,
                                         const DLTensor& metadata,
                                         std::span<const double> axis) {
    s::select_grid_angles<float>(input, axis, axis, 1, output, metadata, metadata, metadata);
  };
  template <class Input, class Output>
  concept ResidualOutput =
      requires(Input& samples, Output& output, const DLTensor& response, const DLTensor& status) {
        s::rank_one_residual<float>(samples, response, output, status);
      };
  template <class Input, class Output>
  concept SpatialCovarianceOutput =
      requires(Input& samples, Output& output) { s::covariance<float>(samples, output); };
  template <class Input, class Output>
  concept SteeringOutput = requires(Input& directions,
                                    Output& output,
                                    const DLTensor& status,
                                    const c::ArrayGeometry& array) {
    s::steering_vectors<float>(array, directions, output, status);
  };

  using ComplexMatrix = matx::tensor_t<Complex, 2>;
  using ReadOnlyComplexMatrix = matx::tensor_t<const Complex, 2>;
  using RealMatrix = matx::tensor_t<float, 2>;
  using ReadOnlyRealMatrix = matx::tensor_t<const float, 2>;
  using CountScalar = matx::tensor_t<std::int64_t, 0>;
  using ReadOnlyCountScalar = matx::tensor_t<const std::int64_t, 0>;
  using RealScalar = matx::tensor_t<float, 0>;
  using ReadOnlyRealScalar = matx::tensor_t<const float, 0>;

  static_assert(SpatialProjection<ReadOnlyComplexMatrix, ComplexMatrix>);
  static_assert(!SpatialProjection<ReadOnlyComplexMatrix, ReadOnlyComplexMatrix>);
  static_assert(BartlettOutput<ReadOnlyComplexMatrix, Tensor>);
  static_assert(!BartlettOutput<ReadOnlyComplexMatrix, ConstTensor>);
  static_assert(MusicOutput<ConstTensor, Tensor>);
  static_assert(!MusicOutput<ConstTensor, ConstTensor>);
  static_assert(RootMusicOutput<ReadOnlyComplexMatrix, RealMatrix>);
  static_assert(!RootMusicOutput<ReadOnlyComplexMatrix, ReadOnlyRealMatrix>);
  static_assert(EspritOutput<ReadOnlyComplexMatrix, CountScalar>);
  static_assert(!EspritOutput<ReadOnlyComplexMatrix, ReadOnlyCountScalar>);
  static_assert(ListSelectionOutput<ConstTensor, RealMatrix>);
  static_assert(!ListSelectionOutput<ConstTensor, ReadOnlyRealMatrix>);
  static_assert(GridSelectionOutput<ReadOnlyRealMatrix, RealMatrix>);
  static_assert(!GridSelectionOutput<ReadOnlyRealMatrix, ReadOnlyRealMatrix>);
  static_assert(ResidualOutput<ReadOnlyComplexMatrix, RealScalar>);
  static_assert(!ResidualOutput<ReadOnlyComplexMatrix, ReadOnlyRealScalar>);
  static_assert(SpatialCovarianceOutput<ReadOnlyComplexMatrix, ComplexMatrix>);
  static_assert(!SpatialCovarianceOutput<ReadOnlyComplexMatrix, ReadOnlyComplexMatrix>);
  static_assert(SteeringOutput<ReadOnlyRealMatrix, ComplexMatrix>);
  static_assert(!SteeringOutput<ReadOnlyRealMatrix, ReadOnlyComplexMatrix>);

  void mixed_spatial_estimation(cudaStream_t stream) {
    constexpr double target = std::numbers::pi / 6;
    const auto array = c::uniform_linear(4, .5, {0, 1, 0}, 1.);
    auto samples = matx::make_tensor<Complex>({4, 1});
    auto responses = matx::make_tensor<Complex>({2, 4});
    auto response = matx::make_tensor<Complex>({4});
    auto directions = matx::make_tensor<float>({2, 3});
    auto covariance = matx::make_tensor<Complex>({4, 4});
    auto projection = matx::make_tensor<Complex>({2, 1});
    auto power = matx::make_tensor<float>({2});
    auto angles = matx::make_tensor<float>({1, 2});
    auto written = matx::make_tensor<std::int64_t>({});
    auto overflow = matx::make_tensor<std::uint8_t>({});
    auto status = matx::make_tensor<std::uint32_t>({});
    auto residual = matx::make_tensor<float>({});
    constexpr std::array<Complex, 4> wave{{{1, 0}, {0, 1}, {-1, 0}, {0, -1}}};
    for (int channel = 0; channel < 4; ++channel) {
      response(channel) = samples(channel, 0) = wave[channel];
      responses(0, channel) = {1, 0};
      responses(1, channel) = wave[channel];
      for (int other = 0; other < 4; ++other)
        covariance(channel, other) = wave[channel] * cuda::std::conj(wave[other]) +
                                     Complex{channel == other ? .25f : 0.f, 0};
    }
    directions(0, 0) = 1;
    directions(0, 1) = directions(0, 2) = directions(1, 2) = 0;
    directions(1, 0) = static_cast<float>(std::cos(target));
    directions(1, 1) = .5f;
    constexpr DLDevice managed{kDLCUDAManaged, 0};
    std::array<std::int64_t, 2> weight_shape{2, 4};
    const DLTensor
        weights{responses.Data(), managed, 2, {kDLComplex, 64, 1}, weight_shape.data(), nullptr, 0};
    const auto grid =
        curf::make_tensor_descriptor(power.Data(), std::array<std::int64_t, 2>{2, 1}, managed);
    const auto reset_angle_outputs = [&] {
      angles(0, 0) = NAN;
      angles(0, 1) = NAN;
      written() = -1;
      overflow() = UINT8_MAX;
      status() = UINT32_MAX;
    };
    const auto verify_angle = [&](const char* message) {
      check(cudaStreamSynchronize(stream));
      require(written() == 1 && !overflow() && !status() &&
                  std::abs(angles(0, 0) - target) < 2e-4 && std::abs(angles(0, 1)) < 2e-4,
              message);
    };
    s::beamform<float>(std::as_const(samples), weights, projection, 0, stream);
    s::bartlett_spectrum_from_snapshots<float>(samples, weights, power, stream);
    check(cudaStreamSynchronize(stream));
    require(projection(0, 0) == Complex{} && projection(1, 0) == Complex{4, 0} && power(0) == 0 &&
                power(1) == 16,
            "MatX projection and Bartlett match the independent plane wave");
    reset_angle_outputs();
    s::select_list_angles<float>(power,
                                 directions,
                                 1,
                                 angles,
                                 written,
                                 overflow,
                                 status,
                                 0,
                                 s::PartialAngleResults::require_complete,
                                 c::radar_boresight,
                                 stream);
    verify_angle("MatX list selection");
    constexpr std::array azimuth{0., target};
    constexpr std::array elevation{0.};
    reset_angle_outputs();
    s::select_grid_angles<float>(grid.dl_tensor(),
                                 azimuth,
                                 elevation,
                                 1,
                                 angles,
                                 written,
                                 overflow,
                                 status,
                                 0,
                                 s::PartialAngleResults::require_complete,
                                 c::radar_boresight,
                                 false,
                                 stream);
    verify_angle("MatX grid selection");
    const auto selection = s::PartialAngleResults::require_complete;
    const auto ordering = s::DirectionOrdering::native;
    reset_angle_outputs();
    s::estimate_root_music_from_covariance<float>(covariance,
                                                  array,
                                                  {1, 0, 0},
                                                  1,
                                                  angles,
                                                  written,
                                                  overflow,
                                                  status,
                                                  ordering,
                                                  selection,
                                                  c::radar_boresight,
                                                  stream);
    verify_angle("MatX Root-MUSIC");
    reset_angle_outputs();
    s::estimate_esprit_from_covariance<float>(covariance,
                                              array,
                                              {1, 0, 0},
                                              1,
                                              angles,
                                              written,
                                              overflow,
                                              status,
                                              ordering,
                                              selection,
                                              c::radar_boresight,
                                              stream);
    verify_angle("MatX ESPRIT");
    s::rank_one_residual<float>(samples, response, residual, status, stream);
    check(cudaStreamSynchronize(stream));
    require(!status() && std::abs(residual()) < 1e-6f, "MatX supplied-response residual");
  }

  void coordinates(cudaStream_t stream) {
    const c::EcefEnuTransform t(c::GeodeticAnchor{0, 0, 0});
    auto input = matx::make_tensor<double>({2, 3});
    auto output = matx::make_tensor<float>({2, 3});
    auto status = matx::make_tensor<std::uint32_t>({1});
    for (int point = 0; point < 2; ++point) {
      input(point, 0) = 6378138 + point;
      input(point, 1) = 2;
      input(point, 2) = 3;
    }
    c::transform_positions<double, float>(t,
                                          input,
                                          output,
                                          status,
                                          c::TransformDirection::ecef_to_enu,
                                          stream);
    check(cudaStreamSynchronize(stream));
    require(status(0) == 0 && output(0, 0) == 2 && output(1, 2) == 2, "MatX ENU transform");
    auto descriptor = curf::make_tensor_descriptor(output.Data(),
                                                   std::array<std::int64_t, 2>{2, 3},
                                                   DLDevice{kDLCUDAManaged, 0});
    c::transform_positions<double, float>(t,
                                          input,
                                          descriptor.dl_tensor(),
                                          status,
                                          c::TransformDirection::ecef_to_enu,
                                          stream);
    c::transform_positions<float, double>(t,
                                          descriptor.dl_tensor(),
                                          input,
                                          status,
                                          c::TransformDirection::enu_to_ecef,
                                          stream);
    check(cudaStreamSynchronize(stream));
    require(status(0) == 0 && input(0, 0) == 6378138 && input(1, 0) == 6378139,
            "Mixed tensor inverse ENU transform");
    const c::CartesianTransform generic(
        c::CartesianFrame::ecef(),
        c::CartesianFrame(c::CoordinateFrameType::ned, c::GeodeticAnchor{0, 0, 0}));
    c::transform_positions<double, float>(generic, input, output, status, stream);
    c::transform_vectors<double, float>(generic, input, descriptor.dl_tensor(), status, stream);
    check(cudaStreamSynchronize(stream));
    require(status(0) == 0, "Generic Cartesian MatX/mixed adapters");
    static_assert(!std::is_constructible_v<curf::TensorOutput, ConstTensor&>);
  }
}  // namespace

namespace {
  template <typename T, typename Output>
  concept Compresses = requires(matx::tensor_t<Complex, 2>& input,
                                matx::tensor_t<Complex, 1>& reference,
                                Output& output,
                                matx::tensor_t<std::uint32_t, 0>& status) {
    s::pulse_compress<T>(input, reference, output, status);
  };
  static_assert(Compresses<float, matx::tensor_t<Complex, 2>>);
  static_assert(!Compresses<float, matx::tensor_t<const Complex, 2>>);
  static_assert(!Compresses<int, matx::tensor_t<Complex, 2>>);

  void pulsed(cudaStream_t stream) {
    auto input = matx::make_tensor<Complex>({2, 4});
    auto output = matx::make_tensor<Complex>({2, 4});
    auto reference = matx::make_tensor<Complex>({1});
    auto scalar = matx::make_tensor<std::uint32_t>(cuda::std::array<matx::index_t, 0>{});
    auto per_pulse = matx::make_tensor<Complex>({2, 1});
    auto flags = matx::make_tensor<std::uint32_t>({2});
    auto axis = matx::make_tensor<float>({4});
    for (int p = 0; p < 2; ++p)
      for (int n = 0; n < 4; ++n) input(p, n) = {float(n + 1), 0};
    reference(0) = {2, 0};
    per_pulse(0, 0) = {1, 0};
    per_pulse(1, 0) = {3, 0};

    const curf::TensorInput descriptor(input);
    const auto& view = descriptor.tensor();
    s::pulse_compress<float>(view, reference, output, scalar, stream);
    check(cudaStreamSynchronize(stream));
    require(scalar() == CURF_REFERENCE_SUCCESS && std::abs(output(1, 2).real() - 6) < 1e-5f,
            "Scalar MatX reference status mismatch");
    s::pulse_compress<float>(view, per_pulse, output, flags, stream);
    check(cudaStreamSynchronize(stream));
    require(flags(0) == CURF_REFERENCE_SUCCESS && flags(1) == CURF_REFERENCE_SUCCESS &&
                std::abs(output(1, 2).real() - 9) < 1e-5f,
            "Broadcast MatX reference status mismatch");

    s::PreparedPulseCompression<float> prepared(view,
                                                reference,
                                                -1,
                                                s::CompressionOutput::input_length,
                                                s::CompressionNormalization::none,
                                                stream);
    prepared.run(view, output, scalar);
    check(cudaStreamSynchronize(stream));
    require(std::abs(output(1, 2).real() - 6) < 1e-5f, "Installed prepared matched filter differs");

    auto weights = matx::make_tensor<float>({2, 1});
    weights(0, 0) = 1;
    weights(1, 0) = 2;
    const s::PulseWeighting weighting(1, weights, s::SpectrumOrdering::uncentered);
    s::pulse_compress<float>(view, reference, weighting, output, flags, stream);
    check(cudaStreamSynchronize(stream));
    require(flags(0) == CURF_REFERENCE_SUCCESS && flags(1) == CURF_REFERENCE_SUCCESS &&
                std::abs(output(0, 2).real() - 6) < 1e-5f &&
                std::abs(output(1, 2).real() - 12) < 1e-5f,
            "Per-pulse MatX weighting differs");

    s::PreparedPulseCompression<float> prepared_weighted(view, reference, weighting, stream);
    const auto metadata = prepared_weighted.requirements();
    require(metadata.tensors.output.shape == std::vector<std::int64_t>{2, 4} &&
                metadata.tensors.validation_status->shape == std::vector<std::int64_t>{2} &&
                prepared_weighted.first_lag() == 0,
            "Prepared MatX weighting metadata differs");
    prepared_weighted.run(view, output, flags);
    prepared_weighted.close();
    require(std::abs(output(1, 2).real() - 12) < 1e-5f,
            "Prepared per-pulse MatX weighting differs");

    c::generate_pulsed_range_axis<float>(axis, 1e7, -1e-7, stream);
    require(std::abs(axis(0) + 14.9896229f) < 1e-5f, "Float pulsed range axis differs");
    c::generate_doppler_frequency_axis<float>(axis, 0.002, stream);
    require(std::abs(axis(0) + 250.f) < 1e-5f, "Float Doppler axis differs");
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    host_metadata();
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    processing(stream);
    fmcw(stream);
    pulsed(stream);
    scheduled_channels(stream);
    mixed_snapshots(stream);
    ddm(stream);
    mixed_steering(stream);
    mixed_mvdr(stream);
    mixed_spatial_estimation(stream);
    coordinates(stream);
    formation<float, float>(stream);
    formation<float, double>(stream);
    formation<double, double>(stream);
    setup(stream);
#ifdef CURF_TEST_MATX_IO
    require(argc == 2, "Supply the independent CPHD fixture directory");
    io(argv[1], stream);
#else
    static_cast<void>(argc);
    static_cast<void>(argv);
#endif
    check(cudaStreamDestroy(stream));
    std::cout << "Native MatX API forwarding, precision, setup and replay checks passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
