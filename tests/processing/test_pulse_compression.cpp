// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>

#include <array>
#include <complex>
#include <limits>
#include <numbers>

#include "curf/coordinates/pulsed_axes.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/pulse_compression.hpp"
#include "curf/signal/spectral.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf::signal;
  using namespace curf_test;

  template <typename T>
  void check_correlation(std::int64_t samples,
                         std::int64_t taps,
                         CompressionOutput mode,
                         CompressionNormalization normalization,
                         bool shared,
                         bool invalid) {
    using Complex = std::complex<T>;
    constexpr int pulses = 3;
    Stream stream;
    Buffer<Complex> input(samples * pulses + 1);
    Buffer<Complex> reference(taps * (shared ? 1 : pulses));
    const auto bins = mode == CompressionOutput::full    ? samples + taps - 1
                      : mode == CompressionOutput::valid ? samples - taps + 1
                                                         : samples;
    const std::int64_t references = shared ? 1 : pulses;
    Buffer<Complex> output(bins * pulses);
    Buffer<std::uint32_t> flags(references);
    for (std::int64_t i = 0; i < samples * pulses; ++i)
      input[i + 1] = {static_cast<T>(.5 + .125 * (i % 7)), static_cast<T>(.25 * (i % 5) - .5)};
    for (std::int64_t i = 0; i < taps * references; ++i)
      reference[i] = {static_cast<T>(.75 - .25 * (i % 6)), static_cast<T>(.125 * (i % 7))};
    if (invalid) reference[taps] = {std::numeric_limits<T>::infinity(), 0};

    // Fast time is the first logical axis but is unit stride within each pulse.
    const DLDevice gpu{kDLCUDAManaged, 0};
    std::int64_t input_shape[]{samples, pulses}, input_strides[]{1, samples};
    std::int64_t reference_shape[]{taps, pulses}, reference_strides[]{1, taps};
    std::int64_t output_shape[]{bins, pulses};
    std::int64_t status_shape[]{references};
    const DLDataType dtype{kDLComplex, sizeof(Complex) * 8, 1};
    DLTensor in{input.data, gpu, 2, dtype, input_shape, input_strides, sizeof(Complex)};
    DLTensor ref{reference.data, gpu, shared ? 1 : 2, dtype, reference_shape, reference_strides, 0};
    DLTensor out{output.data, gpu, 2, dtype, output_shape, nullptr, 0};
    DLTensor status{flags.data,
                    gpu,
                    shared ? 0 : 1,
                    {kDLUInt, 32, 1},
                    shared ? nullptr : status_shape,
                    nullptr,
                    0};
    const auto requirements = pulse_compress_requirements<T>(in, ref, 0, mode, normalization);
    require(requirements.output.shape == std::vector<std::int64_t>{bins, pulses} &&
                requirements.validation_status->shape ==
                    (shared ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{references}),
            "Compression metadata differs");
    pulse_compress<T>(in, ref, out, status, 0, mode, normalization, stream.value);
    check(cudaStreamSynchronize(stream.value));
    for (int pulse = 0; pulse < pulses; ++pulse) {
      const auto row = shared ? 0 : pulse;
      const bool failed = invalid && row == 1;
      require(flags[row] == (failed ? CURF_REFERENCE_NONFINITE : CURF_REFERENCE_SUCCESS),
              "Compression reference status differs");
      double divisor = 1;
      if (!failed && normalization != CompressionNormalization::none) {
        divisor = 0;
        for (std::int64_t m = 0; m < taps; ++m)
          divisor += std::norm(std::complex<double>(reference[row * taps + m]));
        if (normalization == CompressionNormalization::unit_energy) divisor = std::sqrt(divisor);
      }
      for (std::int64_t bin = 0; bin < bins; ++bin) {
        const auto lag = mode == CompressionOutput::full ? bin - taps + 1 : bin;
        std::complex<double> expected{};
        if (!failed)
          for (std::int64_t m = 0; m < taps; ++m)
            if (lag + m >= 0 && lag + m < samples)
              expected += std::complex<double>(input[1 + pulse * samples + lag + m]) *
                          std::conj(std::complex<double>(reference[row * taps + m]));
        const double tolerance = sizeof(T) == 4 ? 2e-5 : 1e-12;
        require(std::abs(std::complex<double>(output[bin * pulses + pulse]) - expected / divisor) <
                    tolerance,
                "Compression correlation differs");
      }
    }
  }

  void check_validation_and_capture() {
    using Complex = std::complex<float>;
    Stream stream;
    Buffer<Complex> input(3), reference(1), output(3);
    Buffer<std::uint32_t> flags(1);
    const auto in = vector_view(input, 3);
    const auto ref = vector_view(reference, 1);
    const auto out = vector_view(output, 3);
    DLTensor status{flags.data, {kDLCUDAManaged, 0}, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};

    input[0] = {1, 2};
    for (const auto normalization :
         {CompressionNormalization::none, CompressionNormalization::unit_peak}) {
      pulse_compress<float>(in.dl_tensor(),
                            ref.dl_tensor(),
                            out.dl_tensor(),
                            status,
                            -1,
                            CompressionOutput::input_length,
                            normalization,
                            stream.value);
      check(cudaStreamSynchronize(stream.value));
      const auto expected = normalization == CompressionNormalization::none
                                ? CURF_REFERENCE_SUCCESS
                                : CURF_REFERENCE_INVALID_NORMALIZATION;
      require(flags[0] == expected && output[0] == Complex{}, "Zero-reference behavior differs");
    }

    // The reference is sampled anew on ordinary calls even at the same device address.
    reference[0] = {0, 2};
    pulse_compress<float>(in.dl_tensor(), ref.dl_tensor(), out.dl_tensor(), status, stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == CURF_REFERENCE_SUCCESS && std::abs(output[0] - Complex{4, -2}) < 1e-5f,
            "Reference changed between calls but its result did not");

    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    curf_error error = CURF_ERROR_INIT;
    const auto result = curf_pulse_compress(&in.dl_tensor(),
                                            &ref.dl_tensor(),
                                            &out.dl_tensor(),
                                            &status,
                                            -1,
                                            CURF_COMPRESSION_INPUT_LENGTH,
                                            CURF_COMPRESSION_NONE,
                                            stream.value,
                                            &error);
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphDestroy(graph));
    require(result == CURF_ERROR_NOT_SUPPORTED, "Capture must be refused safely");
  }

  void check_delay_doppler_composition() {
    using Complex = std::complex<double>;
    constexpr std::int64_t pulses = 7;
    constexpr double phase_step = -0.7;
    const auto cis = [](double phase) { return std::polar(1.0, phase); };
    Stream stream;
    Buffer<Complex> samples(pulses);
    for (std::int64_t p = 0; p < pulses; ++p) samples[p] = cis(phase_step * p);
    const auto input = vector_view(samples, pulses);

    for (const int loss : {1, 2}) {
      const auto retained = pulses - loss;
      Buffer<Complex> filtered(retained), spectrum(retained);
      const auto time = vector_view(filtered, retained);
      const auto frequency = vector_view(spectrum, retained);
      suppress_clutter<double>(
          input.dl_tensor(),
          time.dl_tensor(),
          0,
          loss == 1 ? ClutterMethod::single_delay : ClutterMethod::double_delay,
          stream.value);
      doppler_fft<double>(time.dl_tensor(),
                          frequency.dl_tensor(),
                          0,
                          0,
                          FftNormalization::backward,
                          SpectrumOrdering::centered,
                          stream.value);
      check(cudaStreamSynchronize(stream.value));

      // Anchor the phase and gain to the latest contributing sample at p+loss.
      const Complex gain = Complex{1, 0} - cis(-phase_step);
      for (std::int64_t bin = 0; bin < retained; ++bin) {
        const double bins_phase = -2 * std::numbers::pi * (bin - retained / 2) / retained;
        Complex expected{};
        for (std::int64_t p = 0; p < retained; ++p)
          expected += cis(phase_step * (p + loss) + bins_phase * p);
        expected *= loss == 1 ? gain : gain * gain;
        require(std::abs(expected - spectrum[bin]) < 1e-12,
                "Delay-to-Doppler phase, pulse extent or ordering differs");
      }
    }
  }

  void check_empty_and_overlap() {
    using Complex = std::complex<float>;
    Stream stream;
    Buffer<Complex> input(10), reference(3), output(8), split(8);
    Buffer<std::uint32_t> flags(1);
    const DLDevice gpu{kDLCUDAManaged, 0};
    const DLDataType iq{kDLComplex, 64, 1};
    std::int64_t n = 10, m = 3, bins = 8;
    DLTensor in{input.data, gpu, 1, iq, &n, nullptr, 0};
    DLTensor ref{reference.data, gpu, 1, iq, &m, nullptr, 0};
    DLTensor out{output.data, gpu, 1, iq, &bins, nullptr, 0};
    DLTensor status{flags.data, gpu, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};
    for (int i = 0; i < 10; ++i) input[i] = {float(i), float(i % 2)};
    reference[0] = {1, .5};
    reference[1] = {2, -.25};
    reference[2] = {-1, .75};
    const auto valid = [&](const DLTensor& source, const DLTensor& destination) {
      pulse_compress<float>(source,
                            ref,
                            destination,
                            status,
                            -1,
                            CompressionOutput::valid,
                            CompressionNormalization::none,
                            stream.value);
    };
    valid(in, out);
    std::int64_t first = 5, first_bins = 3, second = 7, second_bins = 5;
    DLTensor chunk{input.data, gpu, 1, iq, &first, nullptr, 0};
    DLTensor dst{split.data, gpu, 1, iq, &first_bins, nullptr, 0};
    valid(chunk, dst);
    chunk.shape = &second;
    chunk.byte_offset = 3 * sizeof(Complex);
    dst.shape = &second_bins;
    dst.byte_offset = 3 * sizeof(Complex);
    valid(chunk, dst);
    check(cudaStreamSynchronize(stream.value));
    for (int i = 0; i < 8; ++i)
      require(std::abs(output[i] - split[i]) < 1e-5f, "Caller overlap changed a valid lag");

    curf_error error = CURF_ERROR_INIT;
    DLTensor alias = out;
    alias.data = in.data;
    require(curf_pulse_compress(&in,
                                &ref,
                                &alias,
                                &status,
                                -1,
                                CURF_COMPRESSION_VALID,
                                CURF_COMPRESSION_NONE,
                                stream.value,
                                &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Output alias must fail");
    curf_processing_requirements req{};
    req.flags = 99;
    std::int64_t extent = 123;
    require(curf_pulse_compress_requirements(&in,
                                             &ref,
                                             -1,
                                             CURF_COMPRESSION_VALID,
                                             CURF_COMPRESSION_NONE,
                                             &req,
                                             &extent,
                                             0,
                                             &error) == CURF_ERROR_INVALID_ARGUMENT &&
                req.flags == 99 && extent == 123,
            "Failed query published output");

    std::int64_t empty[]{0, 10};
    DLTensor empty_batch{nullptr, gpu, 2, iq, empty, nullptr, 0};
    reference[0] = {std::numeric_limits<float>::infinity(), 0};
    pulse_compress<float>(empty_batch, ref, empty_batch, status, stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == CURF_REFERENCE_NONFINITE, "Empty batch skipped reference validation");

    for (const float value :
         {std::numeric_limits<float>::max(), std::numeric_limits<float>::denorm_min()}) {
      reference[0] = {value, 0};
      m = 1;
      pulse_compress<float>(empty_batch,
                            ref,
                            empty_batch,
                            status,
                            -1,
                            CompressionOutput::input_length,
                            CompressionNormalization::unit_peak,
                            stream.value);
      check(cudaStreamSynchronize(stream.value));
      require(flags[0] == CURF_REFERENCE_INVALID_NORMALIZATION,
              "Unit-peak overflow or subnormal gain must be reported");
    }
  }

  void check_broadcast() {
    using Complex = std::complex<float>;
    const DLDevice gpu{kDLCUDAManaged, 0};
    const DLDataType iq{kDLComplex, 64, 1};
    const DLDataType flag_type{kDLUInt, 32, 1};
    std::int64_t dims[]{2, 5, 3};
    Buffer<Complex> input(30), output(30), reference(6);
    Buffer<std::uint32_t> flags(3);
    for (int i = 0; i < 30; ++i) input[i] = {float(i + 1), 0};
    DLTensor in{input.data, gpu, 3, iq, dims, nullptr, 0};
    DLTensor out{output.data, gpu, 3, iq, dims, nullptr, 0};
    Stream stream;
    for (const bool per_channel : {false, true}) {
      std::int64_t ref_dims[]{per_channel ? 2 : 1, 2, per_channel ? 1 : 3};
      std::int64_t status_dims[]{ref_dims[0], ref_dims[2]};
      const auto rows = ref_dims[0] * ref_dims[2];
      for (int i = 0; i < 2 * rows; ++i) reference[i] = {};
      for (int row = 0; row < rows; ++row)
        reference[per_channel ? 2 * row : row] = {float(row + 1), 0};
      DLTensor ref{reference.data, gpu, 3, iq, ref_dims, nullptr, 0};
      DLTensor status{flags.data, gpu, 2, flag_type, status_dims, nullptr, 0};
      const auto req = pulse_compress_requirements<float>(in, ref, 1);
      require(
          req.validation_status->shape == std::vector<std::int64_t>{status_dims[0], status_dims[1]},
          "Broadcast status shape differs");
      pulse_compress<float>(in,
                            ref,
                            out,
                            status,
                            1,
                            CompressionOutput::input_length,
                            CompressionNormalization::none,
                            stream.value);
      check(cudaStreamSynchronize(stream.value));
      for (int i = 0; i < 30; ++i) {
        const auto row = per_channel ? i / 15 : i % 3;
        require(flags[row] == CURF_REFERENCE_SUCCESS &&
                    std::abs(output[i] - input[i] * float(row + 1)) < 2e-5f,
                "Broadcast reference assignment differs");
      }
    }
  }

  void check_prepared_replay() {
    using Complex = std::complex<float>;
    Stream stream;
    Buffer<Complex> input(5), reference(3), expected(7), output(7);
    Buffer<std::uint32_t> flags(1);
    const auto in = vector_view(input, 5);
    const auto ref = vector_view(reference, 3);
    const auto out = vector_view(output, 7);
    const auto oracle = vector_view(expected, 7);
    DLTensor status{flags.data, {kDLCUDAManaged, 0}, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};
    input[1] = {3, 1};
    reference[0] = {2, 1};
    reference[1] = {-1, 2};
    reference[2] = {1, 0};
    constexpr auto mode = CompressionOutput::full;
    constexpr auto normalization = CompressionNormalization::unit_peak;
    pulse_compress<float>(in.dl_tensor(),
                          ref.dl_tensor(),
                          oracle.dl_tensor(),
                          status,
                          -1,
                          mode,
                          normalization,
                          stream.value);
    check(cudaStreamSynchronize(stream.value));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    {
      PreparedPulseCompression<float> prepared(in.dl_tensor(),
                                               ref.dl_tensor(),
                                               -1,
                                               mode,
                                               normalization,
                                               stream.value);
      reference[0] = {std::numeric_limits<float>::infinity(), 0};

      check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
      bool refused = false;
      try {
        prepared.run(in.dl_tensor(), out.dl_tensor(), status);
      } catch (const curf::Error& error) {
        refused = error.status() == CURF_ERROR_NOT_SUPPORTED;
      }
      check(cudaStreamEndCapture(stream.value, &graph));
      check(cudaGraphDestroy(graph));
      require(refused, "Unwarmed prepared compression captured");
      prepared.run(in.dl_tensor(), out.dl_tensor(), status);
      check(cudaStreamSynchronize(stream.value));
      for (int i = 0; i < 7; ++i)
        require(std::abs(output[i] - expected[i]) < 1e-5f,
                "Prepared compression failed parity or reference ownership");

      check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
      prepared.run(in.dl_tensor(), out.dl_tensor(), status);
      check(cudaStreamEndCapture(stream.value, &graph));
      check(cudaGraphInstantiate(&exec, graph, 0));
      check(cudaGraphDestroy(graph));
    }

    // The graph keeps the coefficients, plan and workspace after dropping the host handle.
    for (const float scale : {2.0f, -3.0f}) {
      input[1] = Complex{3, 1} * scale;
      flags[0] = 99;
      check(cudaGraphLaunch(exec, stream.value));
      check(cudaStreamSynchronize(stream.value));
      require(flags[0] == CURF_REFERENCE_SUCCESS, "Prepared replay did not publish status");
      for (int i = 0; i < 7; ++i)
        require(std::abs(output[i] - expected[i] * scale) < 1e-5f,
                "Prepared replay retained stale input or lost its reference");
    }
    check(cudaGraphExecDestroy(exec));
  }

  template <typename Work>
  void require_error(curf_status expected, Work work, const char* message) {
    try {
      work();
    } catch (const curf::Error& error) {
      require(error.status() == expected, message);
      return;
    }
    require(false, message);
  }

  void check_prepared_invalid_reference() {
    using Complex = std::complex<double>;
    Stream stream;
    Buffer<Complex> input(8), reference(4), output(8);
    Buffer<std::uint32_t> flags(2);
    const DLDevice gpu{kDLCUDAManaged, 0};
    const DLDataType iq{kDLComplex, 128, 1};
    std::int64_t input_shape[]{2, 4}, ref_shape[]{2, 2}, status_shape[]{2};
    DLTensor in{input.data, gpu, 2, iq, input_shape, nullptr, 0};
    DLTensor ref{reference.data, gpu, 2, iq, ref_shape, nullptr, 0};
    DLTensor out{output.data, gpu, 2, iq, input_shape, nullptr, 0};
    DLTensor status{flags.data, gpu, 1, {kDLUInt, 32, 1}, status_shape, nullptr, 0};
    reference[0] = {std::numeric_limits<double>::infinity(), 0};
    PreparedPulseCompression<double> prepared(in,
                                              ref,
                                              -1,
                                              CompressionOutput::input_length,
                                              CompressionNormalization::unit_energy,
                                              stream.value);
    const auto check_failure = [&] {
      check(cudaStreamSynchronize(stream.value));
      require(
          flags[0] == CURF_REFERENCE_NONFINITE && flags[1] == CURF_REFERENCE_INVALID_NORMALIZATION,
          "Prepared invalid-reference status differs");
      for (int i = 0; i < 8; ++i)
        require(output[i] == Complex{}, "Prepared invalid-reference output is not zero");
    };
    const auto reset = [&] {
      for (int i = 0; i < 8; ++i) {
        input[i] = {double(i + 1), 1};
        output[i] = {99, 99};
      }
      flags[0] = flags[1] = 99;
    };
    reset();
    prepared.run(in, out, status);
    check_failure();

    for (int iteration = 0; iteration < 2; ++iteration) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
      prepared.run(in, out, status);
      check(cudaStreamEndCapture(stream.value, &graph));
      check(cudaGraphInstantiate(&exec, graph, 0));
      reset();
      check(cudaGraphLaunch(exec, stream.value));
      check_failure();
      require_error(
          CURF_ERROR_NOT_SUPPORTED,
          [&] { prepared.run(in, out, status); },
          "Live graph allowed eager run");
      require_error(
          CURF_ERROR_NOT_SUPPORTED,
          [&] { prepared.close(); },
          "Live graph allowed synchronous close");
      check(cudaGraphExecDestroy(exec));
      check(cudaGraphDestroy(graph));
      prepared.wait_for_graph_retirement();
      reset();
      prepared.run(in, out, status);
      check_failure();
    }
    prepared.close();
    prepared.close();
  }

  void check_prepared_layout_and_context() {
    using Complex = std::complex<double>;
    Stream other_stream;
    Buffer<Complex> input(8), reference(4), output(8);
    Buffer<std::uint32_t> flags(2);
    const DLDevice gpu{kDLCUDAManaged, 0};
    const DLDataType iq{kDLComplex, 128, 1};
    std::int64_t input_shape[]{2, 4}, ref_shape[]{1, 2}, status_shape[]{1};
    DLTensor in{input.data, gpu, 2, iq, input_shape, nullptr, 0};
    DLTensor ref{reference.data, gpu, 2, iq, ref_shape, nullptr, 0};
    DLTensor out{output.data, gpu, 2, iq, input_shape, nullptr, 0};
    DLTensor status{flags.data, gpu, 1, {kDLUInt, 32, 1}, status_shape, nullptr, 0};
    reference[0] = {2, -1};
    input[4] = {1, 2};
    constexpr auto mode = CURF_COMPRESSION_INPUT_LENGTH;
    constexpr auto norm = CURF_COMPRESSION_NONE;
    curf_prepared_pulse_compression* owner = nullptr;
    curf_error error = CURF_ERROR_INIT;
    require(curf_prepared_pulse_compression_create(&in,
                                                   &ref,
                                                   -1,
                                                   mode,
                                                   norm,
                                                   cudaStreamPerThread,
                                                   &owner,
                                                   &error) == CURF_SUCCESS,
            "Cannot create broadcast prepared double compression");
    const auto submit = [&](const DLTensor& view, cudaStream_t stream) {
      return curf_prepared_pulse_compression_run(owner, &view, &out, &status, stream, &error);
    };
    require(submit(in, other_stream.value) == CURF_ERROR_INVALID_ARGUMENT,
            "Prepared compression accepted another stream");
    std::int64_t wrong_shape[]{4, 2}, wrong_strides[]{1, 2};
    auto wrong = in;
    wrong.shape = wrong_shape;
    require(submit(wrong, cudaStreamPerThread) == CURF_ERROR_INVALID_ARGUMENT,
            "Prepared compression accepted a different shape");
    wrong.shape = input_shape;
    wrong.strides = wrong_strides;
    require(submit(wrong, cudaStreamPerThread) == CURF_ERROR_INVALID_ARGUMENT,
            "Prepared compression accepted different strides");

    CUdevice device{};
    CUcontext original = nullptr, other = nullptr, popped = nullptr;
    require(cuCtxGetCurrent(&original) == CUDA_SUCCESS && original &&
                cuCtxGetDevice(&device) == CUDA_SUCCESS &&
                cuCtxCreate(&other, nullptr, 0, device) == CUDA_SUCCESS,
            "Cannot create a second context for the prepared compression test");
    const auto foreign_result = submit(in, cudaStreamPerThread);
    require(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == other &&
                cuCtxDestroy(other) == CUDA_SUCCESS,
            "Cannot restore the prepared compression context");
    require(foreign_result == CURF_ERROR_INVALID_ARGUMENT,
            "Prepared compression accepted a different context");
    require(submit(in, cudaStreamPerThread) == CURF_SUCCESS,
            "Prepared compression failed after invalid submissions");
    require(
        curf_prepared_pulse_compression_close(&owner, &error) == CURF_SUCCESS && owner == nullptr,
        "Synchronous close failed to clear the C handle");
    require(flags[0] == CURF_REFERENCE_SUCCESS &&
                std::abs(output[4] - input[4] * std::conj(reference[0])) < 1e-12,
            "Prepared double broadcast result differs");

    ref_shape[0] = status_shape[0] = 2;
    reference[2] = {-1, 3};
    PreparedPulseCompression<double> per_row(in, ref);
    per_row.run(in, out, status);
    per_row.close();
    require(flags[0] == CURF_REFERENCE_SUCCESS && flags[1] == CURF_REFERENCE_SUCCESS &&
                std::abs(output[4] - input[4] * std::conj(reference[2])) < 1e-12,
            "Prepared double per-row reference result differs");
  }

  void check_invalid_shapes() {
    std::int64_t input_shape[]{2, 4}, ref_shape[]{2, 5};
    const DLTensor input{nullptr, {kDLCUDA, 0}, 2, {kDLComplex, 64, 1}, input_shape, nullptr, 0};
    const DLTensor reference{nullptr, {kDLCUDA, 0}, 2, {kDLComplex, 64, 1}, ref_shape, nullptr, 0};
    require_error(
        CURF_ERROR_INVALID_ARGUMENT,
        [&] { pulse_compress_requirements<float>(input, reference, -1, CompressionOutput::valid); },
        "Valid correlation accepted M > N");
    ref_shape[0] = 3;
    require_error(
        CURF_ERROR_INVALID_ARGUMENT,
        [&] { pulse_compress_requirements<float>(input, reference); },
        "Compression accepted a non-broadcastable reference");
  }

  template <typename T, bool narrow_band = false>
  void check_weighted() {
    using Value = std::complex<T>;
    using Wide = std::complex<double>;
    constexpr std::int64_t n = 11, m = 3, taps = 6, first = -3;
    constexpr std::int64_t g = narrow_band ? 16384 : 512;
    constexpr double lo = narrow_band ? .46875 : -.25;
    constexpr double hi = narrow_band ? .484375 : .25;
    constexpr auto first_bin = static_cast<std::int64_t>(lo * g);
    constexpr auto last_bin = static_cast<std::int64_t>(hi * g);
    Stream stream;
    Buffer<Value> input(n), reference(m), output(n + taps - 1);
    Buffer<T> weights(g);
    Buffer<std::uint32_t> flags(1);
    const auto in = vector_view(input, n);
    const auto ref = vector_view(reference, m);
    const auto coefficients = vector_view(weights, g);
    DLTensor status{flags.data, {kDLCUDAManaged, 0}, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};
    for (int i = 0; i < n; ++i) input[i] = {T(i), T(i % 3 - 1)};
    reference[0] = {1, -1};
    reference[1] = {-2, .25};
    reference[2] = {.5, 1};

    std::array<Wide, taps> filter{};
    const auto add_bin = [&](std::int64_t k, std::int64_t grid, T weight) {
      Wide spectrum{};
      for (int j = 0; j < m; ++j)
        spectrum += Wide(reference[j]) * std::polar(1.0, -2 * std::numbers::pi * k * j / grid);
      for (int j = 0; j < taps; ++j)
        filter[j] += static_cast<double>(weight) * std::conj(spectrum) *
                     std::polar(1.0, 2 * std::numbers::pi * k * (first + j) / grid) /
                     static_cast<double>(grid);
    };
    for (std::int64_t k = -g / 2; k < g / 2; ++k) {
      weights[k + g / 2] = 0;
      if (k < first_bin || k > last_bin) continue;
      const double phase = 2 * std::numbers::pi * (k - first_bin) / (last_bin - first_bin);
      const auto weight =
          static_cast<T>(narrow_band ? .5 - .5 * std::cos(phase) : .54 - .46 * std::cos(phase));
      weights[k + g / 2] = weight;
      add_bin(k, g, weight);
    }
    if constexpr (narrow_band) {
      for (int i = 0; i < n; ++i) input[i] = {};
      for (int i = 0; i < m; ++i) input[3 + i] = reference[i];
      for (int i = 0; i < 2; ++i) input[n - 2 + i] = reference[i] * T{.5};
    }
    const WindowSpec window(narrow_band ? WindowType::hann : WindowType::hamming,
                            30,
                            std::nullopt,
                            4,
                            .5,
                            WindowNormalization::none);
    const PulseWeighting generated(taps, window, 1.0, lo, hi);
    const PulseWeighting supplied(taps, coefficients.dl_tensor(), SpectrumOrdering::centered);
    const auto compare = [&](std::int64_t origin,
                             std::int64_t bins,
                             CompressionNormalization normalization,
                             T scale = 1) {
      check(cudaStreamSynchronize(stream.value));
      require(flags[0] == CURF_REFERENCE_SUCCESS, "Weighted reference status differs");
      Wide divisor{1, 0};
      if (normalization == CompressionNormalization::unit_peak) {
        divisor = {};
        for (int j = 0; j < m; ++j) divisor += filter[-first - j] * Wide(reference[j]);
      } else if (normalization == CompressionNormalization::unit_energy) {
        double energy = 0;
        for (const auto value : filter) energy += std::norm(value);
        divisor = std::sqrt(energy);
      }
      for (std::int64_t i = 0; i < bins; ++i) {
        Wide expected{};
        for (int j = 0; j < taps; ++j) {
          const auto src = origin + i - first - j;
          if (src >= 0 && src < n) expected += filter[j] * Wide(input[src]);
        }
        require(std::abs(Wide(output[i]) - expected * double(scale) / divisor) <
                    (sizeof(T) == 4 ? 4e-5 : 2e-12),
                "Weighted convolution differs from independent DFT and direct oracle");
      }
    };
    for (const auto mode :
         {CompressionOutput::full, CompressionOutput::valid, CompressionOutput::input_length}) {
      const auto origin = mode == CompressionOutput::full    ? first
                          : mode == CompressionOutput::valid ? first + taps - 1
                                                             : 0;
      const auto bins = mode == CompressionOutput::full    ? n + taps - 1
                        : mode == CompressionOutput::valid ? n - taps + 1
                                                           : n;
      const auto out = vector_view(output, bins);
      for (const auto norm : {CompressionNormalization::none,
                              CompressionNormalization::unit_energy,
                              CompressionNormalization::unit_peak}) {
        for (const auto* weighting : {&generated, &supplied}) {
          const auto req = pulse_compress_requirements<T>(in.dl_tensor(),
                                                          ref.dl_tensor(),
                                                          *weighting,
                                                          -1,
                                                          mode,
                                                          norm);
          require(req.first_lag == origin &&
                      req.tensors.output.shape == std::vector<std::int64_t>{bins} &&
                      req.tensors.validation_status->shape.empty(),
                  "Weighted crops or requirements differ");
          pulse_compress<T>(in.dl_tensor(),
                            ref.dl_tensor(),
                            *weighting,
                            out.dl_tensor(),
                            status,
                            -1,
                            mode,
                            norm,
                            stream.value);
          compare(origin, bins, norm);
        }
      }
    }

    // Two chunks share taps - 1 samples and emit consecutive valid lags.
    constexpr std::int64_t chunk_bins = 2;
    std::int64_t chunk_samples = taps + chunk_bins - 1;
    const auto chunk_out = vector_view(output, chunk_bins);
    auto chunk = in.dl_tensor();
    chunk.shape = &chunk_samples;
    for (std::int64_t start : {std::int64_t{0}, chunk_bins}) {
      chunk.byte_offset = start * sizeof(Value);
      pulse_compress<T>(chunk,
                        ref.dl_tensor(),
                        generated,
                        chunk_out.dl_tensor(),
                        status,
                        -1,
                        CompressionOutput::valid,
                        CompressionNormalization::none,
                        stream.value);
      compare(first + taps - 1 + start, chunk_bins, CompressionNormalization::none);
    }

    if constexpr (narrow_band) {
      PreparedPulseCompression<T> full(in.dl_tensor(),
                                       ref.dl_tensor(),
                                       generated,
                                       -1,
                                       CompressionOutput::full,
                                       CompressionNormalization::none,
                                       stream.value);
      const auto meta = full.requirements();
      require(full.first_lag() == first && meta.first_lag == first &&
                  meta.tensors.output.shape == std::vector<std::int64_t>{n + taps - 1},
              "Prepared full output lost the asymmetric lag origin");
      full.close();
    }
    const auto out = vector_view(output, n);
    PreparedPulseCompression<T> prepared(in.dl_tensor(),
                                         ref.dl_tensor(),
                                         supplied,
                                         -1,
                                         CompressionOutput::input_length,
                                         CompressionNormalization::none,
                                         stream.value);
    weights[g / 2] = std::numeric_limits<T>::quiet_NaN();
    prepared.run(in.dl_tensor(), out.dl_tensor(), status);
    compare(0, n, CompressionNormalization::none);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    require(prepared.first_lag() == 0, "Prepared metadata query failed during graph capture");
    prepared.run(in.dl_tensor(), out.dl_tensor(), status);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (const T multiplier : {T{2}, T{-3}}) {
      for (int i = 0; i < n; ++i) input[i] = Value{T(i), T(i % 3 - 1)} * multiplier;
      flags[0] = 99;
      check(cudaGraphLaunch(executable, stream.value));
      compare(0, n, CompressionNormalization::none);
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    prepared.wait_for_graph_retirement();
    prepared.close();
    pulse_compress<T>(in.dl_tensor(),
                      ref.dl_tensor(),
                      supplied,
                      out.dl_tensor(),
                      status,
                      -1,
                      CompressionOutput::input_length,
                      CompressionNormalization::none,
                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == CURF_REFERENCE_NONFINITE, "Weighted nonfinite input was accepted");
    for (int i = 0; i < n; ++i)
      require(output[i] == Value{}, "Invalid weighted output is not zero");

    for (int i = 0; i < g; ++i) weights[i] = 0;
    pulse_compress<T>(in.dl_tensor(),
                      ref.dl_tensor(),
                      supplied,
                      out.dl_tensor(),
                      status,
                      -1,
                      CompressionOutput::input_length,
                      CompressionNormalization::unit_peak,
                      stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(flags[0] == CURF_REFERENCE_INVALID_NORMALIZATION,
            "Weighted zero response accepted unit peak");
    for (int i = 0; i < n; ++i)
      require(output[i] == Value{}, "Invalid weighted normalization did not zero output");

    // An odd, prime design grid with asymmetric naturally ordered weights.
    constexpr std::int64_t odd_grid = 13;
    const auto odd = vector_view(weights, odd_grid);
    filter.fill({});
    for (std::int64_t k = 0; k < odd_grid; ++k) {
      weights[k] = T(k + 1) / T(odd_grid);
      add_bin(k, odd_grid, weights[k]);
    }
    const PulseWeighting uncentered(taps, odd.dl_tensor(), SpectrumOrdering::uncentered);
    pulse_compress<T>(in.dl_tensor(),
                      ref.dl_tensor(),
                      uncentered,
                      out.dl_tensor(),
                      status,
                      stream.value);
    compare(0, n, CompressionNormalization::none);
  }

  void check_weighted_broadcast(bool shared) {
    using Value = std::complex<float>;
    Stream stream;
    constexpr int pulses = 35, channels = 2, samples = 4, grid = 3;
    constexpr int count = channels * samples * pulses;
    Buffer<Value> input(count), reference(channels), output(count);
    Buffer<float> weights(1 + 2 * grid * pulses);
    Buffer<std::uint32_t> flags(2 * channels * pulses);
    const DLDevice gpu{kDLCUDAManaged, 0};
    const DLDataType iq{kDLComplex, 64, 1};
    std::int64_t input_shape[]{channels, samples, pulses};
    std::int64_t ref_shape[]{shared ? 1 : channels, 1, 1}, weight_shape[]{1, grid, pulses};
    std::int64_t weight_strides[]{1, 2 * pulses, 2};
    std::int64_t status_shape[]{shared ? 1 : channels, pulses}, status_strides[]{2 * pulses, 2};
    DLTensor in{input.data, gpu, 3, iq, input_shape, nullptr, 0};
    DLTensor ref{reference.data, gpu, 3, iq, ref_shape, nullptr, 0};
    DLTensor out{output.data, gpu, 3, iq, input_shape, nullptr, 0};
    DLTensor
        taps{weights.data, gpu, 3, {kDLFloat, 32, 1}, weight_shape, weight_strides, sizeof(float)};
    DLTensor status{flags.data, gpu, 2, {kDLUInt, 32, 1}, status_shape, status_strides, 0};
    for (int i = 0; i < count; ++i) input[i] = {float(i % 11 + 1), -.5F};
    reference[0] = {1, 1};
    reference[1] = {2, -1};
    for (int bin = 0; bin < grid; ++bin)
      for (int pulse = 0; pulse < pulses; ++pulse)
        weights[1 + 2 * (bin * pulses + pulse)] =
            pulse == 34 ? 0.F : (pulse % 2 == 0 ? -1.F : 1.F) * (pulse + 1.F);
    weights[1 + 2 * (pulses + 33)] = std::numeric_limits<float>::quiet_NaN();
    const PulseWeighting weighting(1, taps, SpectrumOrdering::centered);
    const auto req = pulse_compress_requirements<float>(in, ref, weighting, 1);
    require(req.tensors.validation_status->shape ==
                std::vector<std::int64_t>{shared ? 1 : channels, pulses},
            "Broadcast union shape differs");
    const auto design = weighting.c_record();
    curf_weighted_compression_requirements failed{};
    failed.first_lag = 99;
    std::int64_t output_sizes[]{91, 92, 93}, flag_sizes[]{81, 82};
    curf_error error = CURF_ERROR_INIT;
    require(curf_pulse_compress_weighted_requirements(&in,
                                                      &ref,
                                                      &design,
                                                      1,
                                                      CURF_COMPRESSION_INPUT_LENGTH,
                                                      CURF_COMPRESSION_NONE,
                                                      &failed,
                                                      output_sizes,
                                                      3,
                                                      flag_sizes,
                                                      1,
                                                      &error) == CURF_ERROR_INVALID_ARGUMENT &&
                failed.first_lag == 99 && output_sizes[0] == 91 && flag_sizes[0] == 81,
            "Failed weighted query changed output metadata");
    auto aliased = out;
    aliased.data = input.data;
    require(curf_pulse_compress_weighted(&in,
                                         &ref,
                                         &design,
                                         &aliased,
                                         &status,
                                         1,
                                         CURF_COMPRESSION_INPUT_LENGTH,
                                         CURF_COMPRESSION_NONE,
                                         stream.value,
                                         &error) == CURF_ERROR_INVALID_ARGUMENT,
            "Weighted compression accepted aliased output");
    const auto compare = [&] {
      check(cudaStreamSynchronize(stream.value));
      for (int i = 0; i < count; ++i) {
        const auto pulse = i % pulses;
        const auto channel = shared ? 0 : i / (samples * pulses);
        const auto expected = pulse >= 33 ? Value{}
                                          : input[i] * std::conj(reference[channel]) /
                                                std::abs(reference[channel]) *
                                                (pulse % 2 == 0 ? -1.F : 1.F);
        require(std::abs(output[i] - expected) < 4e-5F, "Weighted broadcast result differs");
        const auto flag = pulse == 33   ? CURF_REFERENCE_NONFINITE
                          : pulse == 34 ? CURF_REFERENCE_INVALID_NORMALIZATION
                                        : CURF_REFERENCE_SUCCESS;
        require(flags[2 * (pulses * channel + pulse)] == flag, "Weighted broadcast status differs");
      }
    };
    pulse_compress<float>(in,
                          ref,
                          weighting,
                          out,
                          status,
                          1,
                          CompressionOutput::input_length,
                          CompressionNormalization::unit_energy,
                          stream.value);
    compare();
    PreparedPulseCompression<float> prepared(in,
                                             ref,
                                             weighting,
                                             1,
                                             CompressionOutput::input_length,
                                             CompressionNormalization::unit_energy,
                                             stream.value);
    const auto prepared_req = prepared.requirements();
    require(
        prepared.first_lag() == 0 && prepared_req.first_lag == 0 &&
            prepared_req.tensors.output.shape == req.tensors.output.shape &&
            prepared_req.tensors.validation_status->shape == req.tensors.validation_status->shape,
        "Prepared weighted requirements differ");
    prepared.run(in, out, status);
    compare();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    prepared.run(in, out, status);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    for (int i = 0; i < count; ++i) {
      input[i] += Value{1, -1};
      output[i] = {-99, 1};
    }
    check(cudaGraphLaunch(executable, stream.value));
    compare();
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    prepared.wait_for_graph_retirement();
    prepared.close();
  }

  template <typename T>
  void check_axes() {
    using namespace curf::coordinates;
    for (const std::int64_t bins : {5, 6}) {
      Stream stream;
      Buffer<T> values(bins);
      auto vector = vector_view(values, bins);
      DLTensor out = vector.dl_tensor();
      constexpr double interval = 0.002;
      constexpr double tolerance = sizeof(T) == 4 ? 1e-5 : 1e-12;
      for (const auto ordering : {SpectrumOrdering::centered, SpectrumOrdering::uncentered}) {
        generate_doppler_frequency_axis<T>(out, interval, ordering, stream.value);
        check(cudaStreamSynchronize(stream.value));
        for (std::int64_t i = 0; i < bins; ++i) {
          const auto k = ordering == SpectrumOrdering::centered ? i - bins / 2
                         : i * 2 >= bins                        ? i - bins
                                                                : i;
          require(std::abs(values[i] - k / (interval * bins)) < tolerance, "Doppler axis differs");
        }
      }
      generate_pulsed_range_axis<T>(out, 10e6, -2e-7, 300e6, stream.value);
      check(cudaStreamSynchronize(stream.value));
      for (std::int64_t i = 0; i < bins; ++i)
        require(std::abs(values[i] - 15.0 * (i - 2)) < tolerance, "Pulsed range axis differs");
    }
  }
}  // namespace

int main() {
  for (const auto mode :
       {CompressionOutput::input_length, CompressionOutput::full, CompressionOutput::valid}) {
    for (const auto norm : {CompressionNormalization::none,
                            CompressionNormalization::unit_energy,
                            CompressionNormalization::unit_peak}) {
      check_correlation<float>(7, 4, mode, norm, true, false);
      check_correlation<double>(8, 3, mode, norm, false, false);
    }
  }
  check_correlation<float>(3,
                           6,
                           CompressionOutput::input_length,
                           CompressionNormalization::none,
                           false,
                           true);
  check_correlation<double>(3,
                            6,
                            CompressionOutput::full,
                            CompressionNormalization::unit_peak,
                            true,
                            false);
  check_validation_and_capture();
  check_delay_doppler_composition();
  check_empty_and_overlap();
  check_broadcast();
  check_prepared_replay();
  check_prepared_invalid_reference();
  check_prepared_layout_and_context();
  check_invalid_shapes();
  check_weighted<float>();
  check_weighted<double>();
  check_weighted<double, true>();
  check_weighted_broadcast(false);
  check_weighted_broadcast(true);
  check_axes<float>();
  check_axes<double>();
}
