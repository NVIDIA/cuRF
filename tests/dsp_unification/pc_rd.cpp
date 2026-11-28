// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <complex>
#include <cstdio>
#include <curf/core/allocator.hpp>
#include <curf_internal/prepared_fft.hpp>
#include <limits>
#include <numbers>
#include <pulse_doppler/pc_rd.hpp>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
  using namespace curf;
  using namespace curf::dsp;
  using Sample = std::complex<float>;

  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }

  void check(Status status) {
    if (!is_ok(status)) throw std::runtime_error(status.message);
  }

  struct Fixture {
    Stream stream;
    MemoryPool pool;

    Fixture() {
      check(Stream::create(0, stream));
      check(MemoryPool::create({Device::cuda, 0, 4u << 20}, pool));
    }

    Tensor allocate(DType type, std::span<const std::int64_t> shape) {
      Tensor value;
      check(Tensor::allocate(pool, type, shape, stream, value));
      return value;
    }

    Tensor role(const TensorLayout& layout, DType type = DType::c64) {
      return allocate(type, {layout.shape.data(), layout.rank});
    }

    Tensor workspace(std::size_t bytes) {
      return bytes ? allocate(DType::u8, std::array{static_cast<std::int64_t>(bytes)}) : Tensor{};
    }

    void upload(Tensor& out, std::span<const Sample> input) {
      check(cuda_status(cudaMemcpyAsync(out.data(),
                                        input.data(),
                                        input.size_bytes(),
                                        cudaMemcpyHostToDevice,
                                        stream.handle())));
    }

    std::vector<Sample> download(Tensor& in) {
      std::vector<Sample> output(in.layout().elements);
      check(cuda_status(cudaMemcpyAsync(output.data(),
                                        in.data(),
                                        output.size() * sizeof(Sample),
                                        cudaMemcpyDeviceToHost,
                                        stream.handle())));
      check(stream.synchronize());
      return output;
    }
  };

  template <typename T, bool Real>
  void compact_fft_rows(Fixture& f, cufftType type) {
    using Input = std::conditional_t<Real, T, std::complex<T>>;
    constexpr std::int64_t rows = 3;
    for (const std::int64_t length : {1, 6, 9, 11}) {
      const std::int64_t bins = Real ? length / 2 + 1 : length;
      Tensor source = f.allocate(Real ? (sizeof(T) == 4 ? DType::f32 : DType::f64)
                                      : (sizeof(T) == 4 ? DType::c64 : DType::c128),
                                 std::array{rows, length});
      Tensor output = f.allocate(sizeof(T) == 4 ? DType::c64 : DType::c128, std::array{rows, bins});
      std::vector<Input> input(rows * length);
      for (std::int64_t row = 0; row < rows; ++row) {
        if constexpr (Real)
          input[row * length + row % length] = static_cast<T>(row + 1);
        else
          input[row * length + row % length] = Input(static_cast<T>(row + 1), T{-0.5});
      }
      std::vector<std::complex<T>> actual(rows * bins);
      curf::detail::PreparedFftPlan plan;
      std::size_t bytes = 0, estimate = 0;
      bool estimated = false;
      require(
          plan.prepare(length, rows, type, bytes, &estimate, &estimated).code == CUFFT_SUCCESS &&
              estimated,
          "Compact FFT estimation or plan failed");
      curf::detail::PreparedFftPlan without_estimate;
      std::size_t bytes_without_estimate = 0;
      require(without_estimate.prepare(length, rows, type, bytes_without_estimate).code ==
                      CUFFT_SUCCESS &&
                  bytes_without_estimate == bytes && without_estimate.close().code == CUFFT_SUCCESS,
              "Requesting an estimate changed the required workspace");
      Tensor workspace = f.workspace(bytes);
      require(plan.bind(f.stream.handle(), workspace.data()).code == CUFFT_SUCCESS,
              "Compact FFT binding failed");
      check(cuda_status(cudaMemcpyAsync(source.data(),
                                        input.data(),
                                        input.size() * sizeof(Input),
                                        cudaMemcpyHostToDevice,
                                        f.stream.handle())));
      require(plan.submit(source.data(), output.data(), CUFFT_FORWARD).code == CUFFT_SUCCESS,
              "Compact FFT submission failed");
      check(cuda_status(cudaMemcpyAsync(actual.data(),
                                        output.data(),
                                        actual.size() * sizeof(actual[0]),
                                        cudaMemcpyDeviceToHost,
                                        f.stream.handle())));
      check(f.stream.synchronize());
      require(plan.close().code == CUFFT_SUCCESS, "Compact FFT close failed");
      for (std::int64_t row = 0; row < rows; ++row)
        for (std::int64_t bin = 0; bin < bins; ++bin) {
          const double phase = -2 * std::numbers::pi * bin * (row % length) / length;
          const std::complex<double> amplitude(input[row * length + row % length]);
          const std::complex<double> expected = amplitude * std::polar(1.0, phase);
          require(std::abs(std::complex<double>(actual[row * bins + bin]) - expected) <
                      50 * std::numeric_limits<T>::epsilon(),
                  "Compact FFT batch distance or output shape differs");
        }
    }
  }

  void fft_plan_states(const Stream& stream) {
    curf::detail::PreparedFftPlan plan;
    const auto invalid = [&] {
      return plan.bind(stream.handle(), nullptr).code == CUFFT_INVALID_PLAN &&
             plan.submit(nullptr, nullptr, CUFFT_FORWARD).code == CUFFT_INVALID_PLAN;
    };
    require(invalid(), "Default FFT plan must reject execution");
    std::size_t workspace = 42, estimate = 42;
    bool estimated = true;
    require(plan.prepare(0, 0, CUFFT_C2C, workspace, &estimate, &estimated).code ==
                    CUFFT_INVALID_VALUE &&
                invalid(),
            "Failed FFT preparation must reject execution");
    constexpr std::int64_t too_large = std::int64_t{std::numeric_limits<int>::max()} + 1;
    const auto rejects = [&](std::int64_t length, std::int64_t batch, cufftType type) {
      return plan.prepare(length, batch, type, workspace).code == CUFFT_INVALID_VALUE &&
             !plan.created() && invalid();
    };
    require(rejects(too_large, 1, CUFFT_C2C) && rejects(1, too_large, CUFFT_C2C) &&
                rejects(1, -1, CUFFT_C2C) && rejects(1, 1, CUFFT_C2R) && rejects(1, 1, CUFFT_Z2D),
            "Compact FFT accepted an unsupported axis or transform type");
    require(plan.prepare(1, 0, CUFFT_C2C, workspace, &estimate, &estimated).code == CUFFT_SUCCESS &&
                plan.created() && !plan.planned() && !workspace && !estimate && !estimated &&
                plan.bind(stream.handle(), nullptr).code == CUFFT_SUCCESS &&
                plan.submit(nullptr, nullptr, CUFFT_FORWARD).code == CUFFT_SUCCESS,
            "Zero-batch FFT is a valid no-op with zero workspace");
    require(plan.close().code == CUFFT_SUCCESS && invalid(),
            "Closed FFT plan must reject execution");
    require(plan.prepare(509, 3, CUFFT_C2C, workspace).code == CUFFT_SUCCESS && plan.planned(),
            "Batched FFT plan failed to prepare");
    require(plan.prepare(509, 3, CUFFT_C2C, workspace).code == CUFFT_INVALID_PLAN,
            "Duplicate FFT preparation must be rejected");
    if (workspace)
      require(plan.bind(stream.handle(), nullptr).code == CUFFT_INVALID_VALUE,
              "FFT plan accepted a missing required workspace");
    require(plan.close().code == CUFFT_SUCCESS, "Batched FFT plan failed to close");
  }

  void fft_axis_limits() {
    constexpr std::int64_t beyond_int = std::int64_t{std::numeric_limits<int>::max()} + 1;
    PcShape pc;
    RdShape rd;
    require(
        describe_pc({1, 1, beyond_int, 1}, pc).code == StatusCode::not_supported &&
            describe_pc({1, 1, (beyond_int / 2) + 1, 1}, pc).code == StatusCode::not_supported &&
            describe_pc({65536, 32768, 1, 1}, pc).code == StatusCode::not_supported &&
            describe_rd({1, beyond_int, 1}, rd).code == StatusCode::not_supported &&
            describe_rd({beyond_int, 1, 1}, rd).code == StatusCode::not_supported,
        "PC/RD accepted a cuFFT axis exceeding INT_MAX");
    check(describe_pc({65536, 1, 65536, 1}, pc));
    check(describe_rd({65536, 65536, 1}, rd));
    require(pc.full_output.elements >= static_cast<std::size_t>(beyond_int) &&
                rd.full_output.elements >= static_cast<std::size_t>(beyond_int),
            "PC/RD must accept large layouts with supported cuFFT axes");
  }

  void pulse_compression_normalization(Fixture& f) {
    PulseCompression pc;
    PcRequirements req;
    check(pc.plan({1, 1, 2, 1}, f.stream, req));
    const PcShape& shape = req.shape;
    PcStorage storage{f.role(shape.filter_time),
                      f.role(shape.matched_spectrum),
                      f.role(shape.rx_pad),
                      f.role(shape.rx_fft),
                      f.workspace(req.workspace_bytes)};
    Tensor tx = f.allocate(DType::c64, std::array<std::int64_t, 1>{1});
    Tensor rx = f.role(shape.rx_pad);
    Tensor full = f.role(shape.full_output), result;
    f.upload(tx, std::array{Sample{1.f, 0.f}});
    check(pc.prepare(tx, storage));
    const Sample value{0x1.37bd24p-6f, -0x1.c325fep+10f};
    f.upload(rx, std::array{value, Sample{}});
    check(pc.apply(rx, full, result, f.stream));
    const Sample normalized = (value * 2.f) / Sample{2.f, 0.f};
    require(f.download(full)[0] == normalized * Sample{.8739f, 0.f},
            "PC differs from two-step FP32 normalization");
    for (const float nonfinite :
         {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
      f.upload(rx, std::array{Sample{nonfinite, 0.f}, Sample{}});
      result.reset();
      check(pc.apply(rx, full, result, f.stream));
      const Sample actual = f.download(full)[0];
      require(!std::isfinite(actual.real()) || !std::isfinite(actual.imag()),
              "PC concealed nonfinite input");
    }
    check(pc.finish());
  }

  void pulse_compression(Fixture& f, bool tapered) {
    const std::array<float, 3> taper =
        tapered ? std::array{.25f, .5f, 1.f} : std::array{1.f, 1.f, 1.f};
    PcConfig config{tapered ? 1 : 2,
                    tapered ? 1 : 3,
                    tapered ? 5 : 8,
                    3,
                    {tapered ? TaperFamily::custom : TaperFamily::none}};
    if (tapered)
      config.taper.coefficients =
          std::make_shared<const std::vector<double>>(taper.begin(), taper.end());
    PulseCompression pc;
    PcRequirements req;
    check(pc.plan(config, f.stream, req));
    const auto& shape = req.shape;
    PcStorage storage{f.role(shape.filter_time),
                      f.role(shape.matched_spectrum),
                      f.role(shape.rx_pad),
                      f.role(shape.rx_fft),
                      f.workspace(req.workspace_bytes)};
    Tensor tx = f.allocate(DType::c64, std::array<std::int64_t, 1>{3});
    Tensor rx = f.allocate(DType::c64, std::array{config.channels, config.pulses, config.samples});
    Tensor full = f.role(shape.full_output);
    const std::int64_t impulse = tapered ? 2 : config.samples - 1;
    std::vector<Sample> received(rx.layout().elements);
    for (std::int64_t row = 0; row < shape.fft_batch; ++row)
      received[row * config.samples + impulse] = {float(row + 2), -1.f};
    f.upload(rx, received);
    std::array<Sample, 3> reference{{{1, 2}, {2, -3}, {-1, -2}}};
    for (int repetition : {0, 1}) {
      if (repetition) reference = {{{2, -2}, {1, 1}, {1, 3}}};
      f.upload(tx, reference);
      check(repetition ? pc.rebuild_filter() : pc.prepare(tx, storage));
      Tensor result;
      check(pc.apply(rx, full, result, f.stream));
      require(result.layout().shape[2] == config.samples - 2 &&
                  result.data() == static_cast<Sample*>(full.data()) + 2,
              "Pulse compression circular crop differs");
      const auto actual = f.download(full);
      for (std::int64_t row = 0; row < shape.fft_batch; ++row)
        for (std::int64_t n = 0; n < shape.fft_length; ++n) {
          Sample expected{};
          for (std::int64_t tap = 0; tap < config.waveform_length; ++tap)
            if (n == (impulse + config.waveform_length - 1 - tap) % shape.fft_length)
              expected = received[row * config.samples + impulse] * std::conj(reference[tap]) *
                         taper[tap] * .8739f;
          require(std::abs(actual[row * shape.fft_length + n] - expected) <
                      2e-6f * (1 + std::abs(expected)),
                  "Per-row circular matched-filter impulse response differs");
        }
    }
    check(pc.finish());
  }

  void doppler(Fixture& f, std::int64_t batches, std::int64_t pulses) {
    RangeDoppler rd;
    RdRequirements req;
    const bool hamming = batches > 1;
    check(rd.plan({batches, pulses, 2, {hamming ? TaperFamily::hamming : TaperFamily::rectangular}},
                  f.stream,
                  req));
    const auto& shape = req.shape;
    if (!batches)
      require(req.doppler_plan.disposition == PcRdPlanDisposition::created_unplanned &&
                  req.workspace_bytes == 0,
              "Empty Doppler plan disposition differs");
    RdStorage storage{f.role(shape.window, DType::f32),
                      f.role(shape.windowed_permuted),
                      f.role(shape.fft_permuted),
                      f.workspace(req.workspace_bytes)};
    check(rd.prepare(storage));
    Tensor input = f.allocate(DType::c64, std::array{batches, pulses, std::int64_t{2}});
    Tensor output = f.role(shape.full_output), result;
    std::vector<Sample> samples(input.layout().elements);
    for (std::size_t i = 0; i < samples.size(); ++i) samples[i] = {float(i + 1), float(i % 3)};
    if (!samples.empty()) f.upload(input, samples);
    check(rd.apply(input, output, result, f.stream));
    require(result.layout().shape[1] == pulses &&
                result.layout().elements == static_cast<std::size_t>(batches * pulses * 2),
            "Doppler crop extents differ");
    if (batches) {
      require(result.data() == static_cast<Sample*>(output.data()) + 2 * shape.crop_begin,
              "Doppler crop origin differs");
      const auto all = f.download(output);
      for (std::int64_t batch = 0; batch < batches; ++batch)
        for (std::int64_t v = 0; v < shape.fft_length; ++v)
          for (std::int64_t range : {0, 1}) {
            const std::int64_t bin = (v + (shape.fft_length + 1) / 2) % shape.fft_length;
            std::complex<double> expected{};
            for (std::int64_t p = 0; p < pulses; ++p) {
              const double weight =
                  hamming ? .54 - .46 * std::cos(2 * std::numbers::pi * p / (pulses - 1)) : 1.;
              expected += std::complex<double>(samples[2 * (batch * pulses + p) + range]) * weight *
                          std::polar(1., -2 * std::numbers::pi * bin * p / shape.fft_length);
            }
            require(std::abs(std::complex<double>(all[2 * (batch * shape.fft_length + v) + range]) -
                             expected) < 4e-6 * (1 + std::abs(expected)),
                    "Batched, windowed Doppler padded DFT or fftshift differs");
          }
    }
    check(rd.finish());
  }
}  // namespace

int main() {
  try {
    fft_axis_limits();
    Fixture fixture;
    pulse_compression_normalization(fixture);
    fft_plan_states(fixture.stream);
    compact_fft_rows<float, false>(fixture, CUFFT_C2C);
    compact_fft_rows<double, false>(fixture, CUFFT_Z2Z);
    compact_fft_rows<float, true>(fixture, CUFFT_R2C);
    compact_fft_rows<double, true>(fixture, CUFFT_D2Z);
    pulse_compression(fixture, true);
    pulse_compression(fixture, false);
    doppler(fixture, 1, 1);
    doppler(fixture, 1, 3);
    doppler(fixture, 0, 3);
    doppler(fixture, 2, 5);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
