// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "allocation_measure.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/notch.hpp"
#include "curf/signal/spectral.hpp"
#include "curf/tensor.hpp"

namespace {
  template <class T>
  void spectral(cudaStream_t stream, std::int64_t chirps, std::int64_t samples) {
    namespace sig = curf::signal;
    using Z = std::complex<T>;
    const auto count = static_cast<std::size_t>(chirps * samples);
    Buffer<Z> input(count), output(count), conditioned(count);
    Buffer<T> real(count), taps(samples), velocities(chirps), total(1);
    Buffer<std::uint32_t> status(1);
    const DLDevice device{kDLCUDAManaged, 0};
    const std::array<std::int64_t, 2> shape{chirps, samples};
    const auto in = curf::make_tensor_descriptor(input.data, shape, device);
    const auto out = curf::make_tensor_descriptor(output.data, shape, device);
    const auto scratch = curf::make_tensor_descriptor(conditioned.data, shape, device);
    const auto rin = curf::make_tensor_descriptor(real.data, shape, device);
    const auto coefficients =
        curf::make_tensor_descriptor(taps.data, std::array<std::int64_t, 1>{samples}, device);
    const auto axis =
        curf::make_tensor_descriptor(velocities.data, std::array<std::int64_t, 1>{chirps}, device);
    const auto flag =
        curf::make_tensor_descriptor(status.data, std::array<std::int64_t, 0>{}, device);
    const auto scalar =
        curf::make_tensor_descriptor(total.data, std::array<std::int64_t, 0>{}, device);
    for (std::size_t j = 0; j < count; ++j) {
      input.data[j] = {1, 0};
      real.data[j] = 1;
    }
    for (std::int64_t j = 0; j < samples; ++j) taps.data[j] = 1;
    std::printf("shape,%s,%lld,%lld,input_bytes=%zu,output_bytes=%zu\n",
                sizeof(T) == 4 ? "float" : "double",
                static_cast<long long>(chirps),
                static_cast<long long>(samples),
                count * sizeof(Z),
                count * sizeof(Z));
    const auto range = [&] {
      sig::windowed_spectrum<T>(in.dl_tensor(),
                                coefficients.dl_tensor(),
                                out.dl_tensor(),
                                1,
                                stream);
    };
    measure("range_supplied", stream, range, [&] {
      if (std::abs(output.data[0].real() - static_cast<T>(samples)) > T{.1})
        throw std::runtime_error("Range DC oracle failed");
    });
    for (std::int64_t j = 0; j < samples; ++j) taps.data[j] = T{.5};
    measure("range_mutated_taps", stream, range, [&] {
      if (std::abs(output.data[0].real() - static_cast<T>(samples) * T{.5}) > T{.1})
        throw std::runtime_error("Borrowed coefficient refresh failed");
    });
    measure(
        "range_generated_hann",
        stream,
        [&] {
          sig::windowed_spectrum<T>(in.dl_tensor(),
                                    out.dl_tensor(),
                                    1,
                                    sig::WindowSpec(sig::WindowType::hann),
                                    samples,
                                    sig::FftNormalization::backward,
                                    sig::SpectrumOrdering::uncentered,
                                    stream);
        },
        [] {},
        false);
    measure(
        "doppler_only",
        stream,
        [&] { sig::doppler_fft<T>(in.dl_tensor(), out.dl_tensor(), stream); },
        [&] {
          if (std::abs(output.data[(chirps / 2) * samples].real() - static_cast<T>(chirps)) > T{.1})
            throw std::runtime_error("Doppler DC oracle failed");
        });
    // The output descriptor must use the exact half-spectrum shape.
    const auto half =
        curf::make_tensor_descriptor(output.data,
                                     std::array<std::int64_t, 2>{chirps, samples / 2 + 1},
                                     device);
    measure(
        "real_half_range",
        stream,
        [&] { sig::range_fft<T>(rin.dl_tensor(), half.dl_tensor(), stream); },
        [&] {
          if (std::abs(output.data[0].real() - static_cast<T>(samples)) > T{.1})
            throw std::runtime_error("Real range DC oracle failed");
        });
    measure(
        "clutter_mean",
        stream,
        [&] {
          sig::suppress_clutter<T>(in.dl_tensor(),
                                   scratch.dl_tensor(),
                                   0,
                                   sig::ClutterMethod::mean_subtraction,
                                   stream);
        },
        [&] {
          if (conditioned.data[0] != Z{}) throw std::runtime_error("Clutter oracle failed");
        });
    curf::coordinates::generate_velocity_axis<T>(axis.dl_tensor(), 10e9, .001, stream);
    measure(
        "notch",
        stream,
        [&] {
          sig::velocity_notch<T>(in.dl_tensor(),
                                 axis.dl_tensor(),
                                 out.dl_tensor(),
                                 flag.dl_tensor(),
                                 stream);
        },
        [&] {
          if (status.data[0]) throw std::runtime_error("Notch status failed");
        });
    measure(
        "elementwise_power",
        stream,
        [&] { sig::power<T>(in.dl_tensor(), rin.dl_tensor(), stream); },
        [&] {
          if (real.data[0] != T{1} || real.data[count - 1] != T{1})
            throw std::runtime_error("Elementwise power oracle failed");
        });
    const std::array<std::int32_t, 2> axes{0, 1};
    measure(
        "integrated_power",
        stream,
        [&] { sig::power<T>(in.dl_tensor(), scalar.dl_tensor(), std::span(axes), stream); },
        [&] {
          if (total.data[0] != static_cast<T>(count))
            throw std::runtime_error("Power oracle failed");
        });
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0));
    std::printf("device,%s\noperation,phase,enqueue_ms,complete_ms,min_ms,max_ms\n",
                properties.name);
    cudaMemPool_t default_pool = nullptr;
    std::uint64_t previous_threshold = 0;
    check(cudaDeviceGetDefaultMemPool(&default_pool, 0));
    check(cudaMemPoolGetAttribute(default_pool,
                                  cudaMemPoolAttrReleaseThreshold,
                                  &previous_threshold));
    const bool retain = argc == 2 && std::string_view(argv[1]) == "--retain-default-pool";
    if (argc > 1 && !retain)
      throw std::runtime_error("Usage: curf_fmcw_resources [--retain-default-pool]");
    if (retain) {
      std::uint64_t threshold = UINT64_MAX;
      check(cudaMemPoolSetAttribute(default_pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    }
    std::printf("default_pool_release_threshold,%" PRIu64 "\n",
                retain ? UINT64_MAX : previous_threshold);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    spectral<float>(stream, 64, 1024);
    spectral<float>(stream, 128, 2048);
    spectral<double>(stream, 64, 1024);
    check(cudaStreamDestroy(stream));
    check(cudaMemPoolSetAttribute(default_pool,
                                  cudaMemPoolAttrReleaseThreshold,
                                  &previous_threshold));
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
