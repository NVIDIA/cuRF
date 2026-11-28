// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_runtime.h>
#include <matx.h>

#include <cstddef>
#include <cstdint>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/complex>
#include <memory>
#include <stdexcept>
#include <utility>

#include "common/processing/completion.hpp"
#include "common/processing/cuda_tensor.hpp"
#include "common/processing/matx_guard.hpp"
#include "common/processing/matx_memory.hpp"
#include "common/processing/scalar_controls.hpp"
#include "io/cphd/reader.hpp"
#include "io/cphd/writer.hpp"

namespace curf::detail::cphd {
  namespace {

    /// @brief Reject the unqualified capture route before touching staging or submitting work.
    void device_execution(cudaStream_t stream) {
      check_stream_context(stream);
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      cuda_check(cudaStreamIsCapturing(stream, &capture));
      if (capture != cudaStreamCaptureStatusNone)
        unsupported("CPHD device decoding/staging is not capture-qualified");
    }

    /// @brief Validate a caller device destination independently of filesystem payload access.
    TensorView device_output(const DLTensor* output, std::int64_t vectors, std::int64_t samples) {
      if (!output || output->dtype.code != kDLComplex ||
          (output->dtype.bits != 64 && output->dtype.bits != 128) || vectors < 0 || samples < 1)
        throw std::invalid_argument("CPHD device output requires complex64/128 and valid extents");
      const auto view = tensor_view(output, 2, kDLComplex, output->dtype.bits);
      if (view.n0 != vectors || view.n1 != samples)
        throw std::invalid_argument("CPHD device output shape differs from the request");
      return view;
    }

    /// @brief Decode one complete sample inside MatX's indexed elementwise executor.
    /// Byte loads admit unaligned serialized input; exact in-place output writes touch only this
    /// sample's bytes. Scaling retains the source decoder's single conversion and multiplication.
    template <typename T>
    struct SignalValue {
      const unsigned char* bytes;
      const double* factors;
      std::int64_t samples, factor_stride;
      curf_cphd_sample_format format;

      __host__ __device__ cuda::std::complex<T> operator()(cuda::std::array<matx::index_t, 2> index,
                                                           [[maybe_unused]] auto shape) const {
        const auto offset = (index[0] * samples + index[1]) * format;
        const auto component = [&](std::int64_t at) -> T {
          if (format == CURF_CPHD_CF8) {
            std::uint32_t bits = 0;
            for (int i = 0; i < 4; ++i) bits = (bits << 8) | bytes[at + i];
            return static_cast<T>(cuda::std::bit_cast<float>(bits));
          }
          if (format == CURF_CPHD_CI4) {
            const auto bits = static_cast<std::uint16_t>((bytes[at] << 8) | bytes[at + 1]);
            return static_cast<T>(cuda::std::bit_cast<std::int16_t>(bits));
          }
          return static_cast<T>(cuda::std::bit_cast<std::int8_t>(bytes[at]));
        };
        T real = component(offset), imag = component(offset + format / 2);
        if (factors) {
          const T factor = static_cast<T>(factors[index[0] * factor_stride]);
          real *= factor;
          imag *= factor;
        }
        return {real, imag};
      }
    };

    /// @brief Borrow the caller layout and fuse format interpretation into one MatX assignment.
    template <typename T>
    void assign_signal(const TensorView& stored,
                       const TensorView& scales,
                       const TensorView& output,
                       curf_cphd_sample_format format,
                       cudaStream_t stream) {
      auto destination = matx::detail::tensor_impl_t<cuda::std::complex<T>, 2>(
          static_cast<cuda::std::complex<T>*>(output.data),
          cuda::std::array<matx::index_t, 2>{output.n0, output.n1},
          cuda::std::array<matx::index_t, 2>{output.s0, output.s1});
      const SignalValue<T> decode{static_cast<const unsigned char*>(stored.data),
                                  static_cast<const double*>(scales.data),
                                  output.n1,
                                  scales.s0,
                                  format};
      (destination = matx::apply_idx(
           decode,
           matx::zeros<int>(cuda::std::array<matx::index_t, 2>{output.n0, output.n1})))
          .run(stream);
    }

    /// @brief Describe private compact device bytes or factors without borrowing stack metadata
    /// later.
    DLTensor compact(void* data, std::int64_t* extent, int code, int bits, int device) {
      DLTensor tensor{};
      tensor.data = data;
      tensor.device = {kDLCUDA, device};
      tensor.ndim = 1;
      tensor.dtype = {static_cast<std::uint8_t>(code), static_cast<std::uint8_t>(bits), 1};
      tensor.shape = extent;
      return tensor;
    }
  }  // namespace

  void decode_device(const DLTensor* stored,
                     const DLTensor* amp,
                     const DLTensor* output,
                     curf_cphd_sample_format format,
                     std::int64_t vectors,
                     std::int64_t samples,
                     curf_cphd_amplitude_scaling scaling,
                     cudaStream_t stream) {
    device_execution(stream);
    if (format != CURF_CPHD_CF8 && format != CURF_CPHD_CI4 && format != CURF_CPHD_CI2)
      unsupported("Unsupported CPHD signal encoding");
    const auto out = device_output(output, vectors, samples);
    const auto bytes = checked_span_multiply(checked_span_multiply(vectors, samples), format);
    const auto input = tensor_view(stored, 1, kDLUInt, 8);
    if (input.s0 != 1 || static_cast<std::uint64_t>(input.n0) < bytes)
      throw std::invalid_argument("CPHD encoded input requires enough compact uint8 device bytes");
    TensorView scales;
    if ((scaling != CURF_CPHD_SCALING_NONE && scaling != CURF_CPHD_SCALING_AMP_SF) ||
        (scaling == CURF_CPHD_SCALING_AMP_SF) != (amp != nullptr))
      throw std::invalid_argument("CPHD scaling mode and device AmpSF presence disagree");
    if (amp) {
      scales = tensor_view(amp, 1, kDLFloat, 64);
      if (scales.n0 != vectors)
        throw std::invalid_argument("Device AmpSF count differs from decoded signal");
      disjoint(scales, out);
      disjoint(scales, input);
    }
    if (metadata_regions_overlap(input.region, out.region)) {
      const bool exact = format == CURF_CPHD_CF8 && output->dtype.bits == 64 &&
                         input.data == out.data && static_cast<std::uint64_t>(input.n0) == bytes &&
                         (vectors <= 1 || out.s0 == samples) && (samples <= 1 || out.s1 == 1);
      if (!exact)
        throw std::invalid_argument("Only exact compact CF8-to-complex64 aliasing is supported");
    }
    if (!vectors) return;
    invoke_matx([&] {
      if (output->dtype.bits == 64)
        assign_signal<float>(input, scales, out, format, stream);
      else
        assign_signal<double>(input, scales, out, format, stream);
    });
    cuda_check(cudaGetLastError());
  }

  /// @brief Retain only peak requested capacity in the first convenience-call CUDA context.
  struct DeviceStaging::State {
    CUcontext context = nullptr;
    int device = 0;
    Completion done;
    std::unique_ptr<Allocation> host, encoded, factors;

    State() {
      driver_check(driver::context_current(&context));
      cuda_check(cudaGetDevice(&device));
    }

    /// @brief Do not overwrite pinned upload bytes or device scratch before their last queued use.
    void wait() {
      if (done.poisoned) cuda_check(cudaErrorUnknown);
      if (done.recorded) cuda_check(cudaEventSynchronize(done.event));
    }
  };

  DeviceStaging::DeviceStaging() = default;

  DeviceStaging::~DeviceStaging() {
    try {
      finish();
    } catch (...) {
      // An unknown completion cannot justify releasing DMA sources. Context teardown is required.
      static_cast<void>(state_.release());
    }
  }

  void DeviceStaging::finish() {
    if (!state_) return;
    ContextScope context(state_->context);
    state_->wait();
    state_.reset();
  }

  void DeviceStaging::read(Reader& file,
                           const DLTensor* output,
                           std::int64_t channel,
                           std::int64_t first,
                           std::int64_t count,
                           cudaStream_t stream) {
    device_execution(stream);
    const auto info = file.channel(channel);
    const auto out = device_output(output, count, info.samples);
    file.check_range(channel, first, count);
    const auto bytes = file.size(channel, count, false);
    if (!count) return;
    if (!state_) state_ = std::make_unique<State>();
    auto& state = *state_;
    CUcontext current = nullptr;
    driver_check(driver::context_current(&current));
    if (current != state.context)
      throw std::invalid_argument("CPHD device staging is bound to another CUDA context");
    state.wait();
    const bool scaled = file.metadata().has_amp_sf != 0;
    const auto scale_bytes = scaled ? checked_span_multiply(count, sizeof(double)) : 0;
    const auto pvp_bytes = scaled ? file.size(channel, count, true) : 0;
    const auto aligned_bytes = checked_span_add(bytes, (8 - bytes % 8) % 8);
    const auto host_bytes =
        checked_span_add(checked_span_add(aligned_bytes, scale_bytes), pvp_bytes);
    reserve(state.host, host_bytes, matx::MATX_HOST_MEMORY);
    const bool in_place = file.metadata().sample_format == CURF_CPHD_CF8 &&
                          output->dtype.bits == 64 && (count <= 1 || out.s0 == info.samples) &&
                          (info.samples <= 1 || out.s1 == 1);
    reserve(state.encoded, in_place ? 0 : bytes, matx::MATX_DEVICE_MEMORY);
    reserve(state.factors, scale_bytes, matx::MATX_DEVICE_MEMORY);
    auto* host = static_cast<std::byte*>(state.host->data);
    file.read(host, bytes, channel, first, count, false);
    auto* scales = reinterpret_cast<double*>(host + aligned_bytes);
    if (scaled) {
      auto* records = host + aligned_bytes + scale_bytes;
      file.read(records, pvp_bytes, channel, first, count, true);
      auto host_view = compact(scales, &count, kDLFloat, 64, 0);
      host_view.device = {kDLCUDAHost, 0};
      decode_field(records,
                   pvp_bytes,
                   file.field("AmpSF"),
                   file.schema().record_bytes,
                   &host_view,
                   count);
      for (std::int64_t i = 0; i < count; ++i) {
        // Host-observed factors use the existing finite/range policy before upload.
        if (output->dtype.bits == 64) {
          static_cast<void>(convert_control<float>(scales[i], [](double) { return true; }));
        } else {
          static_cast<void>(convert_control<double>(scales[i], [](double) { return true; }));
        }
      }
    }
    auto input_bytes = static_cast<std::int64_t>(bytes);
    // Preserve the original float read path: upload directly into compact caller output and
    // endian-decode it in place. Widening/strided output uses retained encoded scratch instead.
    void* encoded = in_place ? out.data : state.encoded->data;
    auto input = compact(encoded, &input_bytes, kDLUInt, 8, state.device);
    if (in_place) input.device = output->device;
    const auto amp =
        compact(scaled ? state.factors->data : nullptr, &count, kDLFloat, 64, state.device);
    try {
      cuda_check(cudaMemcpyAsync(encoded, host, bytes, cudaMemcpyHostToDevice, stream));
      if (scaled)
        cuda_check(cudaMemcpyAsync(state.factors->data,
                                   scales,
                                   scale_bytes,
                                   cudaMemcpyHostToDevice,
                                   stream));
      decode_device(&input,
                    scaled ? &amp : nullptr,
                    output,
                    file.metadata().sample_format,
                    count,
                    info.samples,
                    scaled ? CURF_CPHD_SCALING_AMP_SF : CURF_CPHD_SCALING_NONE,
                    stream);
      state.done.record(stream);
    } catch (...) {
      state.done.record_nothrow(stream);
      if (state.done.poisoned && cudaStreamSynchronize(stream) == cudaSuccess) {
        state.done.poisoned = false;
        state.done.recorded = false;
      }
      throw;
    }
  }

  namespace {
    /** @brief Pack a device view with MatX, retaining private allocations until explicit
     * completion. */
    template <typename T, int Rank>
    void stage(const TensorView& input,
               const std::unique_ptr<Allocation>& device,
               const std::unique_ptr<Allocation>& host,
               cudaStream_t stream) {
      cuda::std::array<matx::index_t, Rank> shape{}, strides{};
      shape[0] = input.n0;
      strides[0] = input.s0;
      if constexpr (Rank == 2) {
        shape[1] = input.n1;
        strides[1] = input.s1;
      }
      auto source =
          matx::detail::tensor_impl_t<T, Rank>(static_cast<T*>(input.data),
                                               cuda::std::array<matx::index_t, Rank>(shape),
                                               cuda::std::array<matx::index_t, Rank>(strides));
      auto destination = matx::detail::tensor_impl_t<T, Rank>(static_cast<T*>(device->data), shape);
      invoke_matx([&] { (destination = source).run(stream); });
      cuda_check(cudaMemcpyAsync(host->data,
                                 device->data,
                                 host->capacity,
                                 cudaMemcpyDeviceToHost,
                                 stream));
    }
  }  // namespace

  void Writer::write_device(const DLTensor* samples,
                            const DLTensor* amp_sf,
                            std::int64_t channel,
                            std::int64_t first,
                            std::int64_t count,
                            curf_cphd_conversion conversion,
                            cudaStream_t stream) {
    device_execution(stream);
    if (!samples || samples->dtype.code != kDLComplex ||
        (samples->dtype.bits != 64 && samples->dtype.bits != 128))
      throw std::invalid_argument("CPHD device write requires complex64 or complex128");
    const auto input = tensor_view(samples, 2, kDLComplex, samples->dtype.bits);
    if (input.n0 != count)
      throw std::invalid_argument("CPHD device write vector count differs from the tensor");
    validate_signal(channel,
                    first,
                    count,
                    input.n1,
                    samples->dtype.bits,
                    amp_sf != nullptr,
                    conversion);
    TensorView scales;
    if (amp_sf) {
      scales = tensor_view(amp_sf, 1, kDLFloat, 64);
      if (scales.n0 != count)
        throw std::invalid_argument("CPHD device write AmpSF count differs from samples");
    }
    const auto bytes =
        checked_span_multiply(checked_span_multiply(input.n0, input.n1), samples->dtype.bits / 8);
    const auto scale_bytes = amp_sf ? checked_span_multiply(count, 8) : 0;
    std::unique_ptr<Allocation> host, packed, factors, packed_factors;
    if (bytes) {
      host = std::make_unique<Allocation>(bytes, matx::MATX_HOST_MEMORY);
      packed = std::make_unique<Allocation>(bytes, matx::MATX_DEVICE_MEMORY);
    }
    if (scale_bytes) {
      factors = std::make_unique<Allocation>(scale_bytes, matx::MATX_HOST_MEMORY);
      packed_factors = std::make_unique<Allocation>(scale_bytes, matx::MATX_DEVICE_MEMORY);
    }
    try {
      if (bytes) {
        if (samples->dtype.bits == 64)
          stage<cuda::std::complex<float>, 2>(input, packed, host, stream);
        else
          stage<cuda::std::complex<double>, 2>(input, packed, host, stream);
      }
      if (scale_bytes) stage<double, 1>(scales, packed_factors, factors, stream);
      if (bytes || scale_bytes) cuda_check(cudaStreamSynchronize(stream));
    } catch (...) {
      if (cudaStreamSynchronize(stream) != cudaSuccess) {
        // Uncertain DMA completion cannot justify freeing pinned sources/destinations.
        static_cast<void>(host.release());
        static_cast<void>(packed.release());
        static_cast<void>(factors.release());
        static_cast<void>(packed_factors.release());
      }
      throw;
    }
    std::int64_t shape[]{input.n0, input.n1};
    DLTensor cpu = *samples;
    cpu.device = {kDLCUDAHost, 0};
    cpu.data = host ? host->data : nullptr;
    cpu.byte_offset = 0;
    cpu.shape = shape;
    cpu.strides = nullptr;
    DLTensor amp{};
    if (amp_sf) {
      amp = *amp_sf;
      amp.device = {kDLCUDAHost, 0};
      amp.data = factors ? factors->data : nullptr;
      amp.shape = shape;
      amp.byte_offset = 0;
      amp.strides = nullptr;
    }
    write_host(&cpu, amp_sf ? &amp : nullptr, channel, first, count, conversion);
  }

}  // namespace curf::detail::cphd
