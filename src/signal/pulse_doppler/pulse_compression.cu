// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cmath>
#include <cuda/std/limits>
#include <curf_internal/spectrum_pack.cuh>
#include <mutex>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/matx_memory.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "signal/pulse_doppler/correlation.cuh"
#include "signal/pulse_doppler/pulse_compression_internal.hpp"

namespace curf::detail {
  namespace {
    template <typename T>
    __global__ void pack_reference(RuntimeIndex reference,
                                   RuntimeIndex status,
                                   Complex<T>* packed,
                                   std::int64_t rows,
                                   std::int64_t taps,
                                   std::int64_t length,
                                   std::int64_t trailing,
                                   curf_compression_normalization normalization) {
      __shared__ double reduction[threads];
      __shared__ unsigned invalid[threads];
      const auto* values = static_cast<const Complex<T>*>(reference.data);
      auto* flags = static_cast<std::uint32_t*>(status.data);
      for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        double maximum = 0;
        unsigned bad = 0;
        for (std::int64_t i = threadIdx.x; i < taps; i += blockDim.x) {
          const auto value = values[reference.offset(logical_element(row, i, taps, trailing))];
          const double re = value.real(), im = value.imag();
          bad |= !isfinite(re) || !isfinite(im);
          maximum = fmax(maximum, fmax(fabs(re), fabs(im)));
        }
        reduction[threadIdx.x] = maximum;
        invalid[threadIdx.x] = bad;
        __syncthreads();
        for (int width = threads / 2; width > 0; width /= 2) {
          if (threadIdx.x < width) {
            reduction[threadIdx.x] = fmax(reduction[threadIdx.x], reduction[threadIdx.x + width]);
            invalid[threadIdx.x] |= invalid[threadIdx.x + width];
          }
          __syncthreads();
        }
        maximum = reduction[0];
        std::uint32_t flag = invalid[0] ? CURF_REFERENCE_NONFINITE : CURF_REFERENCE_SUCCESS;
        double scaled_norm = 1;
        if (normalization != CURF_COMPRESSION_NONE && flag == CURF_REFERENCE_SUCCESS) {
          if (maximum == 0) {
            flag = CURF_REFERENCE_INVALID_NORMALIZATION;
          } else {
            // Scale before squaring to avoid overflow or underflow in the norm.
            double sum = 0;
            for (std::int64_t i = threadIdx.x; i < taps; i += blockDim.x) {
              const auto value = values[reference.offset(logical_element(row, i, taps, trailing))];
              const double re = value.real() / maximum, im = value.imag() / maximum;
              sum += re * re + im * im;
            }
            __syncthreads();
            reduction[threadIdx.x] = sum;
            __syncthreads();
            for (int width = threads / 2; width > 0; width /= 2) {
              if (threadIdx.x < width) reduction[threadIdx.x] += reduction[threadIdx.x + width];
              __syncthreads();
            }
            scaled_norm =
                normalization == CURF_COMPRESSION_UNIT_ENERGY ? sqrt(reduction[0]) : reduction[0];
            const double peak = (1 / scaled_norm) / maximum;
            if (normalization == CURF_COMPRESSION_UNIT_PEAK &&
                (peak > cuda::std::numeric_limits<T>::max() ||
                 peak < cuda::std::numeric_limits<T>::min()))
              flag = CURF_REFERENCE_INVALID_NORMALIZATION;
          }
        }
        if (threadIdx.x == 0) flags[status.offset(row)] = flag;
        if (length)
          pack_reversed_reference(
              packed + row * length,
              length,
              flag == CURF_REFERENCE_SUCCESS ? taps : 0,
              threadIdx.x,
              blockDim.x,
              [&](std::int64_t tap) {
                const auto raw =
                    values[reference.offset(logical_element(row, tap, taps, trailing))];
                double re = raw.real(), im = -static_cast<double>(raw.imag());
                if (normalization != CURF_COMPRESSION_NONE) {
                  re = (re / maximum) / scaled_norm;
                  im = (im / maximum) / scaled_norm;
                }
                if (normalization == CURF_COMPRESSION_UNIT_PEAK) {
                  re /= maximum;
                  im /= maximum;
                }
                return Complex<T>{static_cast<T>(re), static_cast<T>(im)};
              });
        __syncthreads();
      }
    }

    template <typename T>
    struct FastTimeInput {
      RuntimeIndex input;
      std::int64_t samples, trailing;

      __device__ Complex<T> operator()(std::int64_t row, std::int64_t sample) const {
        const auto* values = static_cast<const Complex<T>*>(input.data);
        return values[input.offset(logical_element(row, sample, samples, trailing))];
      }
    };

    template <typename T>
    __global__ void write_output(RuntimeIndex output,
                                 RuntimeIndex status,
                                 RuntimeIndex reference_rows,
                                 const Complex<T>* values,
                                 std::int64_t count,
                                 std::int64_t bins,
                                 std::int64_t length,
                                 std::int64_t trailing,
                                 std::int64_t crop) {
      auto* out = static_cast<Complex<T>*>(output.data);
      const auto* flags = static_cast<const std::uint32_t*>(status.data);
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
           i += gridDim.x * blockDim.x) {
        const auto row = i / bins, bin = i % bins;
        const bool valid =
            flags[status.offset(reference_rows.offset(row))] == CURF_REFERENCE_SUCCESS;
        out[output.offset(logical_element(row, bin, bins, trailing))] =
            valid ? values[row * length + bin + crop] / static_cast<T>(length) : Complex<T>{};
      }
    }

    template <typename T>
    void execute_rows(const CompressionShape& shape,
                      const RuntimeLayout& input,
                      const RuntimeLayout& output,
                      const RuntimeLayout& status,
                      Complex<T>* input_values,
                      const Complex<T>* reference_values,
                      void* workspace,
                      PlanEntry& plan,
                      cudaStream_t stream) {
      const auto length = shape.length;
      const auto input_count = shape.rows * length;
      submit_pulse_correlation(
          FastTimeInput<T>{runtime_index(input), shape.samples, shape.trailing},
          shape.reference_rows,
          input_values,
          input_values,
          input_values,
          reference_values,
          shape.samples,
          length,
          input_count,
          stream,
          [&](Complex<T>* source, Complex<T>* destination, int direction) {
            plan.execute_to(source, destination, workspace, direction, stream);
            return true;
          },
          [] {
            cuda_check(cudaGetLastError());
            return true;
          });
      write_output<<<blocks(output.count), threads, 0, stream>>>(runtime_index(output),
                                                                 runtime_index(status),
                                                                 shape.reference_rows,
                                                                 input_values,
                                                                 output.count,
                                                                 shape.bins,
                                                                 length,
                                                                 shape.trailing,
                                                                 shape.crop);
      cuda_check(cudaGetLastError());
    }

    template <typename T>
    __global__ void pack_designed_filter(const Complex<T>* coefficients,
                                         Complex<T>* packed,
                                         std::int64_t taps,
                                         std::int64_t length,
                                         std::int64_t count) {
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
           i += gridDim.x * blockDim.x) {
        const auto k = i % length;
        packed[i] = k < taps ? coefficients[(i / length) * taps + k] : Complex<T>{};
      }
    }

    template <typename T>
    void execute(const CompressionShape& shape,
                 const RuntimeLayout& output,
                 const RuntimeLayout& status,
                 curf_compression_normalization normalization,
                 cudaStream_t stream,
                 const Complex<T>* designed = nullptr) {
      const auto rows = shape.rows, length = shape.length;
      const auto reference_blocks = std::min<std::int64_t>(shape.references, 65535);
      if (!rows) {
        if (shape.references && !designed) {
          pack_reference<T>
              <<<reference_blocks, threads, 0, stream>>>(runtime_index(shape.reference),
                                                         runtime_index(status),
                                                         nullptr,
                                                         shape.references,
                                                         shape.taps,
                                                         0,
                                                         shape.reference_trailing,
                                                         normalization);
          cuda_check(cudaGetLastError());
        }
        return;
      }
      const auto input_count = rows * length;
      const auto reference_count = shape.references * length;
      auto& device = resource_cache().device();
      std::lock_guard lock(device.mutex);
      device.prepare(false);
      constexpr auto type = sizeof(T) == 4 ? CUFFT_C2C : CUFFT_Z2Z;
      auto& plan = device.plan({static_cast<int>(length), static_cast<int>(rows), type}, stream);
      auto& ref_plan =
          shape.references == rows
              ? plan
              : device.plan({static_cast<int>(length), static_cast<int>(shape.references), type},
                            stream,
                            {},
                            &plan);
      ResourceUse use{&plan.done, nullptr, stream};
      ResourceUse ref_use{&ref_plan == &plan ? nullptr : &ref_plan.done, nullptr, stream};
      const auto packed_bytes =
          checked_span_multiply(input_count + reference_count, sizeof(Complex<T>));
      const auto work_offset =
          checked_span_multiply(checked_span_add(packed_bytes, 255) / 256, 256);
      AsyncMemory scratch(
          checked_span_add(work_offset, std::max(plan.work_bytes, ref_plan.work_bytes)),
          device.pool,
          stream);
      auto* input_values = static_cast<Complex<T>*>(scratch.data);
      auto* reference_values = input_values + input_count;
      auto* workspace = static_cast<char*>(scratch.data) + work_offset;
      if (designed)
        pack_designed_filter<T><<<blocks(reference_count), threads, 0, stream>>>(designed,
                                                                                 reference_values,
                                                                                 shape.taps,
                                                                                 length,
                                                                                 reference_count);
      else
        pack_reference<T><<<reference_blocks, threads, 0, stream>>>(runtime_index(shape.reference),
                                                                    runtime_index(status),
                                                                    reference_values,
                                                                    shape.references,
                                                                    shape.taps,
                                                                    length,
                                                                    shape.reference_trailing,
                                                                    normalization);
      cuda_check(cudaGetLastError());
      ref_plan.execute_to(reference_values, reference_values, workspace, CUFFT_FORWARD, stream);
      execute_rows(shape,
                   shape.input,
                   output,
                   status,
                   input_values,
                   reference_values,
                   workspace,
                   plan,
                   stream);
      scratch.release();
      ref_use.finish();
      use.finish();
    }
  }  // namespace
}  // namespace curf::detail

extern "C" curf_status curf_pulse_compress(const DLTensor* input,
                                           const DLTensor* reference,
                                           const DLTensor* output,
                                           const DLTensor* reference_status,
                                           int32_t axis,
                                           curf_compression_output mode,
                                           curf_compression_normalization normalization,
                                           cudaStream_t stream,
                                           curf_error* error) {
  using namespace curf::detail;
  return guard_call("curf_pulse_compress", error, [=] {
    check_stream_context(stream);
    if (capture_info(stream).active()) unsupported("Pulse compression capture is unsupported");
    const auto shape = compression_shape(input, reference, axis, mode, normalization, true);
    const auto out = runtime_layout(output, kDLComplex, input->dtype.bits);
    const auto status = reference_status_layout(reference_status);
    validate_destinations(shape, shape.input, out, status);
    if (input->dtype.bits == 64)
      execute<float>(shape, out, status, normalization, stream);
    else
      execute<double>(shape, out, status, normalization, stream);
  });
}

extern "C" curf_status curf_pulse_compress_requirements(
    const DLTensor* input,
    const DLTensor* reference,
    int32_t axis,
    curf_compression_output mode,
    curf_compression_normalization normalization,
    curf_processing_requirements* output,
    int64_t* output_shape,
    uint64_t output_shape_capacity,
    curf_error* error) {
  using namespace curf::detail;
  return guard_call("curf_pulse_compress_requirements", error, [=] {
    const auto shape = compression_shape(input, reference, axis, mode, normalization, false);
    std::vector<MetadataRegion> borrowed;
    for (const auto* tensor : {input, reference}) {
      borrowed.push_back(metadata_region_for(std::span(tensor, 1)));
      borrowed.push_back(metadata_region_for(std::span(tensor->shape, tensor->ndim)));
      if (tensor->strides)
        borrowed.push_back(metadata_region_for(std::span(tensor->strides, tensor->ndim)));
    }
    if (!output) throw std::invalid_argument("Compression requirements record is required");
    const auto record_region = metadata_region_for(std::span(output, 1));
    for (const auto region : borrowed) require_disjoint_metadata(record_region, region);
    if (output_shape)
      require_disjoint_metadata(record_region,
                                metadata_region_for(std::span(output_shape, shape.output.size())));
    const auto bytes = input->dtype.bits / 8;
    curf_processing_requirements record{};
    const auto status_record = prepare_tensor_requirements({kDLUInt, 32, 1},
                                                           shape.status,
                                                           4,
                                                           4,
                                                           &record.validation_status,
                                                           nullptr,
                                                           0);
    status_record.publish();
    record.flags = CURF_REQUIREMENTS_HAS_VALIDATION_STATUS;
    const auto staged = prepare_tensor_requirements(input->dtype,
                                                    shape.output,
                                                    bytes,
                                                    bytes,
                                                    &record.output,
                                                    output_shape,
                                                    output_shape_capacity,
                                                    borrowed);
    staged.publish();
    *output = record;
  });
}

namespace curf::detail {
  namespace {
    __global__ void copy_reference_status(const std::uint32_t* source,
                                          RuntimeIndex destination,
                                          std::int64_t count) {
      auto* flags = static_cast<std::uint32_t*>(destination.data);
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
           i += gridDim.x * blockDim.x)
        flags[destination.offset(i)] = source[i];
    }
  }  // namespace
}  // namespace curf::detail

struct curf_prepared_pulse_compression {
  curf::detail::CompressionShape shape;
  const std::uint8_t bits;
  const cudaStream_t stream;
  const std::thread::id thread = std::this_thread::get_id();
  CUcontext context = nullptr;
  curf::detail::Completion done;
  curf::detail::CaptureReference capture;
  curf::detail::DeferredRetirement retirement{nullptr, this, retire};
  std::unique_ptr<curf::detail::PlanEntry> plan;
  void* memory = nullptr;
  std::uint32_t* flags = nullptr;
  void* workspace = nullptr;
  bool warmed = false;

  curf_prepared_pulse_compression(curf::detail::CompressionShape geometry,
                                  std::uint8_t precision,
                                  cudaStream_t queue)
      : shape(std::move(geometry)), bits(precision), stream(queue) {
    curf::detail::driver_check(curf::detail::driver::context_current(&context));
    curf::detail::prepare_deferred_retirement();
  }

  ~curf_prepared_pulse_compression() {
    done.drain();
    if (capture.live() || !done.ready_nothrow()) {
      // The owner tracks submissions and capture for both the allocation and the plan.
      static_cast<void>(plan.release());
      return;
    }
    if (memory) static_cast<void>(cudaFree(memory));
  }

  void drain() {
    using namespace curf::detail;
    if (capture.live()) unsupported("Retire captured graphs and wait for graph retirement first");
    if (done.poisoned) cuda_check(cudaErrorUnknown);
    if (done.recorded) cuda_check(cudaEventSynchronize(done.event));
  }

  static void retire(void* value) noexcept {
    auto* owner = static_cast<curf_prepared_pulse_compression*>(value);
    try {
      curf::detail::ContextScope scope(owner->context);
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      curf::detail::cuda_check(cudaThreadExchangeStreamCaptureMode(&mode));
      owner->done.drain();
      if (owner->done.ready_nothrow()) delete owner;
    } catch (...) {
      // Keep allocations resident when the context or completion cannot be proven.
    }
  }

  template <typename T>
  void prepare(curf_compression_normalization normalization,
               const curf::detail::WeightedShape* weighted = nullptr) {
    using namespace curf::detail;
    constexpr auto type = sizeof(T) == 4 ? CUFFT_C2C : CUFFT_Z2Z;
    const auto length = static_cast<int>(shape.length);
    std::unique_ptr<PlanEntry> temporary_plan;
    if (shape.rows) {
      plan = std::make_unique<PlanEntry>(PlanKey{length, static_cast<int>(shape.rows), type});
      if (shape.rows != shape.references)
        temporary_plan =
            std::make_unique<PlanEntry>(PlanKey{length, static_cast<int>(shape.references), type});
    }
    auto* ref_plan = temporary_plan ? temporary_plan.get() : plan.get();
    const auto packed = shape.rows ? shape.length * (shape.rows + shape.references) : 0;
    const auto flag_offset = checked_span_multiply(packed, sizeof(Complex<T>));
    const auto flag_bytes = checked_span_multiply(shape.references, sizeof(std::uint32_t));
    const auto work_size = plan ? std::max(plan->work_bytes, ref_plan->work_bytes) : 0;
    const auto flags_end = checked_span_add(flag_offset, flag_bytes);
    const auto work_offset = checked_span_multiply(checked_span_add(flags_end, 255) / 256, 256);
    const auto bytes = checked_span_add(work_offset, work_size);
    ResourceUse use{&done, nullptr, stream};
    ResourceUse ref_use{temporary_plan ? &temporary_plan->done : nullptr, nullptr, stream};
    if (bytes) {
      cuda_check(cudaMalloc(&memory, bytes));
      flags = reinterpret_cast<std::uint32_t*>(static_cast<char*>(memory) + flag_offset);
      workspace = static_cast<char*>(memory) + work_offset;
    }
    if (shape.references) {
      RuntimeIndex status;
      status.data = flags;
      status.rank = 1;
      status.shape[0] = shape.references;
      status.strides[0] = 1;
      auto* spectrum =
          shape.rows ? static_cast<Complex<T>*>(memory) + shape.rows * shape.length : nullptr;
      if (weighted) {
        auto designed = design_filter<T>(*weighted, status, normalization, stream);
        if (shape.rows) {
          const auto count = shape.references * shape.length;
          pack_designed_filter<T><<<blocks(count), threads, 0, stream>>>(
              static_cast<const Complex<T>*>(designed->data),
              spectrum,
              shape.taps,
              shape.length,
              count);
          cuda_check(cudaGetLastError());
        }
      } else
        pack_reference<T><<<std::min<std::int64_t>(shape.references, 65535), threads, 0, stream>>>(
            runtime_index(shape.reference),
            status,
            spectrum,
            shape.references,
            shape.taps,
            shape.rows ? shape.length : 0,
            shape.reference_trailing,
            normalization);
      cuda_check(cudaGetLastError());
      if (ref_plan) ref_plan->execute(spectrum, workspace, CUFFT_FORWARD, stream);
    }
    ref_use.finish();
    use.finish();
    cuda_check(cudaStreamSynchronize(stream));
    shape.reference = {};
  }

  template <typename T>
  void run(const DLTensor* input,
           const DLTensor* output,
           const DLTensor* reference_status,
           cudaStream_t queue) {
    using namespace curf::detail;
    check_stream_context(queue);
    CUcontext active = nullptr;
    driver_check(curf::detail::driver::context_current(&active));
    if (active != context || queue != stream ||
        (stream == cudaStreamPerThread && thread != std::this_thread::get_id()))
      throw std::invalid_argument("Prepared compression requires its creation context and stream");
    const auto in = runtime_layout(input, kDLComplex, bits);
    const auto out = runtime_layout(output, kDLComplex, bits);
    const auto status = reference_status_layout(reference_status);
    if (in.shape != shape.input.shape || in.strides != shape.input.strides)
      throw std::invalid_argument("Prepared compression requires its creation input layout");
    validate_destinations(shape, in, out, status);

    const auto recording = capture_info(stream);
    if (recording.active()) {
      if (!capture.belongs_to(recording)) {
        if (!warmed || !done.ordered_on(stream))
          unsupported("Warm and complete prepared pulse compression before capture");
        capture.retain(recording);
      }
    } else if (capture.live()) {
      unsupported("Retire the captured prepared compression graph before eager reuse");
    }
    ResourceUse use{&done, nullptr, stream, recording.active()};
    if (shape.references) {
      copy_reference_status<<<blocks(shape.references), threads, 0, stream>>>(flags,
                                                                              runtime_index(status),
                                                                              shape.references);
      cuda_check(cudaGetLastError());
    }
    if (shape.rows) {
      auto* samples = static_cast<Complex<T>*>(memory);
      execute_rows(shape,
                   in,
                   out,
                   status,
                   samples,
                   samples + shape.rows * shape.length,
                   workspace,
                   *plan,
                   stream);
    }
    use.finish();
    warmed |= !recording.active();
  }
};

extern "C" curf_status curf_prepared_pulse_compression_create(
    const DLTensor* input_metadata,
    const DLTensor* reference,
    int32_t axis,
    curf_compression_output mode,
    curf_compression_normalization normalization,
    cudaStream_t stream,
    curf_prepared_pulse_compression** output,
    curf_error* error) {
  using namespace curf::detail;
  return guard_call("curf_prepared_pulse_compression_create", error, [=] {
    if (!output || *output) throw std::invalid_argument("Prepared handle storage must hold null");
    check_stream_context(stream);
    if (capture_info(stream).active()) unsupported("Prepare pulse compression before capture");
    auto shape = compression_shape(input_metadata, reference, axis, mode, normalization, false);
    shape.reference = runtime_layout(reference, kDLComplex, input_metadata->dtype.bits);
    auto owner = std::make_unique<curf_prepared_pulse_compression>(std::move(shape),
                                                                   input_metadata->dtype.bits,
                                                                   stream);
    if (owner->bits == 64)
      owner->prepare<float>(normalization);
    else
      owner->prepare<double>(normalization);
    *output = owner.release();
  });
}

extern "C" curf_status curf_prepared_pulse_compression_requirements(
    const curf_prepared_pulse_compression* owner,
    curf_weighted_compression_requirements* output,
    int64_t* output_shape,
    uint64_t output_capacity,
    int64_t* status_shape,
    uint64_t status_capacity,
    curf_error* error) {
  using namespace curf::detail;
  return guard_call("curf_prepared_pulse_compression_requirements", error, [=] {
    if (!owner) throw std::invalid_argument("Prepared compression handle is null");
    const std::array borrowed{metadata_region_for(std::span(owner, 1))};
    publish_compression_requirements(owner->shape,
                                     owner->bits,
                                     output,
                                     output_shape,
                                     output_capacity,
                                     status_shape,
                                     status_capacity,
                                     borrowed);
  });
}

extern "C" curf_status curf_prepared_pulse_compression_run(curf_prepared_pulse_compression* owner,
                                                           const DLTensor* input,
                                                           const DLTensor* output,
                                                           const DLTensor* reference_status,
                                                           cudaStream_t stream,
                                                           curf_error* error) {
  return curf::detail::guard_call("curf_prepared_pulse_compression_run", error, [=] {
    if (!owner) throw std::invalid_argument("Prepared compression handle is null");
    if (owner->bits == 64)
      owner->run<float>(input, output, reference_status, stream);
    else
      owner->run<double>(input, output, reference_status, stream);
  });
}

extern "C" curf_status curf_prepared_pulse_compression_wait_for_graph_retirement(
    const curf_prepared_pulse_compression* owner,
    curf_error* error) {
  return curf::detail::guard_call(
      "curf_prepared_pulse_compression_wait_for_graph_retirement",
      error,
      [=] {
        if (!owner) throw std::invalid_argument("Prepared compression handle is null");
        owner->capture.wait();
      });
}

extern "C" curf_status curf_prepared_pulse_compression_close(
    curf_prepared_pulse_compression** owner,
    curf_error* error) {
  using namespace curf::detail;
  return guard_call("curf_prepared_pulse_compression_close", error, [=] {
    if (!owner) throw std::invalid_argument("Prepared compression handle storage is null");
    if (!*owner) return;
    auto& state = **owner;
    ContextScope scope(state.context);
    state.drain();
    if (state.memory) {
      cuda_check(cudaFree(state.memory));
      state.memory = nullptr;
    }
    delete *owner;
    *owner = nullptr;
  });
}

extern "C" void curf_prepared_pulse_compression_destroy(curf_prepared_pulse_compression* owner) {
  if (owner) owner->capture.defer(&owner->retirement);
}

extern "C" curf_status curf_pulse_compress_weighted_requirements(
    const DLTensor* input,
    const DLTensor* reference,
    const curf_pulse_weighting* weighting,
    int32_t axis,
    curf_compression_output mode,
    curf_compression_normalization normalization,
    curf_weighted_compression_requirements* output,
    int64_t* output_shape,
    uint64_t output_capacity,
    int64_t* status_shape,
    uint64_t status_capacity,
    curf_error* error) {
  using namespace curf::detail;
  return guard_call("curf_pulse_compress_weighted_requirements", error, [=] {
    const auto shape =
        weighted_shape(input, reference, weighting, axis, mode, normalization, false);
    std::vector<MetadataRegion> borrowed{metadata_region_for(std::span(weighting, 1))};
    if (weighting->window) borrowed.push_back(metadata_region_for(std::span(weighting->window, 1)));
    for (const auto* tensor : {input, reference, weighting->weights}) {
      if (!tensor) continue;
      borrowed.push_back(metadata_region_for(std::span(tensor, 1)));
      borrowed.push_back(metadata_region_for(std::span(tensor->shape, tensor->ndim)));
      if (tensor->strides)
        borrowed.push_back(metadata_region_for(std::span(tensor->strides, tensor->ndim)));
    }
    publish_compression_requirements(shape.compression,
                                     input->dtype.bits,
                                     output,
                                     output_shape,
                                     output_capacity,
                                     status_shape,
                                     status_capacity,
                                     borrowed);
  });
}

extern "C" curf_status curf_pulse_compress_weighted(const DLTensor* input,
                                                    const DLTensor* reference,
                                                    const curf_pulse_weighting* weighting,
                                                    const DLTensor* output,
                                                    const DLTensor* reference_status,
                                                    int32_t axis,
                                                    curf_compression_output mode,
                                                    curf_compression_normalization normalization,
                                                    cudaStream_t stream,
                                                    curf_error* error) {
  using namespace curf::detail;
  return guard_call("curf_pulse_compress_weighted", error, [=] {
    check_stream_context(stream);
    if (capture_info(stream).active()) unsupported("Design weighted filters outside capture");
    const auto shape = weighted_shape(input, reference, weighting, axis, mode, normalization, true);
    const auto out = runtime_layout(output, kDLComplex, input->dtype.bits);
    const auto status = reference_status_layout(reference_status);
    validate_destinations(shape.compression, shape.compression.input, out, status);
    if (metadata_regions_overlap(shape.weights.region, out.region) ||
        metadata_regions_overlap(shape.weights.region, status.region))
      throw std::invalid_argument("Weighted compression outputs overlap supplied weights");
    const auto launch = [&]<typename T>() {
      auto coefficients = design_filter<T>(shape, runtime_index(status), normalization, stream);
      const auto* data =
          coefficients ? static_cast<const Complex<T>*>(coefficients->data) : nullptr;
      execute<T>(shape.compression, out, status, normalization, stream, data);
    };
    if (input->dtype.bits == 64)
      launch.template operator()<float>();
    else
      launch.template operator()<double>();
  });
}

extern "C" curf_status curf_prepared_pulse_compression_create_weighted(
    const DLTensor* input_metadata,
    const DLTensor* reference,
    const curf_pulse_weighting* weighting,
    int32_t axis,
    curf_compression_output mode,
    curf_compression_normalization normalization,
    cudaStream_t stream,
    curf_prepared_pulse_compression** output,
    curf_error* error) {
  using namespace curf::detail;
  return guard_call("curf_prepared_pulse_compression_create_weighted", error, [=] {
    if (!output || *output) throw std::invalid_argument("Prepared handle storage must hold null");
    check_stream_context(stream);
    if (capture_info(stream).active()) unsupported("Prepare weighted filters outside capture");
    const auto shape =
        weighted_shape(input_metadata, reference, weighting, axis, mode, normalization, true, true);
    auto owner = std::make_unique<curf_prepared_pulse_compression>(shape.compression,
                                                                   input_metadata->dtype.bits,
                                                                   stream);
    if (owner->bits == 64)
      owner->prepare<float>(normalization, &shape);
    else
      owner->prepare<double>(normalization, &shape);
    *output = owner.release();
  });
}
