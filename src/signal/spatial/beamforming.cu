// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cuda/std/complex>
#include <cuda/std/limits>
#include <memory>
#include <optional>

#include "array_math.hpp"
#include "common/processing/c_api_guard.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/beamforming.h"
#include "curf/signal/covariance.h"
#include "subspace_internal.cuh"

namespace curf::detail::beamforming {
  using Index = std::int64_t;
  using Shape = std::vector<Index>;
  constexpr int threads = 128;
  template <class T>
  using Complex = cuda::std::complex<T>;

  constexpr std::uint32_t samples_flag = 1u, looks_flag = 8u, status_flag = 16u, rows_flag = 32u;

  enum class Operation { beamform, bartlett_snapshots, bartlett_covariance, mvdr_snapshots, mvdr };

  struct Inputs {
    const DLTensor* data;
    const DLTensor* steering;
    const DLTensor* mask = nullptr;
    const DLTensor* directions = nullptr;
    const DLTensor* rows = nullptr;
  };

  struct Outputs {
    const DLTensor* samples = nullptr;
    const DLTensor* weights = nullptr;
    const DLTensor* spectrum = nullptr;
    const DLTensor* looks = nullptr;
    const DLTensor* directions = nullptr;
    const DLTensor* rows = nullptr;
  };

  struct Description {
    RuntimeLayout data, steering, mask, directions, rows;
    Shape prefix, collection, samples_shape, weights_shape, spectrum_shape;
    Index items, channels, beams, payload, capacity, channel_stride;
    int bits;
    bool item_steering, item_validity;
  };

  Index elements(std::span<const Index> shape) {
    const auto n = compact_storage_bytes(shape, 1);
    if (n > INT64_MAX) throw std::invalid_argument("Tensor element count overflows");
    return static_cast<Index>(n);
  }

  RuntimeLayout role(const DLTensor* tensor,
                     const Shape& shape,
                     int code,
                     int bits,
                     bool execute,
                     bool scalar_vector = false) {
    if (!tensor) return {};
    auto descriptor = *tensor;
    Index one = 1;
    if (shape.empty()) {
      if (descriptor.ndim != 0 &&
          !(scalar_vector && descriptor.ndim == 1 && descriptor.shape && descriptor.shape[0] == 1))
        throw std::invalid_argument("Expected scalar tensor");
      descriptor.ndim = 1;
      descriptor.shape = &one;
      descriptor.strides = nullptr;
    }
    auto layout = runtime_layout(&descriptor, code, bits, execute);
    if (shape.empty()) {
      layout.shape.clear();
      layout.strides.clear();
    } else if (layout.shape != shape) {
      throw std::invalid_argument("Tensor shape does not match its beamforming role");
    }
    return layout;
  }

  Description describe(Inputs in,
                       Operation op,
                       int axis,
                       bool execute,
                       const Shape* prepared = nullptr,
                       int prepared_bits = 0) {
    if ((!prepared && (!in.data || in.data->ndim < 1)) || !in.steering || in.steering->ndim < 2)
      throw std::invalid_argument("Beamforming requires primary input and a steering tensor");
    const int bits = prepared ? prepared_bits : in.data->dtype.bits;
    if (bits != 64 && bits != 128) throw std::invalid_argument("Expected complex64 or complex128");
    auto data = prepared ? RuntimeLayout{} : runtime_layout(in.data, kDLComplex, bits, execute);
    const auto& shape = prepared ? *prepared : data.shape;
    const bool contraction = op == Operation::beamform;
    if (contraction) {
      if (axis < 0) axis += shape.size();
      if (axis < 0 || axis >= static_cast<int>(shape.size()))
        throw std::invalid_argument("Channel axis is out of range");
    } else {
      if (shape.size() < 2) throw std::invalid_argument("Expected a matrix payload");
      axis = static_cast<int>(shape.size()) - 2;
    }
    const auto channels = shape[axis];
    if (channels < 1 || (!contraction && shape.back() < 1))
      throw std::invalid_argument("Matrix payload extents must be positive");
    if ((op == Operation::mvdr || op == Operation::bartlett_covariance) && shape.back() != channels)
      throw std::invalid_argument("Covariance must be square");
    Shape prefix(shape.begin(), shape.begin() + axis);
    Shape collection = prefix;
    Index capacity = 1;
    if (in.rows) {
      if (collection.empty()) throw std::invalid_argument("valid_rows requires a row axis");
      capacity = collection.back();
      collection.pop_back();
    }
    auto steering = runtime_layout(in.steering, kDLComplex, bits, execute);
    const auto beams = steering.shape[steering.shape.size() - 2];
    Shape spectrum_shape = prefix;
    spectrum_shape.push_back(beams);
    Shape weights_shape = spectrum_shape;
    weights_shape.push_back(channels);
    const bool item_steering = steering.shape.size() != 2;
    if (steering.shape.back() != channels || (item_steering && steering.shape != weights_shape))
      throw std::invalid_argument("Steering channel count or item prefix disagrees");
    const bool item_validity = in.directions && in.directions->ndim != 1;
    const Shape validity_shape = item_validity ? spectrum_shape : Shape{beams};
    auto directions = role(in.directions, validity_shape, kDLUInt, 8, execute);
    const auto payload = elements(std::span(shape).subspan(axis + 1));
    Shape mask_shape = prefix;
    mask_shape.push_back(payload);
    const int mask_code = in.mask && in.mask->dtype.code == kDLBool ? kDLBool : kDLUInt;
    auto mask = role(in.mask, mask_shape, mask_code, 8, execute);
    auto rows = role(in.rows, collection, kDLInt, 64, execute, true);
    Shape samples_shape = shape;
    samples_shape[axis] = beams;
    const auto channel_stride = !prepared && channels > 1 ? data.strides[axis] : 0;
    if ((op == Operation::mvdr || op == Operation::mvdr_snapshots) && elements(spectrum_shape) &&
        elements(weights_shape) > INT64_MAX / (bits / 8))
      throw std::invalid_argument("Beamforming workspace size overflows");
    const Index items = elements(prefix);
    return {std::move(data),
            std::move(steering),
            std::move(mask),
            std::move(directions),
            std::move(rows),
            std::move(prefix),
            std::move(collection),
            std::move(samples_shape),
            std::move(weights_shape),
            std::move(spectrum_shape),
            items,
            channels,
            beams,
            payload,
            capacity,
            channel_stride,
            bits,
            item_steering,
            item_validity};
  }

  unsigned blocks(Index count) { return static_cast<unsigned>(std::min<Index>(count, 65535)); }

  unsigned linear_blocks(Index count) { return blocks(1 + (count - 1) / threads); }

  cudaMemPool_t temporary_pool() {
    auto& resources = resource_cache().device();
    const std::lock_guard lock(resources.mutex);
    resources.prepare();
    return resources.pool;
  }

}  // namespace curf::detail::beamforming

#include "beamforming_blas.cuh"
#include "beamforming_kernels.cuh"

namespace curf::detail::beamforming {
  struct ResultLayouts {
    RuntimeLayout samples, weights, spectrum, looks, directions, rows;
  };

  ResultLayouts check_outputs(const Description& d,
                              Inputs in,
                              Outputs out,
                              Operation op,
                              bool use_angle_scratch = false) {
    const bool adaptive = op == Operation::mvdr || op == Operation::mvdr_snapshots;
    if ((op == Operation::beamform && !out.samples) ||
        (!use_angle_scratch &&
         ((!adaptive && op != Operation::beamform && !out.spectrum) ||
          (adaptive && ((!out.weights && !out.spectrum) || !out.directions)))) ||
        (op == Operation::bartlett_snapshots && in.mask && !out.looks) ||
        static_cast<bool>(in.rows) != static_cast<bool>(out.rows))
      throw std::invalid_argument("Missing required beamforming output");
    ResultLayouts result{role(out.samples, d.samples_shape, kDLComplex, d.bits, true),
                         role(out.weights, d.weights_shape, kDLComplex, d.bits, true),
                         role(out.spectrum, d.spectrum_shape, kDLFloat, d.bits / 2, true),
                         role(out.looks, d.prefix, kDLInt, 64, true),
                         role(out.directions, d.spectrum_shape, kDLUInt, 32, true),
                         role(out.rows, d.collection, kDLUInt, 32, true, true)};
    const std::array writable{result.samples.region,
                              result.weights.region,
                              result.spectrum.region,
                              result.looks.region,
                              result.directions.region,
                              result.rows.region};
    const std::array borrowed{d.data.region,
                              d.steering.region,
                              d.mask.region,
                              d.directions.region,
                              d.rows.region};
    check_spatial_metadata(writable, borrowed);
    return result;
  }

  Mvdr mvdr_arguments(const Description& d, const ResultLayouts& out) {
    return {response(d),
            runtime_index(out.weights),
            runtime_index(out.spectrum),
            runtime_index(out.directions),
            d.items,
            d.channels,
            d.beams};
  }

  void publish_rows(const Description& d, const RuntimeLayout& status, cudaStream_t stream) {
    if (!status.count) return;
    validate_rows<<<linear_blocks(status.count), threads, 0, stream>>>(runtime_index(d.rows),
                                                                       runtime_index(status),
                                                                       status.count,
                                                                       d.capacity);
    cuda_check(cudaGetLastError());
  }

  template <class T>
  void projection(const Description& d,
                  const ResultLayouts& out,
                  Operation op,
                  cudaStream_t stream) {
    const auto rows = runtime_index(d.rows);
    if (op == Operation::beamform) {
      if (out.samples.count && !dense_contract<T>(d, out.samples, stream)) {
        const Samples args{runtime_index(d.data),
                           runtime_index(out.samples),
                           rows,
                           matrix_index(d.steering),
                           d.channels,
                           d.beams,
                           d.payload,
                           d.capacity,
                           d.channel_stride,
                           d.item_steering};
        contract<T>
            <<<linear_blocks(out.samples.count), threads, 0, stream>>>(args, out.samples.count);
        cuda_check(cudaGetLastError());
      }
      return;
    }
    const auto mask = matrix_index(d.mask, true);
    const auto looks = runtime_index(out.looks);
    if (d.items && out.looks.count) {
      count_looks<<<blocks(d.items), threads, 0, stream>>>(mask,
                                                           rows,
                                                           looks,
                                                           d.items,
                                                           d.payload,
                                                           d.capacity);
      cuda_check(cudaGetLastError());
    }
    if (!out.spectrum.count) return;
    const Bartlett args{matrix_index(d.data),
                        mask,
                        response(d),
                        rows,
                        runtime_index(out.spectrum),
                        looks,
                        d.items,
                        d.channels,
                        d.beams,
                        d.payload,
                        d.capacity};
    if (op == Operation::bartlett_snapshots)
      bartlett<T, true><<<linear_blocks(out.spectrum.count), threads, 0, stream>>>(args);
    else
      bartlett<T, false><<<linear_blocks(out.spectrum.count), threads, 0, stream>>>(args);
    cuda_check(cudaGetLastError());
  }

  struct FactorStorage {
    void* data;
    std::uint32_t* status;
  };

  FactorStorage factor_storage(void* memory, std::uint64_t bytes) {
    auto* end = static_cast<std::byte*>(memory) + bytes;
    return {memory, reinterpret_cast<std::uint32_t*>(end)};
  }

  template <class T>
  void submit_factor(const RuntimeLayout& data,
                     const RuntimeLayout& rows,
                     const RuntimeLayout& looks,
                     Index items,
                     Index channels,
                     Index capacity,
                     FactorStorage storage,
                     cudaStream_t stream) {
    factor<T><<<blocks(items), threads, 0, stream>>>(matrix_index(data),
                                                     runtime_index(rows),
                                                     runtime_index(looks),
                                                     static_cast<Complex<T>*>(storage.data),
                                                     storage.status,
                                                     items,
                                                     channels,
                                                     capacity);
    cuda_check(cudaGetLastError());
  }

  constexpr Index max_solve_blocks = 512;
  constexpr std::uint64_t solve_scratch_budget = 64 * 1024 * 1024;

  constexpr unsigned solve_blocks(Index work, std::uint64_t bytes_per_lane) {
    const auto budget_blocks = solve_scratch_budget / bytes_per_lane / threads;
    const auto work_blocks = 1 + (work - 1) / threads;
    return static_cast<unsigned>(std::min({static_cast<std::uint64_t>(work_blocks),
                                           static_cast<std::uint64_t>(max_solve_blocks),
                                           std::max(std::uint64_t{1}, budget_blocks)}));
  }

  static_assert(solve_blocks(1048576, 64 * 16) == 512);
  static_assert(solve_blocks(1048576, 128 * 16) == 256);

  template <class T>
  void solve(const Mvdr& e, FactorStorage storage, cudaMemPool_t pool, cudaStream_t stream) {
    const Index work = e.items * e.beams;
    const auto bytes_per_lane = checked_span_multiply(e.channels, sizeof(Complex<T>));
    // Each launched lane reuses its solve vector on subsequent grid-stride iterations.
    const auto grid = solve_blocks(work, bytes_per_lane);
    const auto slots = std::min(work, static_cast<Index>(grid) * threads);
    const auto bytes = checked_span_multiply(slots, bytes_per_lane);
    AsyncMemory scratch(bytes, pool, stream);
    mvdr<T><<<grid, threads, 0, stream>>>(e,
                                          static_cast<const Complex<T>*>(storage.data),
                                          storage.status,
                                          static_cast<Complex<T>*>(scratch.data),
                                          slots);
    cuda_check(cudaGetLastError());
    scratch.release();
  }

  template <class T>
  void factor_and_solve(const Description& d,
                        const ResultLayouts& out,
                        const RuntimeLayout& matrix,
                        const RuntimeLayout& looks,
                        FactorStorage storage,
                        cudaMemPool_t pool,
                        cudaStream_t stream) {
    submit_factor<T>(matrix, d.rows, looks, d.items, d.channels, d.capacity, storage, stream);
    solve<T>(mvdr_arguments(d, out), storage, pool, stream);
  }

  DLTensor compact_tensor(void* pointer, Shape& shape, DLDevice device, DLDataType dtype) {
    return {pointer,
            device,
            static_cast<int>(shape.size()),
            dtype,
            shape.empty() ? nullptr : shape.data(),
            nullptr,
            0};
  }

  void execute_described(Inputs in,
                         Outputs out,
                         Operation op,
                         const Description& d,
                         const ResultLayouts& results,
                         cudaStream_t stream) {
    const bool adaptive = op == Operation::mvdr || op == Operation::mvdr_snapshots;
    if (op != Operation::mvdr_snapshots || !results.directions.count)
      publish_rows(d, results.rows, stream);
    if (!adaptive) {
      if (d.bits == 64)
        projection<float>(d, results, op, stream);
      else
        projection<double>(d, results, op, stream);
      return;
    }
    if (!results.directions.count) return;
    Shape matrix = d.prefix;
    matrix.insert(matrix.end(), {d.channels, d.channels});
    const auto bytes = compact_storage_bytes(matrix, d.bits / 8);
    const auto pool = temporary_pool();
    AsyncMemory factor_memory(checked_span_add(bytes, checked_span_multiply(d.items, 4)),
                              pool,
                              stream);
    const auto storage = factor_storage(factor_memory.data, bytes);
    std::optional<AsyncMemory> snapshots;
    RuntimeLayout covariance, looks;
    if (op == Operation::mvdr_snapshots) {
      const auto counts_bytes = checked_span_multiply(d.items, sizeof(Index));
      snapshots.emplace(checked_span_add(bytes, counts_bytes), pool, stream);
      Shape item_shape = d.prefix;
      int ordinal = 0;
      cuda_check(cudaGetDevice(&ordinal));
      const DLDevice device{kDLCUDA, ordinal};
      const auto matrix_tensor = compact_tensor(snapshots->data, matrix, device, in.data->dtype);
      auto* count_data = static_cast<std::byte*>(snapshots->data) + bytes;
      const auto count_tensor = compact_tensor(count_data, item_shape, device, {kDLInt, 64, 1});
      curf_error error = CURF_ERROR_INIT;
      const auto result = curf_covariance(in.data,
                                          in.mask,
                                          in.rows,
                                          &matrix_tensor,
                                          &count_tensor,
                                          out.rows,
                                          stream,
                                          &error);
      if (result != CURF_SUCCESS) throw Error(result, error);
      covariance = runtime_layout(&matrix_tensor, kDLComplex, d.bits);
      looks = role(&count_tensor, d.prefix, kDLInt, 64, true);
    }
    const auto& factor_input = snapshots ? covariance : d.data;
    if (d.bits == 64)
      factor_and_solve<float>(d, results, factor_input, looks, storage, pool, stream);
    else
      factor_and_solve<double>(d, results, factor_input, looks, storage, pool, stream);
    if (snapshots) snapshots->release();
    factor_memory.release();
  }

  void execute(Inputs in, Outputs out, Operation op, int axis, cudaStream_t stream) {
    check_stream_context(stream);
    if (op == Operation::mvdr || op == Operation::mvdr_snapshots) reject_capture(stream);
    const auto d = describe(in, op, axis, true);
    execute_described(in, out, op, d, check_outputs(d, in, out, op), stream);
  }

  void borrow_metadata(std::vector<MetadataRegion>& borrowed, const DLTensor* tensor) {
    if (!tensor) return;
    borrowed.push_back(metadata_region_for(std::span(tensor, 1)));
    if (tensor->ndim > 0) {
      borrowed.push_back(metadata_region_for(std::span(tensor->shape, tensor->ndim)));
      if (tensor->strides)
        borrowed.push_back(metadata_region_for(std::span(tensor->strides, tensor->ndim)));
    }
  }

  template <class Requirements>
  void requirements(Inputs in,
                    const Description& d,
                    std::uint32_t flags,
                    Requirements* result,
                    Index* shapes,
                    std::uint64_t capacity,
                    std::span<const MetadataRegion> extra = {}) {
    const auto complex = static_cast<std::uint8_t>(d.bits);
    const std::array codes{kDLComplex, kDLComplex, kDLFloat, kDLInt, kDLUInt, kDLUInt};
    const std::array<std::uint8_t, 6> bits{complex,
                                           complex,
                                           static_cast<std::uint8_t>(complex / 2),
                                           64,
                                           32,
                                           32};
    const std::array<const Shape*, 6> extents{&d.samples_shape,
                                              &d.weights_shape,
                                              &d.spectrum_shape,
                                              &d.prefix,
                                              &d.spectrum_shape,
                                              &d.collection};
    if (in.rows) flags |= rows_flag;
    Requirements record{};
    std::array<curf_tensor_requirements*, 6> fields{};
    if constexpr (std::is_same_v<Requirements, curf_processing_requirements>) {
      fields[flags & samples_flag ? 0 : 2] = &record.output;
      fields[5] = &record.validation_status;
    } else if constexpr (std::is_same_v<Requirements, curf_bartlett_requirements>) {
      fields[2] = &record.spectrum;
      fields[3] = &record.look_counts;
      fields[5] = &record.row_count_status;
    } else {
      fields[1] = &record.weights;
      fields[2] = &record.spectrum;
      fields[4] = &record.direction_status;
      fields[5] = &record.row_count_status;
    }
    std::size_t rank = 0;
    for (std::size_t i = 0; i < extents.size(); ++i) {
      if (!(flags & (1u << i))) continue;
      const auto& shape = *extents[i];
      const auto bytes = static_cast<std::uint64_t>(bits[i] / 8);
      *fields[i] = {{static_cast<std::uint8_t>(codes[i]), bits[i], 1},
                    static_cast<int>(shape.size()),
                    bytes,
                    compact_storage_bytes(shape, bytes)};
      if (fields[i]->storage_bytes > INT64_MAX)
        throw std::invalid_argument("Beamforming output byte size overflows");
      rank += shape.size();
    }
    if (!result || (shapes ? capacity < rank : capacity != 0))
      throw std::invalid_argument("Invalid beamforming requirements storage");
    std::vector<MetadataRegion> borrowed(extra.begin(), extra.end());
    for (const auto* tensor : {in.data, in.steering, in.mask, in.directions, in.rows})
      borrow_metadata(borrowed, tensor);
    const std::array writable{metadata_region_for(std::span(result, 1)),
                              metadata_region_for(std::span(shapes, shapes ? rank : 0))};
    check_spatial_metadata(writable, borrowed);
    if (shapes)
      for (std::size_t i = 0; i < extents.size(); ++i)
        if (flags & (1u << i)) shapes = std::copy(extents[i]->begin(), extents[i]->end(), shapes);
    if (in.rows) record.flags |= CURF_REQUIREMENTS_HAS_VALIDATION_STATUS;
    if constexpr (std::is_same_v<Requirements, curf_bartlett_requirements>) {
      if (flags & looks_flag) record.flags |= CURF_BARTLETT_HAS_LOOK_COUNTS;
    }
    if constexpr (std::is_same_v<Requirements, curf_mvdr_requirements>)
      record.flags |= flags & (CURF_MVDR_WEIGHTS | CURF_MVDR_SPECTRUM);
    *result = record;
  }

  std::uint32_t adaptive_outputs(std::uint32_t flags) {
    constexpr auto selectable = CURF_MVDR_WEIGHTS | CURF_MVDR_SPECTRUM;
    if (!flags || (flags & ~selectable))
      throw std::invalid_argument("Invalid MVDR output selection");
    return flags | status_flag;
  }
}  // namespace curf::detail::beamforming

using namespace curf::detail;
using namespace curf::detail::beamforming;

struct curf_prepared_mvdr {
  Shape shape;
  int bits;
  CUcontext context;
  unsigned long long identity;  // NOLINT(runtime/int)
  FactorStorage factor{};
  Completion completion;
  std::mutex mutex;

  curf_prepared_mvdr(Shape shape,
                     int bits,
                     CUcontext context,
                     unsigned long long identity)  // NOLINT(runtime/int)
      : shape(std::move(shape)), bits(bits), context(context), identity(identity) {}

  void check_context() const {
    CUcontext current = nullptr;
    unsigned long long current_id = 0;  // NOLINT(runtime/int)
    driver_check(driver::context_current(&current));
    if (current != context)
      throw std::invalid_argument("Prepared MVDR belongs to a different CUDA context");
    driver_check(driver::context_id(current, &current_id));
    if (current_id != identity)
      throw std::invalid_argument("Prepared MVDR belongs to an expired CUDA context");
  }
};

extern "C" curf_status curf_prepared_mvdr_create(const DLTensor* covariance,
                                                 curf_prepared_mvdr** prepared,
                                                 cudaStream_t stream,
                                                 curf_error* error) {
  return guard_call("curf_prepared_mvdr_create", error, [&] {
    if (!covariance || covariance->ndim < 2 || !covariance->shape || !prepared)
      throw std::invalid_argument("Prepared MVDR requires covariance and a handle destination");
    check_stream_context(stream);
    reject_capture(stream);
    CUcontext context = nullptr;
    unsigned long long identity = 0;  // NOLINT(runtime/int)
    driver_check(driver::context_current(&context));
    driver_check(driver::context_id(context, &identity));
    const int bits = covariance->dtype.bits;
    if (bits != 64 && bits != 128) throw std::invalid_argument("Expected complex64 or complex128");
    const auto layout = runtime_layout(covariance, kDLComplex, bits);
    const auto channels = layout.shape.back();
    if (channels <= 0 || layout.shape[layout.shape.size() - 2] != channels)
      throw std::invalid_argument("Prepared covariance must be a positive square matrix");
    const auto items = layout.count / channels / channels;
    auto result = std::make_unique<curf_prepared_mvdr>(layout.shape, bits, context, identity);
    if (items) {
      const auto bytes = compact_storage_bytes(layout.shape, bits / 8);
      AsyncMemory memory(checked_span_add(bytes, checked_span_multiply(items, 4)),
                         temporary_pool(),
                         stream);
      const auto storage = factor_storage(memory.data, bytes);
      if (bits == 64)
        submit_factor<float>(layout, {}, {}, items, channels, 1, storage, stream);
      else
        submit_factor<double>(layout, {}, {}, items, channels, 1, storage, stream);
      result->completion.record(stream);
      result->factor = storage;
      memory.data = nullptr;
    }
    *prepared = result.release();
  });
}

extern "C" curf_status curf_prepared_mvdr_destroy(curf_prepared_mvdr* prepared, curf_error* error) {
  return guard_call("curf_prepared_mvdr_destroy", error, [&] {
    if (!prepared) return;
    prepared->check_context();
    if (prepared->completion.poisoned)
      throw std::runtime_error("Cannot prove completion of the prepared MVDR factorization");
    if (prepared->completion.recorded) cuda_check(cudaEventSynchronize(prepared->completion.event));
    if (prepared->factor.data) cuda_check(cudaFree(prepared->factor.data));
    delete prepared;
  });
}

namespace curf::detail::beamforming {
  void evaluate_prepared(curf_prepared_mvdr& prepared,
                         const Description& d,
                         const ResultLayouts& results,
                         cudaStream_t stream) {
    if (!results.directions.count) return;
    const auto e = mvdr_arguments(d, results);
    const std::lock_guard lock(prepared.mutex);
    prepared.completion.recover_on(stream);
    prepared.completion.wait(stream);
    ResourceUse use{&prepared.completion, nullptr, stream};
    const auto pool = temporary_pool();
    if (d.bits == 64)
      solve<float>(e, prepared.factor, pool, stream);
    else
      solve<double>(e, prepared.factor, pool, stream);
    use.finish();
  }
}  // namespace curf::detail::beamforming

extern "C" curf_status curf_mvdr_prepared(curf_prepared_mvdr* prepared,
                                          const DLTensor* steering,
                                          const DLTensor* direction_validity,
                                          const DLTensor* weights,
                                          const DLTensor* spectrum,
                                          const DLTensor* direction_status,
                                          cudaStream_t stream,
                                          curf_error* error) {
  return guard_call("curf_mvdr_prepared", error, [&] {
    if (!prepared) throw std::invalid_argument("Prepared MVDR handle is required");
    check_stream_context(stream);
    reject_capture(stream);
    prepared->check_context();
    const Inputs in{nullptr, steering, nullptr, direction_validity};
    const auto d = describe(in, Operation::mvdr, 0, true, &prepared->shape, prepared->bits);
    Outputs out{};
    out.weights = weights;
    out.spectrum = spectrum;
    out.directions = direction_status;
    const auto results = check_outputs(d, in, out, Operation::mvdr);
    evaluate_prepared(*prepared, d, results, stream);
  });
}

extern "C" curf_status curf_beamform(const DLTensor* samples,
                                     const DLTensor* weights,
                                     const DLTensor* valid_rows,
                                     const DLTensor* output,
                                     const DLTensor* row_count_status,
                                     int channel_axis,
                                     cudaStream_t stream,
                                     curf_error* error) {
  return guard_call("curf_beamform", error, [&] {
    const Inputs in{samples, weights, nullptr, nullptr, valid_rows};
    Outputs out{};
    out.samples = output;
    out.rows = row_count_status;
    execute(in, out, Operation::beamform, channel_axis, stream);
  });
}

extern "C" curf_status curf_beamform_requirements(const DLTensor* samples,
                                                  const DLTensor* weights,
                                                  const DLTensor* valid_rows,
                                                  int channel_axis,
                                                  curf_processing_requirements* result,
                                                  int64_t* shapes,
                                                  uint64_t capacity,
                                                  curf_error* error) {
  return guard_call("curf_beamform_requirements", error, [&] {
    const Inputs in{samples, weights, nullptr, nullptr, valid_rows};
    const auto d = describe(in, Operation::beamform, channel_axis, false);
    requirements(in, d, samples_flag, result, shapes, capacity);
  });
}

extern "C" curf_status curf_bartlett_spectrum_from_snapshots(const DLTensor* snapshots,
                                                             const DLTensor* steering,
                                                             const DLTensor* mask,
                                                             const DLTensor* direction_validity,
                                                             const DLTensor* valid_rows,
                                                             const DLTensor* spectrum,
                                                             const DLTensor* look_counts,
                                                             const DLTensor* row_count_status,
                                                             cudaStream_t stream,
                                                             curf_error* error) {
  return guard_call("curf_bartlett_spectrum_from_snapshots", error, [&] {
    const Inputs in{snapshots, steering, mask, direction_validity, valid_rows};
    Outputs out{};
    out.spectrum = spectrum;
    out.looks = look_counts;
    out.rows = row_count_status;
    execute(in, out, Operation::bartlett_snapshots, 0, stream);
  });
}

extern "C" curf_status curf_bartlett_spectrum_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* steering,
    const DLTensor* mask,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    uint8_t report_look_counts,
    curf_bartlett_requirements* result,
    int64_t* shapes,
    uint64_t capacity,
    curf_error* error) {
  return guard_call("curf_bartlett_spectrum_from_snapshots_requirements", error, [&] {
    const Inputs in{snapshots, steering, mask, direction_validity, valid_rows};
    if (report_look_counts > 1) throw std::invalid_argument("Invalid look count option");
    const auto d = describe(in, Operation::bartlett_snapshots, 0, false);
    requirements(in,
                 d,
                 CURF_MVDR_SPECTRUM | ((mask || report_look_counts) ? looks_flag : 0),
                 result,
                 shapes,
                 capacity);
  });
}

extern "C" curf_status curf_bartlett_spectrum_from_covariance(const DLTensor* covariance,
                                                              const DLTensor* steering,
                                                              const DLTensor* direction_validity,
                                                              const DLTensor* valid_rows,
                                                              const DLTensor* spectrum,
                                                              const DLTensor* row_count_status,
                                                              cudaStream_t stream,
                                                              curf_error* error) {
  return guard_call("curf_bartlett_spectrum_from_covariance", error, [&] {
    const Inputs in{covariance, steering, nullptr, direction_validity, valid_rows};
    Outputs out{};
    out.spectrum = spectrum;
    out.rows = row_count_status;
    execute(in, out, Operation::bartlett_covariance, 0, stream);
  });
}

extern "C" curf_status curf_bartlett_spectrum_from_covariance_requirements(
    const DLTensor* covariance,
    const DLTensor* steering,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    curf_processing_requirements* result,
    int64_t* shapes,
    uint64_t capacity,
    curf_error* error) {
  return guard_call("curf_bartlett_spectrum_from_covariance_requirements", error, [&] {
    const Inputs in{covariance, steering, nullptr, direction_validity, valid_rows};
    const auto d = describe(in, Operation::bartlett_covariance, 0, false);
    requirements(in, d, CURF_MVDR_SPECTRUM, result, shapes, capacity);
  });
}

extern "C" curf_status curf_mvdr_from_covariance(const DLTensor* covariance,
                                                 const DLTensor* steering,
                                                 const DLTensor* direction_validity,
                                                 const DLTensor* valid_rows,
                                                 const DLTensor* weights,
                                                 const DLTensor* spectrum,
                                                 const DLTensor* direction_status,
                                                 const DLTensor* row_count_status,
                                                 cudaStream_t stream,
                                                 curf_error* error) {
  return guard_call("curf_mvdr_from_covariance", error, [&] {
    const Inputs in{covariance, steering, nullptr, direction_validity, valid_rows};
    Outputs out{};
    out.weights = weights;
    out.spectrum = spectrum;
    out.directions = direction_status;
    out.rows = row_count_status;
    execute(in, out, Operation::mvdr, 0, stream);
  });
}

extern "C" curf_status curf_mvdr_from_covariance_requirements(const DLTensor* covariance,
                                                              const DLTensor* steering,
                                                              const DLTensor* direction_validity,
                                                              const DLTensor* valid_rows,
                                                              uint32_t outputs,
                                                              curf_mvdr_requirements* result,
                                                              int64_t* shapes,
                                                              uint64_t capacity,
                                                              curf_error* error) {
  return guard_call("curf_mvdr_from_covariance_requirements", error, [&] {
    const Inputs in{covariance, steering, nullptr, direction_validity, valid_rows};
    const auto d = describe(in, Operation::mvdr, 0, false);
    requirements(in, d, adaptive_outputs(outputs), result, shapes, capacity);
  });
}

extern "C" curf_status curf_mvdr_from_snapshots(const DLTensor* snapshots,
                                                const DLTensor* steering,
                                                const DLTensor* mask,
                                                const DLTensor* direction_validity,
                                                const DLTensor* valid_rows,
                                                const DLTensor* weights,
                                                const DLTensor* spectrum,
                                                const DLTensor* direction_status,
                                                const DLTensor* row_count_status,
                                                cudaStream_t stream,
                                                curf_error* error) {
  return guard_call("curf_mvdr_from_snapshots", error, [&] {
    const Inputs in{snapshots, steering, mask, direction_validity, valid_rows};
    Outputs out{};
    out.weights = weights;
    out.spectrum = spectrum;
    out.directions = direction_status;
    out.rows = row_count_status;
    execute(in, out, Operation::mvdr_snapshots, 0, stream);
  });
}

extern "C" curf_status curf_mvdr_from_snapshots_requirements(const DLTensor* snapshots,
                                                             const DLTensor* steering,
                                                             const DLTensor* mask,
                                                             const DLTensor* direction_validity,
                                                             const DLTensor* valid_rows,
                                                             uint32_t outputs,
                                                             curf_mvdr_requirements* result,
                                                             int64_t* shapes,
                                                             uint64_t capacity,
                                                             curf_error* error) {
  return guard_call("curf_mvdr_from_snapshots_requirements", error, [&] {
    const Inputs in{snapshots, steering, mask, direction_validity, valid_rows};
    const auto d = describe(in, Operation::mvdr_snapshots, 0, false);
    requirements(in, d, adaptive_outputs(outputs), result, shapes, capacity);
  });
}

extern "C" curf_status curf_mvdr_prepared_requirements(const curf_prepared_mvdr* prepared,
                                                       const DLTensor* steering,
                                                       const DLTensor* direction_validity,
                                                       uint32_t outputs,
                                                       curf_mvdr_requirements* result,
                                                       int64_t* shapes,
                                                       uint64_t capacity,
                                                       curf_error* error) {
  return guard_call("curf_mvdr_prepared_requirements", error, [&] {
    const Inputs in{nullptr, steering, nullptr, direction_validity};
    if (!prepared) throw std::invalid_argument("Prepared MVDR handle is required");
    const auto d = describe(in, Operation::mvdr, 0, false, &prepared->shape, prepared->bits);
    const std::array borrowed{metadata_region_for(std::span(prepared, 1))};
    requirements(in, d, adaptive_outputs(outputs), result, shapes, capacity, borrowed);
  });
}

namespace curf::detail::beamforming {
  struct AngleScan {
    const DLTensor* directions;
    std::span<const double> azimuth, elevation;
    int32_t requested;
    const DLTensor* counts;
    double separation;
    uint8_t partial;
    curf_angle_convention convention;
    uint8_t refine;
  };

  struct BoundedAngles {
    const DLTensor* angles;
    const DLTensor* written;
    const DLTensor* overflow;
    const DLTensor* status;
  };

  std::span<const double> grid_axis(const double* axis, uint64_t count) {
    if (!axis || !count || count > PTRDIFF_MAX / sizeof(double))
      throw std::invalid_argument("Invalid beamforming scan axis");
    return {axis, count};
  }

  struct ScanLayouts {
    subspace::Batch batch;
    RuntimeLayout directions, counts;
  };

  ScanLayouts describe_scan(const Description& d,
                            const DLTensor* rows,
                            const AngleScan& scan,
                            bool execution) {
    subspace::validate_selection_controls(scan.separation,
                                          scan.partial,
                                          scan.convention,
                                          scan.refine);
    if (!d.beams || (!scan.counts && (scan.requested < 0 || scan.requested > d.beams)))
      throw std::invalid_argument("Invalid scan size or requested count");
    RuntimeLayout directions;
    if (scan.directions) {
      directions =
          subspace::role(scan.directions, Shape{d.beams, 3}, kDLFloat, d.bits / 2, execution);
    } else {
      if (scan.azimuth.empty() || scan.elevation.empty() ||
          checked_span_multiply(scan.azimuth.size(), scan.elevation.size()) !=
              static_cast<uint64_t>(d.beams))
        throw std::invalid_argument("Grid extents must match the steering direction count");
      if (!execution)
        subspace::validate_grid_axes(scan.azimuth, scan.elevation, scan.convention, scan.refine);
    }
    auto batch = subspace::batch(d.prefix, rows, execution);
    auto counts = role(scan.counts, d.prefix, kDLInt, 32, execution);
    return {std::move(batch), std::move(directions), std::move(counts)};
  }

  __global__ void angle_item_status(const __grid_constant__ RuntimeIndex rows,
                                    const __grid_constant__ RuntimeIndex requested_counts,
                                    const __grid_constant__ RuntimeIndex looks,
                                    const __grid_constant__ RuntimeIndex directions,
                                    const __grid_constant__ RuntimeIndex status,
                                    Index items,
                                    Index capacity,
                                    Index beams,
                                    int32_t requested) {
    for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; item < items;
         item += static_cast<Index>(gridDim.x) * blockDim.x) {
      uint32_t value = CURF_ANGLE_SELECTION_INACTIVE_ROW;
      if (spatial::active_item(rows, item, capacity)) {
        const auto n = requested_counts.data ? read<int32_t>(requested_counts, item) : requested;
        value = CURF_ANGLE_SELECTION_SUCCESS;
        if (n < 0 || n > beams)
          value = CURF_ANGLE_SELECTION_INVALID_REQUESTED_COUNT;
        else if (n) {
          if (looks.data && read<Index>(looks, item) == 0)
            value = CURF_ANGLE_SELECTION_NO_VALID_LOOKS;
          if (directions.data) {
            // The solver propagates a factor-wide outcome to every direction before checking
            // validity.
            const auto first = read<uint32_t>(directions, item * beams);
            if (first == CURF_MVDR_NO_LOOKS) value = CURF_ANGLE_SELECTION_NO_VALID_LOOKS;
            if (first == CURF_MVDR_INVALID_COVARIANCE) value = CURF_ANGLE_SELECTION_INVALID_DATA;
          }
        }
      }
      write(status, item, value);
    }
  }

  void execute_angles(Inputs in,
                      Outputs out,
                      Operation op,
                      curf_prepared_mvdr* prepared,
                      const AngleScan& scan,
                      BoundedAngles angles,
                      cudaStream_t stream) {
    check_stream_context(stream);
    reject_capture(stream);
    if (prepared) prepared->check_context();
    const auto d = describe(in,
                            op,
                            0,
                            true,
                            prepared ? &prepared->shape : nullptr,
                            prepared ? prepared->bits : 0);
    const auto layout = describe_scan(d, in.rows, scan, true);
    const auto result = subspace::angle_outputs(layout.batch,
                                                d.bits / 2,
                                                in.rows,
                                                angles.angles,
                                                angles.written,
                                                angles.overflow,
                                                angles.status,
                                                out.rows);
    auto outputs = check_outputs(d, in, out, op, true);
    const std::array writable{outputs.spectrum.region,
                              outputs.looks.region,
                              outputs.directions.region,
                              result.angles.region,
                              result.written.region,
                              result.overflow.region,
                              result.status.region,
                              result.row_status.region};
    const std::array borrowed{d.data.region,
                              d.steering.region,
                              d.mask.region,
                              d.directions.region,
                              d.rows.region,
                              layout.directions.region,
                              layout.counts.region,
                              metadata_region_for(scan.azimuth),
                              metadata_region_for(scan.elevation)};
    check_spatial_metadata(writable, borrowed);
    const bool adaptive = op == Operation::mvdr || op == Operation::mvdr_snapshots;
    auto shape = d.spectrum_shape;
    const auto spectrum_bytes = out.spectrum ? 0 : compact_storage_bytes(shape, d.bits / 16);
    const auto status_bytes =
        adaptive && !out.directions ? compact_storage_bytes(shape, sizeof(uint32_t)) : 0;
    const auto total_bytes = checked_span_add(spectrum_bytes, status_bytes);
    std::optional<AsyncMemory> workspace, grid_workspace;
    const auto grid = scan.directions ? subspace::Grid{}
                                      : subspace::stage_grid(scan.azimuth,
                                                             scan.elevation,
                                                             scan.convention,
                                                             scan.refine,
                                                             d.beams,
                                                             d.items != 0,
                                                             stream,
                                                             grid_workspace);
    if (total_bytes) {
      workspace.emplace(total_bytes, temporary_pool(), stream);
      int device = 0;
      cuda_check(cudaGetDevice(&device));
      const auto scratch_layout = [&](void* data, DLDataType dtype) {
        const auto descriptor = compact_tensor(data, shape, {kDLCUDA, device}, dtype);
        return runtime_layout(&descriptor, dtype.code, dtype.bits);
      };
      if (spectrum_bytes)
        outputs.spectrum =
            scratch_layout(workspace->data, {kDLFloat, static_cast<uint8_t>(d.bits / 2), 1});
      if (status_bytes)
        outputs.directions =
            scratch_layout(static_cast<std::byte*>(workspace->data) + spectrum_bytes,
                           {kDLUInt, 32, 1});
    }
    if (prepared)
      evaluate_prepared(*prepared, d, outputs, stream);
    else
      execute_described(in, out, op, d, outputs, stream);
    if (d.items) {
      angle_item_status<<<linear_blocks(d.items), threads, 0, stream>>>(
          runtime_index(d.rows),
          runtime_index(layout.counts),
          runtime_index(outputs.looks),
          runtime_index(outputs.directions),
          runtime_index(result.status),
          d.items,
          d.capacity,
          d.beams,
          scan.requested);
      cuda_check(cudaGetLastError());
      subspace::launch_selection(layout.batch,
                                 result,
                                 {outputs.spectrum,
                                  layout.directions,
                                  d.directions,
                                  outputs.directions,
                                  layout.counts,
                                  d.beams,
                                  scan.requested,
                                  d.item_validity},
                                 grid,
                                 d.bits / 2,
                                 scan.separation,
                                 scan.partial,
                                 scan.convention,
                                 subspace::SelectionOrigin::standalone,
                                 stream);
    }
    if (grid_workspace) grid_workspace->release();
    if (workspace) workspace->release();
  }

  void query_angles(Inputs in,
                    Operation op,
                    const curf_prepared_mvdr* prepared,
                    const AngleScan& scan,
                    Index angle_capacity,
                    curf_tensor_requirements* spectrum,
                    curf_tensor_requirements* looks,
                    curf_tensor_requirements* directions,
                    curf_angle_selection_requirements* result,
                    Index* shapes,
                    uint64_t shape_capacity) {
    if (!result || angle_capacity < 0 || (in.mask && op == Operation::bartlett_snapshots && !looks))
      throw std::invalid_argument("Invalid angle requirements destination");
    const auto d = describe(in,
                            op,
                            0,
                            false,
                            prepared ? &prepared->shape : nullptr,
                            prepared ? prepared->bits : 0);
    const auto scan_layout = describe_scan(d, in.rows, scan, false);
    const auto& batch = scan_layout.batch;
    const DLDataType real{kDLFloat, static_cast<uint8_t>(d.bits / 2), 1};
    const auto angle_shape = subspace::with(batch.items, {angle_capacity, 2});
    std::vector<subspace::Requirement> required{{real, angle_shape},
                                                {{kDLInt, 64, 1}, batch.items},
                                                {{kDLUInt, 8, 1}, batch.items},
                                                {{kDLUInt, 32, 1}, batch.items}};
    if (in.rows) required.push_back({{kDLUInt, 32, 1}, batch.collections});
    if (spectrum) required.push_back({real, d.spectrum_shape});
    if (looks) required.push_back({{kDLInt, 64, 1}, batch.items});
    if (directions) required.push_back({{kDLUInt, 32, 1}, d.spectrum_shape});
    std::vector<MetadataRegion> metadata{metadata_region_for(std::span(result, 1))};
    for (auto* role : {spectrum, looks, directions})
      if (role) metadata.push_back(metadata_region_for(std::span(role, 1)));
    const auto writable = metadata.size();
    if (prepared) metadata.push_back(metadata_region_for(std::span(prepared, 1)));
    for (const auto* tensor :
         {in.data, in.steering, in.mask, in.directions, in.rows, scan.directions, scan.counts})
      borrow_metadata(metadata, tensor);
    if (!scan.azimuth.empty()) {
      metadata.push_back(metadata_region_for(scan.azimuth));
      metadata.push_back(metadata_region_for(scan.elevation));
    }
    const std::span regions(metadata);
    check_spatial_metadata(regions.first(writable), regions.subspan(writable));
    std::array<curf_tensor_requirements, 8> records{};
    subspace::publish(required, records.data(), records.size(), shapes, shape_capacity, metadata);
    *result = {records[0],
               records[1],
               records[2],
               records[3],
               in.rows ? records[4] : curf_tensor_requirements{},
               in.rows ? CURF_REQUIREMENTS_HAS_VALIDATION_STATUS : 0};
    std::size_t next = in.rows ? 5 : 4;
    if (spectrum) *spectrum = records[next++];
    if (looks) *looks = records[next++];
    if (directions) *directions = records[next];
  }
}  // namespace curf::detail::beamforming

extern "C" curf_status curf_estimate_bartlett_from_snapshots(const DLTensor* snapshots,
                                                             const DLTensor* steering,
                                                             const DLTensor* mask,
                                                             const DLTensor* directions,
                                                             const DLTensor* direction_validity,
                                                             const DLTensor* valid_rows,
                                                             int32_t requested_count,
                                                             const DLTensor* requested_counts,
                                                             const DLTensor* spectrum,
                                                             const DLTensor* look_counts,
                                                             const DLTensor* angles,
                                                             const DLTensor* written_count,
                                                             const DLTensor* overflow,
                                                             const DLTensor* status,
                                                             const DLTensor* row_count_status,
                                                             double minimum_separation_rad,
                                                             uint8_t partial_results,
                                                             curf_angle_convention convention,
                                                             cudaStream_t stream,
                                                             curf_error* error) {
  return guard_call("curf_estimate_bartlett_from_snapshots", error, [&] {
    execute_angles({snapshots, steering, mask, direction_validity, valid_rows},
                   {nullptr, nullptr, spectrum, look_counts, nullptr, row_count_status},
                   Operation::bartlett_snapshots,
                   nullptr,
                   {directions,
                    {},
                    {},
                    requested_count,
                    requested_counts,
                    minimum_separation_rad,
                    partial_results,
                    convention,
                    0},
                   {angles, written_count, overflow, status},
                   stream);
  });
}

extern "C" curf_status curf_estimate_bartlett_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* steering,
    const DLTensor* mask,
    const DLTensor* directions,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* look_counts_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_bartlett_from_snapshots_requirements", error, [&] {
    query_angles({snapshots, steering, mask, direction_validity, valid_rows},
                 Operation::bartlett_snapshots,
                 nullptr,
                 {directions,
                  {},
                  {},
                  requested_count,
                  requested_counts,
                  minimum_separation_rad,
                  partial_results,
                  convention,
                  0},
                 angle_capacity,
                 spectrum_result,
                 look_counts_result,
                 nullptr,
                 result,
                 shapes,
                 shape_capacity);
  });
}

extern "C" curf_status curf_estimate_bartlett_grid_from_snapshots(
    const DLTensor* snapshots,
    const DLTensor* steering,
    const DLTensor* mask,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    const DLTensor* spectrum,
    const DLTensor* look_counts,
    const DLTensor* angles,
    const DLTensor* written_count,
    const DLTensor* overflow,
    const DLTensor* status,
    const DLTensor* row_count_status,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_estimate_bartlett_grid_from_snapshots", error, [&] {
    execute_angles({snapshots, steering, mask, direction_validity, valid_rows},
                   {nullptr, nullptr, spectrum, look_counts, nullptr, row_count_status},
                   Operation::bartlett_snapshots,
                   nullptr,
                   {nullptr,
                    grid_axis(azimuth, azimuth_count),
                    grid_axis(elevation, elevation_count),
                    requested_count,
                    requested_counts,
                    minimum_separation_rad,
                    partial_results,
                    convention,
                    refine},
                   {angles, written_count, overflow, status},
                   stream);
  });
}

extern "C" curf_status curf_estimate_bartlett_grid_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* steering,
    const DLTensor* mask,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* look_counts_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_bartlett_grid_from_snapshots_requirements", error, [&] {
    query_angles({snapshots, steering, mask, direction_validity, valid_rows},
                 Operation::bartlett_snapshots,
                 nullptr,
                 {nullptr,
                  grid_axis(azimuth, azimuth_count),
                  grid_axis(elevation, elevation_count),
                  requested_count,
                  requested_counts,
                  minimum_separation_rad,
                  partial_results,
                  convention,
                  refine},
                 angle_capacity,
                 spectrum_result,
                 look_counts_result,
                 nullptr,
                 result,
                 shapes,
                 shape_capacity);
  });
}

extern "C" curf_status curf_estimate_bartlett_from_covariance(const DLTensor* covariance,
                                                              const DLTensor* steering,
                                                              const DLTensor* directions,
                                                              const DLTensor* direction_validity,
                                                              const DLTensor* valid_rows,
                                                              int32_t requested_count,
                                                              const DLTensor* requested_counts,
                                                              const DLTensor* spectrum,
                                                              const DLTensor* angles,
                                                              const DLTensor* written_count,
                                                              const DLTensor* overflow,
                                                              const DLTensor* status,
                                                              const DLTensor* row_count_status,
                                                              double minimum_separation_rad,
                                                              uint8_t partial_results,
                                                              curf_angle_convention convention,
                                                              cudaStream_t stream,
                                                              curf_error* error) {
  return guard_call("curf_estimate_bartlett_from_covariance", error, [&] {
    execute_angles({covariance, steering, nullptr, direction_validity, valid_rows},
                   {nullptr, nullptr, spectrum, nullptr, nullptr, row_count_status},
                   Operation::bartlett_covariance,
                   nullptr,
                   {directions,
                    {},
                    {},
                    requested_count,
                    requested_counts,
                    minimum_separation_rad,
                    partial_results,
                    convention,
                    0},
                   {angles, written_count, overflow, status},
                   stream);
  });
}

extern "C" curf_status curf_estimate_bartlett_from_covariance_requirements(
    const DLTensor* covariance,
    const DLTensor* steering,
    const DLTensor* directions,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_bartlett_from_covariance_requirements", error, [&] {
    query_angles({covariance, steering, nullptr, direction_validity, valid_rows},
                 Operation::bartlett_covariance,
                 nullptr,
                 {directions,
                  {},
                  {},
                  requested_count,
                  requested_counts,
                  minimum_separation_rad,
                  partial_results,
                  convention,
                  0},
                 angle_capacity,
                 spectrum_result,
                 nullptr,
                 nullptr,
                 result,
                 shapes,
                 shape_capacity);
  });
}

extern "C" curf_status curf_estimate_bartlett_grid_from_covariance(
    const DLTensor* covariance,
    const DLTensor* steering,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    const DLTensor* spectrum,
    const DLTensor* angles,
    const DLTensor* written_count,
    const DLTensor* overflow,
    const DLTensor* status,
    const DLTensor* row_count_status,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_estimate_bartlett_grid_from_covariance", error, [&] {
    execute_angles({covariance, steering, nullptr, direction_validity, valid_rows},
                   {nullptr, nullptr, spectrum, nullptr, nullptr, row_count_status},
                   Operation::bartlett_covariance,
                   nullptr,
                   {nullptr,
                    grid_axis(azimuth, azimuth_count),
                    grid_axis(elevation, elevation_count),
                    requested_count,
                    requested_counts,
                    minimum_separation_rad,
                    partial_results,
                    convention,
                    refine},
                   {angles, written_count, overflow, status},
                   stream);
  });
}

extern "C" curf_status curf_estimate_bartlett_grid_from_covariance_requirements(
    const DLTensor* covariance,
    const DLTensor* steering,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_bartlett_grid_from_covariance_requirements", error, [&] {
    query_angles({covariance, steering, nullptr, direction_validity, valid_rows},
                 Operation::bartlett_covariance,
                 nullptr,
                 {nullptr,
                  grid_axis(azimuth, azimuth_count),
                  grid_axis(elevation, elevation_count),
                  requested_count,
                  requested_counts,
                  minimum_separation_rad,
                  partial_results,
                  convention,
                  refine},
                 angle_capacity,
                 spectrum_result,
                 nullptr,
                 nullptr,
                 result,
                 shapes,
                 shape_capacity);
  });
}

extern "C" curf_status curf_estimate_mvdr_from_snapshots(const DLTensor* snapshots,
                                                         const DLTensor* steering,
                                                         const DLTensor* mask,
                                                         const DLTensor* directions,
                                                         const DLTensor* direction_validity,
                                                         const DLTensor* valid_rows,
                                                         int32_t requested_count,
                                                         const DLTensor* requested_counts,
                                                         const DLTensor* spectrum,
                                                         const DLTensor* direction_status,
                                                         const DLTensor* angles,
                                                         const DLTensor* written_count,
                                                         const DLTensor* overflow,
                                                         const DLTensor* status,
                                                         const DLTensor* row_count_status,
                                                         double minimum_separation_rad,
                                                         uint8_t partial_results,
                                                         curf_angle_convention convention,
                                                         cudaStream_t stream,
                                                         curf_error* error) {
  return guard_call("curf_estimate_mvdr_from_snapshots", error, [&] {
    execute_angles({snapshots, steering, mask, direction_validity, valid_rows},
                   {nullptr, nullptr, spectrum, nullptr, direction_status, row_count_status},
                   Operation::mvdr_snapshots,
                   nullptr,
                   {directions,
                    {},
                    {},
                    requested_count,
                    requested_counts,
                    minimum_separation_rad,
                    partial_results,
                    convention,
                    0},
                   {angles, written_count, overflow, status},
                   stream);
  });
}

extern "C" curf_status curf_estimate_mvdr_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* steering,
    const DLTensor* mask,
    const DLTensor* directions,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* direction_status_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_mvdr_from_snapshots_requirements", error, [&] {
    query_angles({snapshots, steering, mask, direction_validity, valid_rows},
                 Operation::mvdr_snapshots,
                 nullptr,
                 {directions,
                  {},
                  {},
                  requested_count,
                  requested_counts,
                  minimum_separation_rad,
                  partial_results,
                  convention,
                  0},
                 angle_capacity,
                 spectrum_result,
                 nullptr,
                 direction_status_result,
                 result,
                 shapes,
                 shape_capacity);
  });
}

extern "C" curf_status curf_estimate_mvdr_grid_from_snapshots(const DLTensor* snapshots,
                                                              const DLTensor* steering,
                                                              const DLTensor* mask,
                                                              const double* azimuth,
                                                              uint64_t azimuth_count,
                                                              const double* elevation,
                                                              uint64_t elevation_count,
                                                              const DLTensor* direction_validity,
                                                              const DLTensor* valid_rows,
                                                              int32_t requested_count,
                                                              const DLTensor* requested_counts,
                                                              const DLTensor* spectrum,
                                                              const DLTensor* direction_status,
                                                              const DLTensor* angles,
                                                              const DLTensor* written_count,
                                                              const DLTensor* overflow,
                                                              const DLTensor* status,
                                                              const DLTensor* row_count_status,
                                                              double minimum_separation_rad,
                                                              uint8_t partial_results,
                                                              curf_angle_convention convention,
                                                              uint8_t refine,
                                                              cudaStream_t stream,
                                                              curf_error* error) {
  return guard_call("curf_estimate_mvdr_grid_from_snapshots", error, [&] {
    execute_angles({snapshots, steering, mask, direction_validity, valid_rows},
                   {nullptr, nullptr, spectrum, nullptr, direction_status, row_count_status},
                   Operation::mvdr_snapshots,
                   nullptr,
                   {nullptr,
                    grid_axis(azimuth, azimuth_count),
                    grid_axis(elevation, elevation_count),
                    requested_count,
                    requested_counts,
                    minimum_separation_rad,
                    partial_results,
                    convention,
                    refine},
                   {angles, written_count, overflow, status},
                   stream);
  });
}

extern "C" curf_status curf_estimate_mvdr_grid_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* steering,
    const DLTensor* mask,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* direction_status_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_mvdr_grid_from_snapshots_requirements", error, [&] {
    query_angles({snapshots, steering, mask, direction_validity, valid_rows},
                 Operation::mvdr_snapshots,
                 nullptr,
                 {nullptr,
                  grid_axis(azimuth, azimuth_count),
                  grid_axis(elevation, elevation_count),
                  requested_count,
                  requested_counts,
                  minimum_separation_rad,
                  partial_results,
                  convention,
                  refine},
                 angle_capacity,
                 spectrum_result,
                 nullptr,
                 direction_status_result,
                 result,
                 shapes,
                 shape_capacity);
  });
}

extern "C" curf_status curf_estimate_mvdr_from_covariance(const DLTensor* covariance,
                                                          const DLTensor* steering,
                                                          const DLTensor* directions,
                                                          const DLTensor* direction_validity,
                                                          const DLTensor* valid_rows,
                                                          int32_t requested_count,
                                                          const DLTensor* requested_counts,
                                                          const DLTensor* spectrum,
                                                          const DLTensor* direction_status,
                                                          const DLTensor* angles,
                                                          const DLTensor* written_count,
                                                          const DLTensor* overflow,
                                                          const DLTensor* status,
                                                          const DLTensor* row_count_status,
                                                          double minimum_separation_rad,
                                                          uint8_t partial_results,
                                                          curf_angle_convention convention,
                                                          cudaStream_t stream,
                                                          curf_error* error) {
  return guard_call("curf_estimate_mvdr_from_covariance", error, [&] {
    execute_angles({covariance, steering, nullptr, direction_validity, valid_rows},
                   {nullptr, nullptr, spectrum, nullptr, direction_status, row_count_status},
                   Operation::mvdr,
                   nullptr,
                   {directions,
                    {},
                    {},
                    requested_count,
                    requested_counts,
                    minimum_separation_rad,
                    partial_results,
                    convention,
                    0},
                   {angles, written_count, overflow, status},
                   stream);
  });
}

extern "C" curf_status curf_estimate_mvdr_from_covariance_requirements(
    const DLTensor* covariance,
    const DLTensor* steering,
    const DLTensor* directions,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* direction_status_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_mvdr_from_covariance_requirements", error, [&] {
    query_angles({covariance, steering, nullptr, direction_validity, valid_rows},
                 Operation::mvdr,
                 nullptr,
                 {directions,
                  {},
                  {},
                  requested_count,
                  requested_counts,
                  minimum_separation_rad,
                  partial_results,
                  convention,
                  0},
                 angle_capacity,
                 spectrum_result,
                 nullptr,
                 direction_status_result,
                 result,
                 shapes,
                 shape_capacity);
  });
}

extern "C" curf_status curf_estimate_mvdr_grid_from_covariance(const DLTensor* covariance,
                                                               const DLTensor* steering,
                                                               const double* azimuth,
                                                               uint64_t azimuth_count,
                                                               const double* elevation,
                                                               uint64_t elevation_count,
                                                               const DLTensor* direction_validity,
                                                               const DLTensor* valid_rows,
                                                               int32_t requested_count,
                                                               const DLTensor* requested_counts,
                                                               const DLTensor* spectrum,
                                                               const DLTensor* direction_status,
                                                               const DLTensor* angles,
                                                               const DLTensor* written_count,
                                                               const DLTensor* overflow,
                                                               const DLTensor* status,
                                                               const DLTensor* row_count_status,
                                                               double minimum_separation_rad,
                                                               uint8_t partial_results,
                                                               curf_angle_convention convention,
                                                               uint8_t refine,
                                                               cudaStream_t stream,
                                                               curf_error* error) {
  return guard_call("curf_estimate_mvdr_grid_from_covariance", error, [&] {
    execute_angles({covariance, steering, nullptr, direction_validity, valid_rows},
                   {nullptr, nullptr, spectrum, nullptr, direction_status, row_count_status},
                   Operation::mvdr,
                   nullptr,
                   {nullptr,
                    grid_axis(azimuth, azimuth_count),
                    grid_axis(elevation, elevation_count),
                    requested_count,
                    requested_counts,
                    minimum_separation_rad,
                    partial_results,
                    convention,
                    refine},
                   {angles, written_count, overflow, status},
                   stream);
  });
}

extern "C" curf_status curf_estimate_mvdr_grid_from_covariance_requirements(
    const DLTensor* covariance,
    const DLTensor* steering,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    const DLTensor* valid_rows,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* direction_status_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_mvdr_grid_from_covariance_requirements", error, [&] {
    query_angles({covariance, steering, nullptr, direction_validity, valid_rows},
                 Operation::mvdr,
                 nullptr,
                 {nullptr,
                  grid_axis(azimuth, azimuth_count),
                  grid_axis(elevation, elevation_count),
                  requested_count,
                  requested_counts,
                  minimum_separation_rad,
                  partial_results,
                  convention,
                  refine},
                 angle_capacity,
                 spectrum_result,
                 nullptr,
                 direction_status_result,
                 result,
                 shapes,
                 shape_capacity);
  });
}

extern "C" curf_status curf_estimate_mvdr_prepared(curf_prepared_mvdr* prepared,
                                                   const DLTensor* steering,
                                                   const DLTensor* directions,
                                                   const DLTensor* direction_validity,
                                                   int32_t requested_count,
                                                   const DLTensor* requested_counts,
                                                   const DLTensor* spectrum,
                                                   const DLTensor* direction_status,
                                                   const DLTensor* angles,
                                                   const DLTensor* written_count,
                                                   const DLTensor* overflow,
                                                   const DLTensor* status,
                                                   double minimum_separation_rad,
                                                   uint8_t partial_results,
                                                   curf_angle_convention convention,
                                                   cudaStream_t stream,
                                                   curf_error* error) {
  return guard_call("curf_estimate_mvdr_prepared", error, [&] {
    if (!prepared) throw std::invalid_argument("Prepared MVDR handle is required");
    execute_angles({nullptr, steering, nullptr, direction_validity, nullptr},
                   {nullptr, nullptr, spectrum, nullptr, direction_status, nullptr},
                   Operation::mvdr,
                   prepared,
                   {directions,
                    {},
                    {},
                    requested_count,
                    requested_counts,
                    minimum_separation_rad,
                    partial_results,
                    convention,
                    0},
                   {angles, written_count, overflow, status},
                   stream);
  });
}

extern "C" curf_status curf_estimate_mvdr_prepared_requirements(
    const curf_prepared_mvdr* prepared,
    const DLTensor* steering,
    const DLTensor* directions,
    const DLTensor* direction_validity,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* direction_status_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_mvdr_prepared_requirements", error, [&] {
    if (!prepared) throw std::invalid_argument("Prepared MVDR handle is required");
    query_angles({nullptr, steering, nullptr, direction_validity, nullptr},
                 Operation::mvdr,
                 prepared,
                 {directions,
                  {},
                  {},
                  requested_count,
                  requested_counts,
                  minimum_separation_rad,
                  partial_results,
                  convention,
                  0},
                 angle_capacity,
                 spectrum_result,
                 nullptr,
                 direction_status_result,
                 result,
                 shapes,
                 shape_capacity);
  });
}

extern "C" curf_status curf_estimate_mvdr_grid_prepared(curf_prepared_mvdr* prepared,
                                                        const DLTensor* steering,
                                                        const double* azimuth,
                                                        uint64_t azimuth_count,
                                                        const double* elevation,
                                                        uint64_t elevation_count,
                                                        const DLTensor* direction_validity,
                                                        int32_t requested_count,
                                                        const DLTensor* requested_counts,
                                                        const DLTensor* spectrum,
                                                        const DLTensor* direction_status,
                                                        const DLTensor* angles,
                                                        const DLTensor* written_count,
                                                        const DLTensor* overflow,
                                                        const DLTensor* status,
                                                        double minimum_separation_rad,
                                                        uint8_t partial_results,
                                                        curf_angle_convention convention,
                                                        uint8_t refine,
                                                        cudaStream_t stream,
                                                        curf_error* error) {
  return guard_call("curf_estimate_mvdr_grid_prepared", error, [&] {
    if (!prepared) throw std::invalid_argument("Prepared MVDR handle is required");
    execute_angles({nullptr, steering, nullptr, direction_validity, nullptr},
                   {nullptr, nullptr, spectrum, nullptr, direction_status, nullptr},
                   Operation::mvdr,
                   prepared,
                   {nullptr,
                    grid_axis(azimuth, azimuth_count),
                    grid_axis(elevation, elevation_count),
                    requested_count,
                    requested_counts,
                    minimum_separation_rad,
                    partial_results,
                    convention,
                    refine},
                   {angles, written_count, overflow, status},
                   stream);
  });
}

extern "C" curf_status curf_estimate_mvdr_grid_prepared_requirements(
    const curf_prepared_mvdr* prepared,
    const DLTensor* steering,
    const double* azimuth,
    uint64_t azimuth_count,
    const double* elevation,
    uint64_t elevation_count,
    const DLTensor* direction_validity,
    int32_t requested_count,
    const DLTensor* requested_counts,
    double minimum_separation_rad,
    uint8_t partial_results,
    curf_angle_convention convention,
    uint8_t refine,
    int64_t angle_capacity,
    curf_tensor_requirements* spectrum_result,
    curf_tensor_requirements* direction_status_result,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_mvdr_grid_prepared_requirements", error, [&] {
    if (!prepared) throw std::invalid_argument("Prepared MVDR handle is required");
    query_angles({nullptr, steering, nullptr, direction_validity, nullptr},
                 Operation::mvdr,
                 prepared,
                 {nullptr,
                  grid_axis(azimuth, azimuth_count),
                  grid_axis(elevation, elevation_count),
                  requested_count,
                  requested_counts,
                  minimum_separation_rad,
                  partial_results,
                  convention,
                  refine},
                 angle_capacity,
                 spectrum_result,
                 nullptr,
                 direction_status_result,
                 result,
                 shapes,
                 shape_capacity);
  });
}
