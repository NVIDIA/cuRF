// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cfloat>
#include <cuda/std/complex>
#include <limits>

#include "array_math.hpp"
#include "common/processing/c_api_guard.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/eigensystem.h"
#include "eft_thresholds.cuh"
#include "solver.hpp"
#include "spatial_common.cuh"

namespace curf::detail {
  namespace {
    using Index = std::int64_t;
    using Shape = std::vector<Index>;
    constexpr int threads = 128;

    struct ItemLayout {
      RuntimeLayout primary, rows;
      Shape items, collections;
      Index channels, item_count, row_capacity;
    };

    using spatial::tensor_role;

    ItemLayout describe(const DLTensor* input, const DLTensor* rows, bool eigen, bool execution) {
      const int code = eigen ? kDLComplex : kDLFloat;
      const int bits = input ? input->dtype.bits : 0;
      const int payload = eigen ? 2 : 1;
      if (!input || input->ndim < payload || (bits != 32 * payload && bits != 64 * payload))
        throw std::invalid_argument("Unsupported eigensystem input rank or precision");
      auto primary = runtime_layout(input, code, bits, execution);
      const Index channels = primary.shape.back();
      if (channels <= 0 || (eigen && primary.shape[primary.shape.size() - 2] != channels))
        throw std::invalid_argument("Eigensystem input requires a positive channel extent");
      Shape items(primary.shape.begin(), primary.shape.end() - payload);
      Shape collections;
      Index capacity = 1;
      if (rows) {
        if (items.empty()) throw std::invalid_argument("valid_rows requires a row-capacity axis");
        collections.assign(items.begin(), items.end() - 1);
        capacity = items.back();
      }
      auto row_layout = tensor_role(rows, collections, kDLInt, 64, execution, true);
      const auto count = eigen ? primary.count / channels / channels : primary.count / channels;
      return {std::move(primary),
              std::move(row_layout),
              std::move(items),
              std::move(collections),
              channels,
              count,
              capacity};
    }

    Shape eigenvalue_shape(const ItemLayout& item) {
      auto shape = item.items;
      shape.push_back(item.channels);
      return shape;
    }

    unsigned blocks(Index count) { return static_cast<unsigned>(std::min<Index>(count, 65535)); }

    using spatial::load;
    using spatial::store;

    void publish_count_status(const ItemLayout& item,
                              const RuntimeLayout& status,
                              cudaStream_t stream) {
      spatial::validate_row_counts(item.rows, status, item.row_capacity, stream);
    }

    __device__ bool active(const RuntimeIndex& counts, Index capacity, Index item) {
      return spatial::active_item(counts, item, capacity);
    }

    struct EigenTensors {
      RuntimeIndex covariance, values, vectors, status, rows;
      Index channels, items, capacity;
    };

    template <class T>
    __global__ void pack_covariance(const __grid_constant__ EigenTensors a,
                                    cuda::std::complex<T>* packed,
                                    Index first,
                                    T tolerance) {
      using Complex = cuda::std::complex<T>;
      const Index cells = a.channels * a.channels;
      __shared__ int invalid;
      __shared__ T magnitudes[threads], differences[threads];
      for (Index item = blockIdx.x; item < a.items; item += gridDim.x) {
        const Index global_item = first + item;
        const bool enabled = active(a.rows, a.capacity, global_item);
        if (threadIdx.x == 0) invalid = 0;
        __syncthreads();
        auto* matrix = packed + item * cells;
        if (enabled) {
          bool bad = false;
          T local_max{};
          for (Index p = threadIdx.x; p < cells; p += threads) {
            const Index r = p / a.channels, c = p % a.channels;
            const auto value = load<Complex>(a.covariance, global_item * cells + p);
            matrix[c * a.channels + r] = value;
            bad |= !isfinite(value.real()) || !isfinite(value.imag());
            local_max = fmax(local_max, fmax(fabs(value.real()), fabs(value.imag())));
          }
          if (bad) atomicOr(&invalid, 1);
          magnitudes[threadIdx.x] = local_max;
          __syncthreads();
          for (int width = threads / 2; width; width /= 2) {
            if (threadIdx.x < width)
              magnitudes[threadIdx.x] =
                  fmax(magnitudes[threadIdx.x], magnitudes[threadIdx.x + width]);
            __syncthreads();
          }
          const T scale = magnitudes[0];
          __syncthreads();
          if (!invalid && scale > T{}) {
            // Normalize before differencing and taking complex magnitudes, so
            // finite matrices near the type limit cannot overflow the check.
            T norm{}, mismatch{};
            for (Index p = threadIdx.x; p < cells; p += threads) {
              const Index r = p % a.channels, c = p / a.channels;
              const auto value = matrix[p];
              norm = fmax(norm, hypot(value.real() / scale, value.imag() / scale));
              if (r >= c) {
                const auto mirror = matrix[r * a.channels + c];
                const T re = fabs(value.real() / scale - mirror.real() / scale);
                const T im = fabs(value.imag() / scale + mirror.imag() / scale);
                mismatch = fmax(mismatch, fmax(re, im));
              }
            }
            magnitudes[threadIdx.x] = norm;
            differences[threadIdx.x] = mismatch;
            __syncthreads();
            for (int width = threads / 2; width; width /= 2) {
              if (threadIdx.x < width) {
                magnitudes[threadIdx.x] =
                    fmax(magnitudes[threadIdx.x], magnitudes[threadIdx.x + width]);
                differences[threadIdx.x] =
                    fmax(differences[threadIdx.x], differences[threadIdx.x + width]);
              }
              __syncthreads();
            }
            if (threadIdx.x == 0) invalid = differences[0] > tolerance * magnitudes[0];
          }
          __syncthreads();
        }
        // Finite placeholders protect the batched solver after either guard rejects an item.
        if (!enabled || invalid)
          for (Index p = threadIdx.x; p < cells; p += threads)
            matrix[p] = {p / a.channels == p % a.channels ? T{1} : T{}, T{}};
        if (threadIdx.x == 0)
          store(a.status,
                global_item,
                !enabled  ? CURF_EIGENSYSTEM_INACTIVE
                : invalid ? CURF_EIGENSYSTEM_INVALID_MATRIX
                          : CURF_EIGENSYSTEM_SUCCESS);
        __syncthreads();
      }
    }

    template <class T>
    __global__ void publish_eigen(const __grid_constant__ EigenTensors a,
                                  const cuda::std::complex<T>* packed,
                                  const T* values,
                                  const int* info,
                                  Index first) {
      using Complex = cuda::std::complex<T>;
      const Index cells = a.channels * a.channels;
      __shared__ std::uint32_t status;
      for (Index item = blockIdx.x; item < a.items; item += gridDim.x) {
        const Index global_item = first + item;
        if (threadIdx.x == 0) {
          status = load<std::uint32_t>(a.status, global_item);
          if (status == CURF_EIGENSYSTEM_SUCCESS) {
            if (info[item] > 0) status = CURF_EIGENSYSTEM_NO_CONVERGENCE;
            if (info[item] < 0) status = CURF_EIGENSYSTEM_BACKEND_ITEM_FAILURE;
            if (info[item] == 0) {
              const auto* spectrum = values + item * a.channels;
              for (Index c = 0; c < a.channels; ++c)
                if (!isfinite(spectrum[c]) || (c && spectrum[c] < spectrum[c - 1])) {
                  status = CURF_EIGENSYSTEM_BACKEND_ITEM_FAILURE;
                  break;
                }
            }
          }
          store(a.status, global_item, status);
        }
        __syncthreads();
        for (Index c = threadIdx.x; c < a.channels; c += threads) {
          const Index index = item * a.channels + c;
          store(a.values,
                global_item * a.channels + c,
                status == CURF_EIGENSYSTEM_SUCCESS ? values[index] : T{});
        }
        if (a.vectors.data)
          for (Index p = threadIdx.x; p < cells; p += threads) {
            const Index r = p / a.channels, c = p % a.channels;
            const auto value = status == CURF_EIGENSYSTEM_SUCCESS
                                   ? packed[item * cells + c * a.channels + r]
                                   : Complex{};
            store(a.vectors, global_item * cells + p, value);
          }
        __syncthreads();
      }
    }

    template <class T>
    void solve(const ItemLayout& item, const EigenTensors& tensors, cudaStream_t stream) {
      using Complex = cuda::std::complex<T>;
      constexpr auto complex_type = sizeof(T) == sizeof(float) ? CUDA_C_32F : CUDA_C_64F;
      const Index chunk = hermitian_chunk_size(item.channels, item.item_count, sizeof(Complex));
      const Index cells = item.channels * item.channels;
      const cudaMemPool_t pool = current_device_pool();
      AsyncMemory matrices(static_cast<std::size_t>(chunk * cells) * sizeof(Complex), pool, stream);
      AsyncMemory eigenvalues(static_cast<std::size_t>(chunk * item.channels) * sizeof(T),
                              pool,
                              stream);
      AsyncMemory outcomes(static_cast<std::size_t>(chunk) * sizeof(int), pool, stream);
      auto* matrix = static_cast<Complex*>(matrices.data);
      auto* values = static_cast<T*>(eigenvalues.data);
      auto* info = static_cast<int*>(outcomes.data);
      auto slice = tensors;
      try {
        for (Index first = 0; first < item.item_count; first += chunk) {
          slice.items = std::min(chunk, item.item_count - first);
          const auto grid = blocks(slice.items);
          pack_covariance<T>
              <<<grid, threads, 0, stream>>>(slice,
                                             matrix,
                                             first,
                                             T{64} * std::numeric_limits<T>::epsilon());
          cuda_check(cudaGetLastError());
          solve_packed_hermitian(matrix,
                                 values,
                                 info,
                                 item.channels,
                                 slice.items,
                                 complex_type,
                                 tensors.vectors.data != nullptr,
                                 stream);
          publish_eigen<T><<<grid, threads, 0, stream>>>(slice, matrix, values, info, first);
          cuda_check(cudaGetLastError());
        }
        outcomes.release();
        eigenvalues.release();
        matrices.release();
        cuda_check(cudaStreamSynchronize(stream));
      } catch (...) {
        static_cast<void>(cudaStreamSynchronize(stream));
        throw;
      }
    }

    void decompose(const DLTensor* covariance,
                   const DLTensor* rows,
                   const DLTensor* values,
                   const DLTensor* vectors,
                   const DLTensor* status,
                   const DLTensor* row_status,
                   cudaStream_t stream) {
      if (!covariance || !values || !status || bool(rows) != bool(row_status))
        throw std::invalid_argument("Eigendecomposition is missing a required tensor");
      check_stream_context(stream);
      reject_capture(stream);
      const auto item = describe(covariance, rows, true, true);
      const auto output_values =
          tensor_role(values, eigenvalue_shape(item), kDLFloat, covariance->dtype.bits / 2, true);
      const auto output_vectors =
          tensor_role(vectors, item.primary.shape, kDLComplex, covariance->dtype.bits, true);
      const auto flags = tensor_role(status, item.items, kDLUInt, 32, true);
      const auto row_flags = tensor_role(row_status, item.collections, kDLUInt, 32, true, true);
      const std::array writable{output_values.region,
                                output_vectors.region,
                                flags.region,
                                row_flags.region};
      const std::array borrowed{item.primary.region, item.rows.region};
      check_spatial_metadata(writable, borrowed);
      publish_count_status(item, row_flags, stream);
      if (!item.item_count) return;
      const EigenTensors tensors{runtime_index(item.primary),
                                 runtime_index(output_values),
                                 runtime_index(output_vectors),
                                 runtime_index(flags),
                                 runtime_index(item.rows),
                                 item.channels,
                                 item.item_count,
                                 item.row_capacity};
      if (covariance->dtype.bits == 64)
        solve<float>(item, tensors, stream);
      else
        solve<double>(item, tensors, stream);
    }

    void check_eft_controls(double pfa, std::int32_t maximum, std::int32_t minimum, Index looks) {
      if (!(pfa > 0 && pfa < 1) || maximum < 1 || minimum < 0 || minimum > maximum || looks < 0)
        throw std::invalid_argument("Invalid EFT probability, source bounds or uniform look count");
    }

    struct EftControls {
      double pfa;
      std::int32_t maximum, minimum;
      Index looks;
    };

    struct EftTensors {
      RuntimeIndex spectrum, looks, rows, counts, status;
      Index channels, items, capacity;
    };

    __device__ const double* calibrated_cutoffs(Index channels, Index looks, double pfa) {
      for (const auto& entry : kEftThresholds)
        if (channels == entry.channels && looks == entry.looks) {
          if (fabs(pfa - 0.01) <= 1e-7) return entry.p01;
          if (fabs(pfa - 0.05) <= 1e-7) return entry.p05;
        }
      return nullptr;
    }

    template <class T>
    __device__ std::uint32_t eft_item(const EftTensors& a,
                                      Index item,
                                      Index looks,
                                      EftControls controls,
                                      std::int32_t& sources) {
      if (looks < 0) return CURF_EFT_INVALID_LOOK_COUNT;
      if (looks == 0) return CURF_EFT_NO_VALID_LOOKS;
      if (looks < a.channels) return CURF_EFT_INSUFFICIENT_LOOKS;
      if (a.channels < 2 || controls.minimum >= a.channels) return CURF_EFT_UNSUPPORTED_MODEL;
      const Index base = item * a.channels;
      const auto scale = static_cast<double>(load<T>(a.spectrum, base + a.channels - 1));
      const auto first = static_cast<double>(load<T>(a.spectrum, base));
      if (!(first > 0) || !isfinite(scale) || !(scale >= first)) return CURF_EFT_INVALID_SPECTRUM;
      double prior = first;
      for (Index q = 1; q < a.channels; ++q) {
        const auto observed = static_cast<double>(load<T>(a.spectrum, base + q));
        if (!isfinite(observed) || observed < prior) return CURF_EFT_INVALID_SPECTRUM;
        prior = observed;
      }

      const auto* cutoffs = calibrated_cutoffs(a.channels, looks, controls.pfa);
      const double step_probability =
          fmax(controls.pfa / static_cast<double>(a.channels - 1), DBL_MIN);
      const double gaussian = cutoffs ? 0 : sqrt(2.0) * erfcinv(2.0 * step_probability);
      double sum = first / scale;
      Index noise = 1;
      for (Index q = 1; q < a.channels; ++q) {
        const double observed = static_cast<double>(load<T>(a.spectrum, base + q)) / scale;
        sum += observed;
        const auto m = static_cast<double>(q + 1);
        const double term = 15.0 / (m * m + 2.0);
        const double correction = 180.0 / (m * static_cast<double>(looks) * (m * m + 2.0));
        const double root = sqrt(fmax(0., term * term - correction));
        // Solve for a squared first. Rationalization avoids cancellation at large K.
        const double a_decay =
            sqrt(term * term <= correction ? term * .5 : correction / (2 * (term + root)));
        const double profile = a_decay > 0 ? expm1(-2 * a_decay) / expm1(-2 * a_decay * m) : 1 / m;
        const double predicted = sum * profile;
        if (!(predicted > 0)) return CURF_EFT_INVALID_SPECTRUM;
        const double score = (observed / predicted - 1) * sqrt(m * static_cast<double>(looks));
        if (score > (cutoffs ? cutoffs[q - 1] : gaussian)) break;
        noise = q + 1;
      }
      const auto count = min(static_cast<Index>(controls.maximum), a.channels - noise);
      sources = static_cast<std::int32_t>(max(static_cast<Index>(controls.minimum), count));
      return CURF_EFT_SUCCESS;
    }

    template <class T>
    __global__ void eft_kernel(const __grid_constant__ EftTensors a, EftControls controls) {
      const auto stride = static_cast<Index>(gridDim.x) * blockDim.x;
      for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; item < a.items;
           item += stride) {
        std::int32_t count = 0;
        auto outcome = CURF_EFT_INACTIVE;
        if (active(a.rows, a.capacity, item)) {
          const auto looks = a.looks.data ? load<Index>(a.looks, item) : controls.looks;
          outcome = eft_item<T>(a, item, looks, controls, count);
        }
        store(a.counts, item, count);
        store(a.status, item, outcome);
      }
    }

    void estimate(const DLTensor* eigenvalues,
                  const DLTensor* looks,
                  const DLTensor* rows,
                  const DLTensor* sources,
                  const DLTensor* status,
                  const DLTensor* row_status,
                  EftControls controls,
                  cudaStream_t stream) {
      check_eft_controls(controls.pfa, controls.maximum, controls.minimum, controls.looks);
      if (!eigenvalues || !sources || !status || bool(rows) != bool(row_status))
        throw std::invalid_argument("EFT is missing a required tensor");
      check_stream_context(stream);
      const auto item = describe(eigenvalues, rows, false, true);
      const auto look_counts = tensor_role(looks, item.items, kDLInt, 64, true);
      const auto counts = tensor_role(sources, item.items, kDLInt, 32, true);
      const auto flags = tensor_role(status, item.items, kDLUInt, 32, true);
      const auto row_flags = tensor_role(row_status, item.collections, kDLUInt, 32, true, true);
      const std::array writable{counts.region, flags.region, row_flags.region};
      const std::array borrowed{item.primary.region, item.rows.region, look_counts.region};
      check_spatial_metadata(writable, borrowed);
      publish_count_status(item, row_flags, stream);
      if (!item.item_count) return;
      const EftTensors tensors{runtime_index(item.primary),
                               runtime_index(look_counts),
                               runtime_index(item.rows),
                               runtime_index(counts),
                               runtime_index(flags),
                               item.channels,
                               item.item_count,
                               item.row_capacity};
      const auto grid = blocks(1 + (item.item_count - 1) / threads);
      if (eigenvalues->dtype.bits == 32)
        eft_kernel<float><<<grid, threads, 0, stream>>>(tensors, controls);
      else
        eft_kernel<double><<<grid, threads, 0, stream>>>(tensors, controls);
      cuda_check(cudaGetLastError());
    }

    struct RequirementRole {
      curf_tensor_requirements* record;
      const Shape* shape;
      int code, bits;
    };

    template <class Result, std::size_t N>
    void publish_requirements(Result* result,
                              Result& value,
                              const std::array<RequirementRole, N>& roles,
                              const std::array<const DLTensor*, 3>& inputs,
                              Index* shapes,
                              std::uint64_t capacity) {
      std::size_t rank = 0;
      for (const auto& role : roles)
        if (role.shape) rank += role.shape->size();
      if (!result || (shapes ? capacity < rank : capacity != 0))
        throw std::invalid_argument("Invalid eigensystem requirements destination");
      std::vector<MetadataRegion> borrowed;
      for (const auto* input : inputs) spatial::append_tensor_metadata(borrowed, input);
      const std::array writable{metadata_region_for(std::span(result, 1)),
                                metadata_region_for(std::span(shapes, shapes ? rank : 0))};
      check_spatial_metadata(writable, borrowed);
      for (const auto& role : roles) {
        if (!role.shape) continue;
        *role.record = spatial::compact_requirement(
            *role.shape,
            {static_cast<std::uint8_t>(role.code), static_cast<std::uint8_t>(role.bits), 1});
      }
      for (const auto& role : roles)
        if (shapes && role.shape)
          shapes = std::copy(role.shape->begin(), role.shape->end(), shapes);
      *result = value;
    }
  }  // namespace
}  // namespace curf::detail

using namespace curf::detail;

extern "C" curf_status curf_covariance_eigendecompose(const DLTensor* covariance,
                                                      const DLTensor* valid_rows,
                                                      const DLTensor* eigenvalues,
                                                      const DLTensor* eigenvectors,
                                                      const DLTensor* status,
                                                      const DLTensor* row_count_status,
                                                      cudaStream_t stream,
                                                      curf_error* error) {
  return guard_call("curf_covariance_eigendecompose", error, [&] {
    decompose(covariance, valid_rows, eigenvalues, eigenvectors, status, row_count_status, stream);
  });
}

extern "C" curf_status curf_covariance_eigendecompose_requirements(
    const DLTensor* covariance,
    const DLTensor* valid_rows,
    uint8_t eigenvectors,
    curf_eigensystem_requirements* result,
    int64_t* shapes,
    uint64_t capacity,
    curf_error* error) {
  return guard_call("curf_covariance_eigendecompose_requirements", error, [&] {
    if (eigenvectors > 1) throw std::invalid_argument("Invalid eigenvector output flag");
    const auto item = describe(covariance, valid_rows, true, false);
    const auto values = eigenvalue_shape(item);
    const int bits = covariance->dtype.bits;
    curf_eigensystem_requirements output{};
    if (eigenvectors) output.flags |= CURF_EIGENSYSTEM_HAS_EIGENVECTORS;
    if (valid_rows) output.flags |= CURF_REQUIREMENTS_HAS_VALIDATION_STATUS;
    const std::array roles{RequirementRole{&output.eigenvalues, &values, kDLFloat, bits / 2},
                           RequirementRole{&output.eigenvectors,
                                           eigenvectors ? &item.primary.shape : nullptr,
                                           kDLComplex,
                                           bits},
                           RequirementRole{&output.status, &item.items, kDLUInt, 32},
                           RequirementRole{&output.row_count_status,
                                           valid_rows ? &item.collections : nullptr,
                                           kDLUInt,
                                           32}};
    publish_requirements(result,
                         output,
                         roles,
                         {covariance, valid_rows, nullptr},
                         shapes,
                         capacity);
  });
}

extern "C" curf_status curf_estimate_num_sources_eft(const DLTensor* eigenvalues,
                                                     const DLTensor* valid_look_counts,
                                                     const DLTensor* valid_rows,
                                                     const DLTensor* num_sources,
                                                     const DLTensor* status,
                                                     const DLTensor* row_count_status,
                                                     double pfa,
                                                     int32_t max_sources,
                                                     int32_t min_sources,
                                                     cudaStream_t stream,
                                                     curf_error* error) {
  return guard_call("curf_estimate_num_sources_eft", error, [&] {
    if (!valid_look_counts) throw std::invalid_argument("EFT look-count input is required");
    estimate(eigenvalues,
             valid_look_counts,
             valid_rows,
             num_sources,
             status,
             row_count_status,
             {pfa, max_sources, min_sources, 0},
             stream);
  });
}

extern "C" curf_status curf_estimate_num_sources_eft_uniform(const DLTensor* eigenvalues,
                                                             int64_t valid_look_count,
                                                             const DLTensor* valid_rows,
                                                             const DLTensor* num_sources,
                                                             const DLTensor* status,
                                                             const DLTensor* row_count_status,
                                                             double pfa,
                                                             int32_t max_sources,
                                                             int32_t min_sources,
                                                             cudaStream_t stream,
                                                             curf_error* error) {
  return guard_call("curf_estimate_num_sources_eft_uniform", error, [&] {
    estimate(eigenvalues,
             nullptr,
             valid_rows,
             num_sources,
             status,
             row_count_status,
             {pfa, max_sources, min_sources, valid_look_count},
             stream);
  });
}

extern "C" curf_status curf_estimate_num_sources_eft_requirements(const DLTensor* eigenvalues,
                                                                  const DLTensor* valid_look_counts,
                                                                  int64_t valid_look_count,
                                                                  const DLTensor* valid_rows,
                                                                  double pfa,
                                                                  int32_t max_sources,
                                                                  int32_t min_sources,
                                                                  curf_eft_requirements* result,
                                                                  int64_t* shapes,
                                                                  uint64_t capacity,
                                                                  curf_error* error) {
  return guard_call("curf_estimate_num_sources_eft_requirements", error, [&] {
    check_eft_controls(pfa, max_sources, min_sources, valid_look_counts ? 0 : valid_look_count);
    const auto item = describe(eigenvalues, valid_rows, false, false);
    (void)tensor_role(valid_look_counts, item.items, kDLInt, 64, false);
    curf_eft_requirements output{};
    if (valid_rows) output.flags |= CURF_REQUIREMENTS_HAS_VALIDATION_STATUS;
    const std::array roles{RequirementRole{&output.num_sources, &item.items, kDLInt, 32},
                           RequirementRole{&output.status, &item.items, kDLUInt, 32},
                           RequirementRole{&output.row_count_status,
                                           valid_rows ? &item.collections : nullptr,
                                           kDLUInt,
                                           32}};
    publish_requirements(result,
                         output,
                         roles,
                         {eigenvalues, valid_look_counts, valid_rows},
                         shapes,
                         capacity);
  });
}
