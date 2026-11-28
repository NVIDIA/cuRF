// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "gridless_internal.cuh"

namespace curf::detail::subspace {
  namespace {
    template <class T>
    __device__ bool least_squares(const Eigenvectors<T>& e,
                                  Index item,
                                  Index d,
                                  Index dim,
                                  const Index* map,
                                  Index pairs,
                                  Complex<T>* gram,
                                  Complex<T>* rhs) {
      const Index first = e.channels - d;
      T scale = 0;
      for (Index i = 0; i < d; ++i) {
        for (Index j = 0; j < d; ++j) {
          Complex<T> aa{}, ab{};
          for (Index k = 0; k < pairs; ++k) {
            const auto left = cuda::std::conj(e.at(item, map[k], first + i));
            aa += left * e.at(item, map[k], first + j);
            ab += left * e.at(item, map[pairs + k], first + j);
          }
          gram[i * dim + j] = aa;
          rhs[j * dim + i] = ab;
          if (!finite(aa) || !finite(ab)) return false;
        }
        scale = fmax(scale, cuda::std::abs(gram[i * dim + i]));
      }
      const T tolerance = scale * 32 * cuda::std::numeric_limits<T>::epsilon();
      for (Index i = 0; i < d; ++i) {
        Index pivot = i;
        for (Index j = i + 1; j < d; ++j)
          if (cuda::std::abs(gram[j * dim + i]) > cuda::std::abs(gram[pivot * dim + i])) pivot = j;
        const auto denominator = gram[pivot * dim + i];
        if (!(cuda::std::abs(denominator) > tolerance)) return false;
        for (Index k = 0; k < d; ++k) {
          const auto a = gram[i * dim + k], b = rhs[k * dim + i];
          gram[i * dim + k] = gram[pivot * dim + k];
          rhs[k * dim + i] = rhs[k * dim + pivot];
          gram[pivot * dim + k] = a;
          rhs[k * dim + pivot] = b;
        }
        for (Index k = 0; k < d; ++k) {
          gram[i * dim + k] /= denominator;
          rhs[k * dim + i] /= denominator;
        }
        for (Index j = 0; j < d; ++j) {
          if (j == i) continue;
          const auto factor = gram[j * dim + i];
          for (Index k = 0; k < d; ++k) {
            gram[j * dim + k] -= factor * gram[i * dim + k];
            rhs[k * dim + j] -= factor * rhs[k * dim + i];
          }
        }
      }
      for (Index j = 0; j < d; ++j)
        for (Index i = 0; i < d; ++i)
          if (!finite(rhs[j * dim + i])) return false;
      return true;
    }

    template <class T>
    __global__ void rotation_matrices(const __grid_constant__ Models model,
                                      const __grid_constant__ Eigenvectors<T> e,
                                      RotationGeometry g,
                                      const Index* map,
                                      Index dim,
                                      Complex<T>* solve,
                                      Complex<T>* first,
                                      Complex<T>* second,
                                      Complex<T>* workspace,
                                      Complex<T> weight) {
      for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
           item < model.items;
           item += static_cast<Index>(gridDim.x) * blockDim.x) {
        const Index offset = item * dim * dim;
        const auto d = load<uint32_t>(model.status, item) == 0 ? source_count(model, item) : 0;
        bool usable = d > 0 && d <= dim;
        if (d > dim) store(model.status, item, CURF_SUBSPACE_INVALID_SOURCE_COUNT);
        if (usable) {
          usable = least_squares(e,
                                 item,
                                 d,
                                 dim,
                                 map,
                                 g.first_pairs,
                                 workspace + offset,
                                 first + offset);
          if (usable && g.planar)
            usable = least_squares(e,
                                   item,
                                   d,
                                   dim,
                                   map + 2 * g.first_pairs,
                                   g.second_pairs,
                                   workspace + offset,
                                   second + offset);
          if (!usable) store(model.status, item, CURF_SUBSPACE_NO_SOLUTION);
        }
        for (Index j = 0; j < dim; ++j)
          for (Index i = 0; i < dim; ++i) {
            const auto k = offset + j * dim + i;
            if (usable && j < d && i < d)
              solve[k] = g.planar ? first[k] + weight * second[k] : first[k];
            else
              solve[k] = {};
          }
      }
    }

    template <class T>
    __device__ bool rotation_phase(const Complex<T>* matrix,
                                   const Complex<T>* vector,
                                   Index d,
                                   Index dim,
                                   double& phase,
                                   double& distance) {
      T energy = 0;
      Complex<T> inner{};
      for (Index i = 0; i < d; ++i) {
        Complex<T> image{};
        for (Index j = 0; j < d; ++j) image += matrix[j * dim + i] * vector[j];
        inner += cuda::std::conj(vector[i]) * image;
        energy += cuda::std::norm(vector[i]);
      }
      if (!(energy > T{}) || !finite(inner)) return false;
      const auto lambda = inner / energy;
      const T magnitude = cuda::std::abs(lambda);
      if (!(magnitude > T{}) || !isfinite(magnitude)) return false;
      T residual = 0;
      for (Index i = 0; i < d; ++i) {
        auto difference = -lambda * vector[i];
        for (Index j = 0; j < d; ++j) difference += matrix[j * dim + i] * vector[j];
        residual += cuda::std::norm(difference);
      }
      const T limit = T{64} * sqrt(cuda::std::numeric_limits<T>::epsilon());
      if (!isfinite(residual) ||
          residual > limit * limit * energy * fmax(T{1}, magnitude * magnitude))
        return false;
      phase = atan2(static_cast<double>(lambda.imag()), static_cast<double>(lambda.real()));
      distance = std::abs(1. - static_cast<double>(magnitude));
      return true;
    }

    template <class T>
    __global__ void esprit_results(const __grid_constant__ Models model,
                                   const __grid_constant__ Eigenvectors<T> e,
                                   const __grid_constant__ AngleResult out,
                                   RotationGeometry g,
                                   Index dim,
                                   AngleFrame frame,
                                   const Complex<T>* values,
                                   const Complex<T>* vectors,
                                   const Complex<T>* first,
                                   const Complex<T>* second,
                                   const curf_array_position* positions,
                                   double wave,
                                   bool bartlett,
                                   Candidate* scratch,
                                   const int* info,
                                   Index* resolved_counts,
                                   int* retry_needed,
                                   bool retry) {
      for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
           item < model.items;
           item += static_cast<Index>(gridDim.x) * blockDim.x) {
        auto* candidates = scratch + item * dim;
        Index resolved = 0;
        if (retry && resolved_counts[item] < 0) continue;
        const auto requested =
            retry || load<uint32_t>(model.status, item) == 0 ? source_count(model, item) : 0;
        for (Index j = 0; info[item] == 0 && j < dim && resolved < requested; ++j) {
          const auto value = values[item * dim + j];
          if (!finite(value) ||
              (!g.planar && cuda::std::abs(value) <= cuda::std::numeric_limits<T>::epsilon()))
            continue;
          double a = atan2(static_cast<double>(value.imag()), static_cast<double>(value.real()));
          double b = 0;
          double first_distance = std::abs(1. - static_cast<double>(cuda::std::abs(value)));
          double second_distance = 0;
          if (g.planar) {
            const auto* eigenvector = vectors + (item * dim + j) * dim;
            if (!rotation_phase(first + item * dim * dim,
                                eigenvector,
                                requested,
                                dim,
                                a,
                                first_distance) ||
                !rotation_phase(second + item * dim * dim,
                                eigenvector,
                                requested,
                                dim,
                                b,
                                second_distance))
              continue;
          }
          curf_direction d{};
          if (!projected_direction<T>(g, a / g.first_period, g.planar ? b / g.second_period : 0, d))
            continue;
          bool duplicate = false;
          const double tolerance = 32 * cuda::std::numeric_limits<T>::epsilon();
          for (Index k = 0; k < resolved; ++k) {
            const auto previous = candidates[k].direction;
            const curf_direction delta{d.x - previous.x, d.y - previous.y, d.z - previous.z};
            duplicate |= direction_dot(delta, delta) <= tolerance * tolerance;
          }
          if (duplicate) continue;
          const double score =
              bartlett ? subspace_power(e, item, 0, e.channels, positions, wave, d, true)
                       : -(first_distance + second_distance);
          if (isfinite(score)) candidates[resolved++] = {d, score};
        }
        if (retry && resolved <= resolved_counts[item]) continue;
        if (resolved_counts) resolved_counts[item] = requested > resolved ? resolved : Index{-1};
        if (!retry && retry_needed && requested > resolved) atomicExch(retry_needed, 1);
        if (retry) store(model.status, item, CURF_SUBSPACE_SUCCESS);
        publish_candidates<T>(model, out, frame, candidates, item, resolved, requested);
      }
    }

    template <class T>
    __global__ void alternate_rotation(const __grid_constant__ Models model,
                                       Index dim,
                                       const Complex<T>* first,
                                       const Complex<T>* second,
                                       const Index* resolved,
                                       Complex<T>* matrix) {
      for (Index index = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
           index < model.items * dim * dim;
           index += static_cast<Index>(gridDim.x) * blockDim.x) {
        const auto item = index / (dim * dim);
        // The first pass marks only unresolved active models as eligible for retry.
        const Index requested = resolved[item] >= 0 ? source_count(model, item) : 0;
        matrix[index] =
            index % dim < requested && index / dim % dim < requested
                ? first[index] +
                      Complex<T>{static_cast<T>(-.707), static_cast<T>(.618)} * second[index]
                : Complex<T>{};
      }
    }

  }  // namespace

  template <class T>
  void submit_esprit(const GridlessLaunch<T>& launch) {
    const auto& [model,
                 e,
                 g,
                 frame,
                 output,
                 max_sources,
                 map,
                 physical,
                 wave,
                 bartlett,
                 memory_pool,
                 stream] = launch;
    const auto items = model.items;
    const Index dim = !model.counts.data && model.scalar > 0 ? model.scalar : max_sources;
    const auto matrix_bytes = bytes({items, dim, dim}, sizeof(Complex<T>));
    AsyncMemory matrix(matrix_bytes, memory_pool, stream), first(matrix_bytes, memory_pool, stream);
    AsyncMemory gram(matrix_bytes, memory_pool, stream);
    AsyncMemory eigenvalues(bytes({items, dim}, sizeof(Complex<T>)), memory_pool, stream);
    AsyncMemory info(bytes({items}, sizeof(int)), memory_pool, stream);
    std::optional<AsyncMemory> second, eigenvectors;
    if (g.planar) {
      second.emplace(matrix_bytes, memory_pool, stream);
      eigenvectors.emplace(matrix_bytes, memory_pool, stream);
    }
    auto* solver = static_cast<Complex<T>*>(matrix.data);
    auto* psi_first = static_cast<Complex<T>*>(first.data);
    auto* psi_second = second ? static_cast<Complex<T>*>(second->data) : nullptr;
    auto* values = static_cast<Complex<T>*>(eigenvalues.data);
    auto* vectors = eigenvectors ? static_cast<Complex<T>*>(eigenvectors->data) : nullptr;
    auto* code = static_cast<int*>(info.data);
    rotation_matrices<T><<<blocks(items), threads, 0, stream>>>(
        model,
        e,
        g,
        map,
        dim,
        solver,
        psi_first,
        psi_second,
        static_cast<Complex<T>*>(gram.data),
        Complex<T>{static_cast<T>(.618), static_cast<T>(.707)});
    cuda_check(cudaGetLastError());
    AsyncMemory candidates(bytes({items, dim}, sizeof(Candidate)), memory_pool, stream);
    std::optional<AsyncMemory> resolved, retry_flag;
    if (g.planar && dim > 1) {
      resolved.emplace(bytes({items}, sizeof(Index)), memory_pool, stream);
      retry_flag.emplace(sizeof(int), memory_pool, stream);
      cuda_check(cudaMemsetAsync(retry_flag->data, 0, sizeof(int), stream));
    }
    auto* retry_needed = retry_flag ? static_cast<int*>(retry_flag->data) : nullptr;
    auto* resolved_counts = resolved ? static_cast<Index*>(resolved->data) : nullptr;
    const auto solve = [&](bool retry) {
      solve_general(dim, items, solver, values, vectors, code, memory_pool, stream);
      esprit_results<T>
          <<<blocks(items), threads, 0, stream>>>(model,
                                                  e,
                                                  output,
                                                  g,
                                                  dim,
                                                  frame,
                                                  values,
                                                  vectors,
                                                  psi_first,
                                                  psi_second,
                                                  physical,
                                                  wave,
                                                  bartlett,
                                                  static_cast<Candidate*>(candidates.data),
                                                  code,
                                                  resolved_counts,
                                                  retry_needed,
                                                  retry);
      cuda_check(cudaGetLastError());
    };
    solve(false);
    if (resolved) {
      int retry = 0;
      try {
        cuda_check(
            cudaMemcpyAsync(&retry, retry_needed, sizeof(retry), cudaMemcpyDeviceToHost, stream));
        cuda_check(cudaStreamSynchronize(stream));
      } catch (...) {
        static_cast<void>(cudaStreamSynchronize(stream));
        throw;
      }
      if (retry) {
        alternate_rotation<T><<<blocks(items * dim * dim), threads, 0, stream>>>(model,
                                                                                 dim,
                                                                                 psi_first,
                                                                                 psi_second,
                                                                                 resolved_counts,
                                                                                 solver);
        cuda_check(cudaGetLastError());
        solve(true);
      }
      retry_flag->release();
      resolved->release();
    }
    candidates.release();
    if (second) second->release();
    if (eigenvectors) eigenvectors->release();
    matrix.release();
    first.release();
    gram.release();
    eigenvalues.release();
    info.release();
  }
}  // namespace curf::detail::subspace

using namespace curf::detail;
using namespace curf::detail::subspace;

extern "C" curf_status curf_estimate_esprit_from_eigendecomposition(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    curf_array_view array,
    curf_direction reference,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    const DLTensor* angles,
    const DLTensor* written_count,
    const DLTensor* overflow,
    const DLTensor* status,
    const DLTensor* row_count_status,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_from_eigendecomposition", error, [&] {
    execute_gridless<false>(Source::eigenpairs,
                            eigenvalues,
                            eigenvectors,
                            nullptr,
                            array,
                            reference,
                            {},
                            {},
                            {},
                            {},
                            false,
                            valid_rows,
                            num_sources,
                            source_counts,
                            angles,
                            written_count,
                            overflow,
                            status,
                            row_count_status,
                            ordering,
                            partial_results,
                            convention,
                            stream);
  });
}

extern "C" curf_status curf_estimate_esprit_from_covariance(const DLTensor* covariance,
                                                            curf_array_view array,
                                                            curf_direction reference,
                                                            const DLTensor* valid_rows,
                                                            int32_t num_sources,
                                                            const DLTensor* source_counts,
                                                            const DLTensor* angles,
                                                            const DLTensor* written_count,
                                                            const DLTensor* overflow,
                                                            const DLTensor* status,
                                                            const DLTensor* row_count_status,
                                                            uint8_t ordering,
                                                            uint8_t partial_results,
                                                            curf_angle_convention convention,
                                                            cudaStream_t stream,
                                                            curf_error* error) {
  return guard_call("curf_estimate_esprit_from_covariance", error, [&] {
    execute_gridless<false>(Source::covariance,
                            covariance,
                            nullptr,
                            nullptr,
                            array,
                            reference,
                            {},
                            {},
                            {},
                            {},
                            false,
                            valid_rows,
                            num_sources,
                            source_counts,
                            angles,
                            written_count,
                            overflow,
                            status,
                            row_count_status,
                            ordering,
                            partial_results,
                            convention,
                            stream);
  });
}

extern "C" curf_status curf_estimate_esprit_from_snapshots(const DLTensor* snapshots,
                                                           const DLTensor* look_mask,
                                                           curf_array_view array,
                                                           curf_direction reference,
                                                           const DLTensor* valid_rows,
                                                           int32_t num_sources,
                                                           const DLTensor* source_counts,
                                                           const DLTensor* angles,
                                                           const DLTensor* written_count,
                                                           const DLTensor* overflow,
                                                           const DLTensor* status,
                                                           const DLTensor* row_count_status,
                                                           uint8_t ordering,
                                                           uint8_t partial_results,
                                                           curf_angle_convention convention,
                                                           cudaStream_t stream,
                                                           curf_error* error) {
  return guard_call("curf_estimate_esprit_from_snapshots", error, [&] {
    execute_gridless<false>(Source::snapshots,
                            snapshots,
                            nullptr,
                            look_mask,
                            array,
                            reference,
                            {},
                            {},
                            {},
                            {},
                            false,
                            valid_rows,
                            num_sources,
                            source_counts,
                            angles,
                            written_count,
                            overflow,
                            status,
                            row_count_status,
                            ordering,
                            partial_results,
                            convention,
                            stream);
  });
}

extern "C" curf_status curf_estimate_esprit_explicit_from_eigendecomposition(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    const DLTensor* angles,
    const DLTensor* written_count,
    const DLTensor* overflow,
    const DLTensor* status,
    const DLTensor* row_count_status,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_explicit_from_eigendecomposition", error, [&] {
    execute_gridless<false>(Source::eigenpairs,
                            eigenvalues,
                            eigenvectors,
                            nullptr,
                            array,
                            reference,
                            span_checked(reference_indices, reference_indices_count),
                            span_checked(shifted_indices, shifted_indices_count),
                            {},
                            {},
                            true,
                            valid_rows,
                            num_sources,
                            source_counts,
                            angles,
                            written_count,
                            overflow,
                            status,
                            row_count_status,
                            ordering,
                            partial_results,
                            convention,
                            stream);
  });
}

extern "C" curf_status curf_estimate_esprit_explicit_from_covariance(
    const DLTensor* covariance,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    const DLTensor* angles,
    const DLTensor* written_count,
    const DLTensor* overflow,
    const DLTensor* status,
    const DLTensor* row_count_status,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_explicit_from_covariance", error, [&] {
    execute_gridless<false>(Source::covariance,
                            covariance,
                            nullptr,
                            nullptr,
                            array,
                            reference,
                            span_checked(reference_indices, reference_indices_count),
                            span_checked(shifted_indices, shifted_indices_count),
                            {},
                            {},
                            true,
                            valid_rows,
                            num_sources,
                            source_counts,
                            angles,
                            written_count,
                            overflow,
                            status,
                            row_count_status,
                            ordering,
                            partial_results,
                            convention,
                            stream);
  });
}

extern "C" curf_status curf_estimate_esprit_explicit_from_snapshots(
    const DLTensor* snapshots,
    const DLTensor* look_mask,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    const DLTensor* angles,
    const DLTensor* written_count,
    const DLTensor* overflow,
    const DLTensor* status,
    const DLTensor* row_count_status,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_explicit_from_snapshots", error, [&] {
    execute_gridless<false>(Source::snapshots,
                            snapshots,
                            nullptr,
                            look_mask,
                            array,
                            reference,
                            span_checked(reference_indices, reference_indices_count),
                            span_checked(shifted_indices, shifted_indices_count),
                            {},
                            {},
                            true,
                            valid_rows,
                            num_sources,
                            source_counts,
                            angles,
                            written_count,
                            overflow,
                            status,
                            row_count_status,
                            ordering,
                            partial_results,
                            convention,
                            stream);
  });
}

extern "C" curf_status curf_estimate_esprit_dual_explicit_from_eigendecomposition(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const int64_t* second_reference_indices,
    uint64_t second_reference_indices_count,
    const int64_t* second_shifted_indices,
    uint64_t second_shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    const DLTensor* angles,
    const DLTensor* written_count,
    const DLTensor* overflow,
    const DLTensor* status,
    const DLTensor* row_count_status,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_dual_explicit_from_eigendecomposition", error, [&] {
    if (!second_reference_indices_count || !second_shifted_indices_count)
      throw std::invalid_argument("Both dual ESPRIT correspondences are required");
    execute_gridless<false>(Source::eigenpairs,
                            eigenvalues,
                            eigenvectors,
                            nullptr,
                            array,
                            reference,
                            span_checked(reference_indices, reference_indices_count),
                            span_checked(shifted_indices, shifted_indices_count),
                            span_checked(second_reference_indices, second_reference_indices_count),
                            span_checked(second_shifted_indices, second_shifted_indices_count),
                            true,
                            valid_rows,
                            num_sources,
                            source_counts,
                            angles,
                            written_count,
                            overflow,
                            status,
                            row_count_status,
                            ordering,
                            partial_results,
                            convention,
                            stream);
  });
}

extern "C" curf_status curf_estimate_esprit_dual_explicit_from_covariance(
    const DLTensor* covariance,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const int64_t* second_reference_indices,
    uint64_t second_reference_indices_count,
    const int64_t* second_shifted_indices,
    uint64_t second_shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    const DLTensor* angles,
    const DLTensor* written_count,
    const DLTensor* overflow,
    const DLTensor* status,
    const DLTensor* row_count_status,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_dual_explicit_from_covariance", error, [&] {
    if (!second_reference_indices_count || !second_shifted_indices_count)
      throw std::invalid_argument("Both dual ESPRIT correspondences are required");
    execute_gridless<false>(Source::covariance,
                            covariance,
                            nullptr,
                            nullptr,
                            array,
                            reference,
                            span_checked(reference_indices, reference_indices_count),
                            span_checked(shifted_indices, shifted_indices_count),
                            span_checked(second_reference_indices, second_reference_indices_count),
                            span_checked(second_shifted_indices, second_shifted_indices_count),
                            true,
                            valid_rows,
                            num_sources,
                            source_counts,
                            angles,
                            written_count,
                            overflow,
                            status,
                            row_count_status,
                            ordering,
                            partial_results,
                            convention,
                            stream);
  });
}

extern "C" curf_status curf_estimate_esprit_dual_explicit_from_snapshots(
    const DLTensor* snapshots,
    const DLTensor* look_mask,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const int64_t* second_reference_indices,
    uint64_t second_reference_indices_count,
    const int64_t* second_shifted_indices,
    uint64_t second_shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    const DLTensor* angles,
    const DLTensor* written_count,
    const DLTensor* overflow,
    const DLTensor* status,
    const DLTensor* row_count_status,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    cudaStream_t stream,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_dual_explicit_from_snapshots", error, [&] {
    if (!second_reference_indices_count || !second_shifted_indices_count)
      throw std::invalid_argument("Both dual ESPRIT correspondences are required");
    execute_gridless<false>(Source::snapshots,
                            snapshots,
                            nullptr,
                            look_mask,
                            array,
                            reference,
                            span_checked(reference_indices, reference_indices_count),
                            span_checked(shifted_indices, shifted_indices_count),
                            span_checked(second_reference_indices, second_reference_indices_count),
                            span_checked(second_shifted_indices, second_shifted_indices_count),
                            true,
                            valid_rows,
                            num_sources,
                            source_counts,
                            angles,
                            written_count,
                            overflow,
                            status,
                            row_count_status,
                            ordering,
                            partial_results,
                            convention,
                            stream);
  });
}

extern "C" curf_status curf_estimate_esprit_from_eigendecomposition_requirements(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    curf_array_view array,
    curf_direction reference,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_from_eigendecomposition_requirements", error, [&] {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    (void)angle_frame(convention);
    const auto g = geometry(array, reference, false, {}, {}, {}, {}, false);
    const auto in = describe(Source::eigenpairs,
                             eigenvalues,
                             eigenvectors,
                             nullptr,
                             valid_rows,
                             num_sources,
                             source_counts,
                             false);
    validate_gridless_model(g.rotation, array, in, false, num_sources, source_counts);
    angle_requirements(in.batch,
                       in.bits,
                       valid_rows != nullptr,
                       {eigenvalues, eigenvectors, valid_rows, source_counts},
                       angle_capacity,
                       result,
                       shapes,
                       shape_capacity);
  });
}

extern "C" curf_status curf_estimate_esprit_from_covariance_requirements(
    const DLTensor* covariance,
    curf_array_view array,
    curf_direction reference,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_from_covariance_requirements", error, [&] {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    (void)angle_frame(convention);
    const auto g = geometry(array, reference, false, {}, {}, {}, {}, false);
    const auto in = describe(Source::covariance,
                             covariance,
                             nullptr,
                             nullptr,
                             valid_rows,
                             num_sources,
                             source_counts,
                             false);
    validate_gridless_model(g.rotation, array, in, false, num_sources, source_counts);
    angle_requirements(in.batch,
                       in.bits,
                       valid_rows != nullptr,
                       {covariance, valid_rows, source_counts},
                       angle_capacity,
                       result,
                       shapes,
                       shape_capacity);
  });
}

extern "C" curf_status curf_estimate_esprit_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* look_mask,
    curf_array_view array,
    curf_direction reference,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_from_snapshots_requirements", error, [&] {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    (void)angle_frame(convention);
    const auto g = geometry(array, reference, false, {}, {}, {}, {}, false);
    const auto in = describe(Source::snapshots,
                             snapshots,
                             nullptr,
                             look_mask,
                             valid_rows,
                             num_sources,
                             source_counts,
                             false);
    validate_gridless_model(g.rotation, array, in, false, num_sources, source_counts);
    angle_requirements(in.batch,
                       in.bits,
                       valid_rows != nullptr,
                       {snapshots, look_mask, valid_rows, source_counts},
                       angle_capacity,
                       result,
                       shapes,
                       shape_capacity);
  });
}

extern "C" curf_status curf_estimate_esprit_explicit_from_eigendecomposition_requirements(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call(
      "curf_estimate_esprit_explicit_from_eigendecomposition_requirements",
      error,
      [&] {
        if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
            partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
          throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
        (void)angle_frame(convention);
        const auto g = geometry(array,
                                reference,
                                false,
                                span_checked(reference_indices, reference_indices_count),
                                span_checked(shifted_indices, shifted_indices_count),
                                {},
                                {},
                                true);
        const auto in = describe(Source::eigenpairs,
                                 eigenvalues,
                                 eigenvectors,
                                 nullptr,
                                 valid_rows,
                                 num_sources,
                                 source_counts,
                                 false);
        validate_gridless_model(g.rotation, array, in, false, num_sources, source_counts);
        angle_requirements(in.batch,
                           in.bits,
                           valid_rows != nullptr,
                           {eigenvalues, eigenvectors, valid_rows, source_counts},
                           angle_capacity,
                           result,
                           shapes,
                           shape_capacity);
      });
}

extern "C" curf_status curf_estimate_esprit_explicit_from_covariance_requirements(
    const DLTensor* covariance,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_explicit_from_covariance_requirements", error, [&] {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    (void)angle_frame(convention);
    const auto g = geometry(array,
                            reference,
                            false,
                            span_checked(reference_indices, reference_indices_count),
                            span_checked(shifted_indices, shifted_indices_count),
                            {},
                            {},
                            true);
    const auto in = describe(Source::covariance,
                             covariance,
                             nullptr,
                             nullptr,
                             valid_rows,
                             num_sources,
                             source_counts,
                             false);
    validate_gridless_model(g.rotation, array, in, false, num_sources, source_counts);
    angle_requirements(in.batch,
                       in.bits,
                       valid_rows != nullptr,
                       {covariance, valid_rows, source_counts},
                       angle_capacity,
                       result,
                       shapes,
                       shape_capacity);
  });
}

extern "C" curf_status curf_estimate_esprit_explicit_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* look_mask,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_explicit_from_snapshots_requirements", error, [&] {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    (void)angle_frame(convention);
    const auto g = geometry(array,
                            reference,
                            false,
                            span_checked(reference_indices, reference_indices_count),
                            span_checked(shifted_indices, shifted_indices_count),
                            {},
                            {},
                            true);
    const auto in = describe(Source::snapshots,
                             snapshots,
                             nullptr,
                             look_mask,
                             valid_rows,
                             num_sources,
                             source_counts,
                             false);
    validate_gridless_model(g.rotation, array, in, false, num_sources, source_counts);
    angle_requirements(in.batch,
                       in.bits,
                       valid_rows != nullptr,
                       {snapshots, look_mask, valid_rows, source_counts},
                       angle_capacity,
                       result,
                       shapes,
                       shape_capacity);
  });
}

extern "C" curf_status curf_estimate_esprit_dual_explicit_from_eigendecomposition_requirements(
    const DLTensor* eigenvalues,
    const DLTensor* eigenvectors,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const int64_t* second_reference_indices,
    uint64_t second_reference_indices_count,
    const int64_t* second_shifted_indices,
    uint64_t second_shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call(
      "curf_estimate_esprit_dual_explicit_from_eigendecomposition_requirements",
      error,
      [&] {
        if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
            partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
          throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
        (void)angle_frame(convention);
        if (!second_reference_indices_count || !second_shifted_indices_count)
          throw std::invalid_argument("Dual ESPRIT requires a second correspondence");
        const auto g =
            geometry(array,
                     reference,
                     false,
                     span_checked(reference_indices, reference_indices_count),
                     span_checked(shifted_indices, shifted_indices_count),
                     span_checked(second_reference_indices, second_reference_indices_count),
                     span_checked(second_shifted_indices, second_shifted_indices_count),
                     true);
        const auto in = describe(Source::eigenpairs,
                                 eigenvalues,
                                 eigenvectors,
                                 nullptr,
                                 valid_rows,
                                 num_sources,
                                 source_counts,
                                 false);
        validate_gridless_model(g.rotation, array, in, false, num_sources, source_counts);
        angle_requirements(in.batch,
                           in.bits,
                           valid_rows != nullptr,
                           {eigenvalues, eigenvectors, valid_rows, source_counts},
                           angle_capacity,
                           result,
                           shapes,
                           shape_capacity);
      });
}

extern "C" curf_status curf_estimate_esprit_dual_explicit_from_covariance_requirements(
    const DLTensor* covariance,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const int64_t* second_reference_indices,
    uint64_t second_reference_indices_count,
    const int64_t* second_shifted_indices,
    uint64_t second_shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_dual_explicit_from_covariance_requirements", error, [&] {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    (void)angle_frame(convention);
    if (!second_reference_indices_count || !second_shifted_indices_count)
      throw std::invalid_argument("Dual ESPRIT requires a second correspondence");
    const auto g = geometry(array,
                            reference,
                            false,
                            span_checked(reference_indices, reference_indices_count),
                            span_checked(shifted_indices, shifted_indices_count),
                            span_checked(second_reference_indices, second_reference_indices_count),
                            span_checked(second_shifted_indices, second_shifted_indices_count),
                            true);
    const auto in = describe(Source::covariance,
                             covariance,
                             nullptr,
                             nullptr,
                             valid_rows,
                             num_sources,
                             source_counts,
                             false);
    validate_gridless_model(g.rotation, array, in, false, num_sources, source_counts);
    angle_requirements(in.batch,
                       in.bits,
                       valid_rows != nullptr,
                       {covariance, valid_rows, source_counts},
                       angle_capacity,
                       result,
                       shapes,
                       shape_capacity);
  });
}

extern "C" curf_status curf_estimate_esprit_dual_explicit_from_snapshots_requirements(
    const DLTensor* snapshots,
    const DLTensor* look_mask,
    curf_array_view array,
    curf_direction reference,
    const int64_t* reference_indices,
    uint64_t reference_indices_count,
    const int64_t* shifted_indices,
    uint64_t shifted_indices_count,
    const int64_t* second_reference_indices,
    uint64_t second_reference_indices_count,
    const int64_t* second_shifted_indices,
    uint64_t second_shifted_indices_count,
    const DLTensor* valid_rows,
    int32_t num_sources,
    const DLTensor* source_counts,
    uint8_t ordering,
    uint8_t partial_results,
    curf_angle_convention convention,
    int64_t angle_capacity,
    curf_angle_selection_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_estimate_esprit_dual_explicit_from_snapshots_requirements", error, [&] {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    (void)angle_frame(convention);
    if (!second_reference_indices_count || !second_shifted_indices_count)
      throw std::invalid_argument("Dual ESPRIT requires a second correspondence");
    const auto g = geometry(array,
                            reference,
                            false,
                            span_checked(reference_indices, reference_indices_count),
                            span_checked(shifted_indices, shifted_indices_count),
                            span_checked(second_reference_indices, second_reference_indices_count),
                            span_checked(second_shifted_indices, second_shifted_indices_count),
                            true);
    const auto in = describe(Source::snapshots,
                             snapshots,
                             nullptr,
                             look_mask,
                             valid_rows,
                             num_sources,
                             source_counts,
                             false);
    validate_gridless_model(g.rotation, array, in, false, num_sources, source_counts);
    angle_requirements(in.batch,
                       in.bits,
                       valid_rows != nullptr,
                       {snapshots, look_mask, valid_rows, source_counts},
                       angle_capacity,
                       result,
                       shapes,
                       shape_capacity);
  });
}
