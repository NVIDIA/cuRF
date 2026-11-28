// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "gridless_internal.cuh"

namespace curf::detail::subspace {
  namespace {
    template <class T>
    __global__ void marginal_covariance(const __grid_constant__ Models model,
                                        const __grid_constant__ Eigenvectors<T> e,
                                        const __grid_constant__ RuntimeIndex covariance,
                                        const Index* channel_map,
                                        Index first,
                                        Index second,
                                        bool second_axis,
                                        Complex<T>* out) {
      const Index width = second_axis ? second : first, other = second_axis ? first : second;
      for (Index index = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
           index < model.items * width * width;
           index += static_cast<Index>(gridDim.x) * blockDim.x) {
        const auto item = index / (width * width), r = index % width, c = index / width % width;
        const auto d = load<uint32_t>(model.status, item) == 0 ? source_count(model, item) : 0;
        Complex<T> sum{};
        if (d > 0 && d < width) {
          for (Index k = 0; k < other; ++k) {
            const Index a = channel_map[second_axis ? r * first + k : k * first + r];
            const Index b = channel_map[second_axis ? c * first + k : k * first + c];
            if (covariance.data) {
              // Use the same Hermitian symmetrization as the full eigensolver.
              const auto ab =
                  load<Complex<T>>(covariance, (item * e.channels + a) * e.channels + b);
              const auto ba =
                  load<Complex<T>>(covariance, (item * e.channels + b) * e.channels + a);
              sum += (ab + cuda::std::conj(ba)) * T{0.5};
            } else {
              for (Index j = 0; j < e.channels; ++j)
                sum += e.at(item, a, j) * cuda::std::conj(e.at(item, b, j)) * e.value(item, j);
            }
          }
          sum /= static_cast<T>(other);
          if (r == c) sum.imag(T{});
        } else {
          sum = {r == c ? T{1} : T{}, T{}};
        }
        out[index] = sum;
      }
    }

    template <class T>
    __global__ void root_companion(const __grid_constant__ Models model,
                                   const __grid_constant__ Eigenvectors<T> e,
                                   const Index* map,
                                   Complex<T>* polynomial,
                                   Complex<T>* matrix,
                                   Index degree) {
      const auto c = e.channels;
      for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
           item < model.items;
           item += static_cast<Index>(gridDim.x) * blockDim.x) {
        auto* coefficients = polynomial + item * (degree + 1);
        auto* companion = matrix + item * degree * degree;
        const auto d = load<uint32_t>(model.status, item) == 0 ? source_count(model, item) : 0;
        Index order = 0;
        if (d > 0 && d < c) {
          coefficients[c - 1] = {static_cast<T>(c - d), T{}};
          bool usable = true;
          for (Index k = 1; k < c; ++k) {
            Complex<T> sum{};
            for (Index j = 0; j < c - k; ++j) {
              const auto left = map ? map[j] : j, right = map ? map[j + k] : j + k;
              for (Index n = 0; n < c - d; ++n)
                sum += e.at(item, left, n) * cuda::std::conj(e.at(item, right, n));
            }
            usable &= finite(sum);
            if (cuda::std::abs(sum) >
                T{32} * cuda::std::numeric_limits<T>::epsilon() * static_cast<T>(c - d))
              order = k;
            coefficients[c - 1 + k] = sum;
            coefficients[c - 1 - k] = cuda::std::conj(sum);
          }
          if (!usable) order = 0;
          if (!order) store(model.status, item, CURF_SUBSPACE_NO_SOLUTION);
        }
        for (Index j = 0; j < degree; ++j) {
          for (Index r = 0; r < degree; ++r) {
            Complex<T> value{};
            if (r < 2 * order && j == 2 * order - 1)
              value = -coefficients[c - 1 - order + r] / coefficients[c - 1 + order];
            else if (r == j + 1 && r < 2 * order)
              value = {T{1}, T{}};
            companion[j * degree + r] = value;
          }
        }
      }
    }

    struct AxisRoot {
      double cosine, distance;
    };

    template <class T>
    __global__ void root_candidates(const __grid_constant__ Models model,
                                    const Complex<T>* roots,
                                    const int* info,
                                    Index degree,
                                    double period,
                                    AxisRoot* result) {
      const double tolerance = 8 * sqrt(cuda::std::numeric_limits<T>::epsilon());
      for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
           item < model.items;
           item += static_cast<Index>(gridDim.x) * blockDim.x) {
        auto* candidates = result + item * degree;
        for (Index k = 0; k < degree; ++k) candidates[k] = {0, INFINITY};
        if (load<uint32_t>(model.status, item) || !source_count(model, item)) continue;
        if (info[item] != 0) {
          store(model.status, item, CURF_SUBSPACE_NO_SOLUTION);
          continue;
        }
        const auto requested = source_count(model, item);
        for (Index selected = 0; selected < requested; ++selected) {
          AxisRoot best{0, INFINITY};
          for (Index j = 0; j < degree; ++j) {
            const auto z = roots[item * degree + j];
            const double radius = cuda::std::abs(z);
            if (!(radius > tolerance) || radius > 1 + tolerance) continue;
            const double distance = std::abs(1 - radius);
            if (!(distance < best.distance)) continue;
            const double u =
                atan2(static_cast<double>(z.imag()), static_cast<double>(z.real())) / period;
            if (std::abs(u) > 1 + tolerance) continue;
            bool duplicate = false;
            for (Index k = 0; k < selected; ++k)
              duplicate |= std::abs(remainder((candidates[k].cosine - u) * period,
                                              6.2831853071795864769)) < tolerance;
            if (!duplicate) best = {fmax(-1., fmin(1., u)), distance};
          }
          if (!isfinite(best.distance)) break;
          candidates[selected] = best;
        }
      }
    }

    template <class T>
    void axis_roots(const Models& model,
                    const Eigenvectors<T>& e,
                    const Index* map,
                    Index degree,
                    double period,
                    AxisRoot* result,
                    cudaMemPool_t memory_pool,
                    cudaStream_t stream) {
      const auto items = model.items;
      AsyncMemory polynomial(bytes({items, degree + 1}, sizeof(Complex<T>)), memory_pool, stream);
      AsyncMemory matrix(bytes({items, degree, degree}, sizeof(Complex<T>)), memory_pool, stream);
      AsyncMemory roots(bytes({items, degree}, sizeof(Complex<T>)), memory_pool, stream);
      AsyncMemory info(bytes({items}, sizeof(int)), memory_pool, stream);
      auto* poly = static_cast<Complex<T>*>(polynomial.data);
      auto* packed = static_cast<Complex<T>*>(matrix.data);
      auto* root = static_cast<Complex<T>*>(roots.data);
      auto* code = static_cast<int*>(info.data);
      root_companion<T><<<blocks(items), threads, 0, stream>>>(model, e, map, poly, packed, degree);
      cuda_check(cudaGetLastError());
      solve_general<T>(degree, items, packed, root, nullptr, code, memory_pool, stream);
      root_candidates<T>
          <<<blocks(items), threads, 0, stream>>>(model, root, code, degree, period, result);
      cuda_check(cudaGetLastError());
      polynomial.release();
      matrix.release();
      roots.release();
      info.release();
    }

    template <class T>
    __global__ void paired_roots(const __grid_constant__ Models model,
                                 const __grid_constant__ Eigenvectors<T> e,
                                 const __grid_constant__ AngleResult out,
                                 RotationGeometry g,
                                 AngleFrame frame,
                                 AxisRoot* first,
                                 AxisRoot* second,
                                 Index da,
                                 Index db,
                                 const curf_array_position* positions,
                                 double wave,
                                 bool bartlett,
                                 Candidate* scratch) {
      const Index per_item = g.planar ? (da < db ? da : db) : da;
      for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
           item < model.items;
           item += static_cast<Index>(gridDim.x) * blockDim.x) {
        const auto requested =
            load<uint32_t>(model.status, item) == 0 ? source_count(model, item) : 0;
        auto* a = first + item * da;
        auto* b = second ? second + item * db : nullptr;
        auto* candidates = scratch + item * per_item;
        Index resolved = 0;
        for (Index step = 0; step < requested; ++step) {
          curf_direction best{};
          Index first_index = -1, second_index = 0;
          double lowest = INFINITY;
          for (Index i = 0; i < requested; ++i) {
            if (!isfinite(a[i].distance)) continue;
            for (Index j = 0; j < (b ? requested : 1); ++j) {
              if (b && !isfinite(b[j].distance)) continue;
              curf_direction d{};
              if (!projected_direction<T>(g, a[i].cosine, b ? b[j].cosine : 0, d)) continue;
              const double score =
                  b ? subspace_power(e, item, 0, e.channels - requested, positions, wave, d, false)
                    : a[i].distance;
              if (score < lowest) {
                best = d;
                first_index = i;
                second_index = j;
                lowest = score;
              }
            }
          }
          if (first_index < 0) break;
          a[first_index].distance = INFINITY;
          if (b) b[second_index].distance = INFINITY;
          const double score =
              bartlett ? subspace_power(e, item, 0, e.channels, positions, wave, best, true)
                       : -static_cast<double>(step);
          if (isfinite(score)) candidates[resolved++] = {best, score};
        }
        publish_candidates<T>(model, out, frame, candidates, item, resolved, requested);
      }
    }

  }  // namespace

  template <class T>
  void submit_root(const GridlessLaunch<T>& launch, RuntimeIndex covariance) {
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
    const Index da = 2 * (g.first_extent - 1), db = g.planar ? 2 * (g.second_extent - 1) : 0;
    AsyncMemory a(bytes({items, da}, sizeof(AxisRoot)), memory_pool, stream);
    auto* ar = static_cast<AxisRoot*>(a.data);
    std::optional<AsyncMemory> b;
    if (g.planar) {
      b.emplace(bytes({items, db}, sizeof(AxisRoot)), memory_pool, stream);
      for (const bool second : {false, true}) {
        const auto width = second ? g.second_extent : g.first_extent;
        AsyncMemory matrix(bytes({items, width, width}, sizeof(Complex<T>)), memory_pool, stream);
        AsyncMemory basis(bytes({items, width, width}, sizeof(Complex<T>)), memory_pool, stream);
        AsyncMemory values(bytes({items, width}, sizeof(T)), memory_pool, stream);
        AsyncMemory info(bytes({items}, sizeof(uint32_t)), memory_pool, stream);
        auto* packed = static_cast<Complex<T>*>(matrix.data);
        auto* vectors = static_cast<Complex<T>*>(basis.data);
        auto* lambda = static_cast<T*>(values.data);
        auto* code = static_cast<uint32_t*>(info.data);
        marginal_covariance<T>
            <<<blocks(items * width * width), threads, 0, stream>>>(model,
                                                                    e,
                                                                    covariance,
                                                                    map,
                                                                    g.first_extent,
                                                                    g.second_extent,
                                                                    second,
                                                                    packed);
        cuda_check(cudaGetLastError());
        solve_hermitian(width, items, packed, vectors, lambda, code, stream);
        eigensystem_outcomes<<<blocks(items), threads, 0, stream>>>(model, code);
        cuda_check(cudaGetLastError());
        const Eigenvectors<T> reduced{{}, {}, vectors, lambda, width};
        require_gap<T><<<blocks(items), threads, 0, stream>>>(model, reduced);
        cuda_check(cudaGetLastError());
        axis_roots(model,
                   reduced,
                   nullptr,
                   second ? db : da,
                   second ? g.second_period : g.first_period,
                   second ? static_cast<AxisRoot*>(b->data) : ar,
                   memory_pool,
                   stream);
        matrix.release();
        basis.release();
        values.release();
        info.release();
      }
    } else {
      axis_roots(model, e, map, da, g.first_period, ar, memory_pool, stream);
    }
    AsyncMemory candidates(bytes({items, g.planar ? std::min(da, db) : da}, sizeof(Candidate)),
                           memory_pool,
                           stream);
    paired_roots<T>
        <<<blocks(items), threads, 0, stream>>>(model,
                                                e,
                                                output,
                                                g,
                                                frame,
                                                ar,
                                                b ? static_cast<AxisRoot*>(b->data) : nullptr,
                                                da,
                                                db,
                                                physical,
                                                wave,
                                                bartlett,
                                                static_cast<Candidate*>(candidates.data));
    cuda_check(cudaGetLastError());
    if (b) b->release();
    a.release();
    candidates.release();
  }
}  // namespace curf::detail::subspace

using namespace curf::detail;
using namespace curf::detail::subspace;

extern "C" curf_status curf_estimate_root_music_from_eigendecomposition(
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
  return guard_call("curf_estimate_root_music_from_eigendecomposition", error, [&] {
    execute_gridless<true>(Source::eigenpairs,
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

extern "C" curf_status curf_estimate_root_music_from_covariance(const DLTensor* covariance,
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
  return guard_call("curf_estimate_root_music_from_covariance", error, [&] {
    execute_gridless<true>(Source::covariance,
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

extern "C" curf_status curf_estimate_root_music_from_snapshots(const DLTensor* snapshots,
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
  return guard_call("curf_estimate_root_music_from_snapshots", error, [&] {
    execute_gridless<true>(Source::snapshots,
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

extern "C" curf_status curf_estimate_root_music_from_eigendecomposition_requirements(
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
  return guard_call("curf_estimate_root_music_from_eigendecomposition_requirements", error, [&] {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    (void)angle_frame(convention);
    const auto g = geometry(array, reference, true, {}, {}, {}, {}, false);
    const auto in = describe(Source::eigenpairs,
                             eigenvalues,
                             eigenvectors,
                             nullptr,
                             valid_rows,
                             num_sources,
                             source_counts,
                             false);
    validate_gridless_model(g.rotation, array, in, true, num_sources, source_counts);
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

extern "C" curf_status curf_estimate_root_music_from_covariance_requirements(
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
  return guard_call("curf_estimate_root_music_from_covariance_requirements", error, [&] {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    (void)angle_frame(convention);
    const auto g = geometry(array, reference, true, {}, {}, {}, {}, false);
    const auto in = describe(Source::covariance,
                             covariance,
                             nullptr,
                             nullptr,
                             valid_rows,
                             num_sources,
                             source_counts,
                             false);
    validate_gridless_model(g.rotation, array, in, true, num_sources, source_counts);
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

extern "C" curf_status curf_estimate_root_music_from_snapshots_requirements(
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
  return guard_call("curf_estimate_root_music_from_snapshots_requirements", error, [&] {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial_results > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    (void)angle_frame(convention);
    const auto g = geometry(array, reference, true, {}, {}, {}, {}, false);
    const auto in = describe(Source::snapshots,
                             snapshots,
                             nullptr,
                             look_mask,
                             valid_rows,
                             num_sources,
                             source_counts,
                             false);
    validate_gridless_model(g.rotation, array, in, true, num_sources, source_counts);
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
