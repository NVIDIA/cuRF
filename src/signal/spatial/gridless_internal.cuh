// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "subspace_internal.cuh"

namespace curf::detail::subspace {
  struct RotationGeometry {
    curf_direction first, second, reference;
    double first_period, second_period;
    Index first_pairs, second_pairs, first_extent, second_extent;
    bool planar;
  };

  struct Geometry {
    RotationGeometry rotation;
    std::vector<Index> indices;
  };

  using Pair = std::span<const Index>;

  inline curf_direction difference(curf_direction a, curf_direction b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
  }

  inline curf_direction scaled(curf_direction a, double s) { return {a.x * s, a.y * s, a.z * s}; }

  inline curf_direction normal(curf_direction a, curf_direction b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  }

  inline curf_direction direction(curf_array_position p) { return {p.x, p.y, p.z}; }

  inline double length(curf_direction d) { return std::hypot(d.x, d.y, d.z); }

  inline curf_direction checked_shift(curf_array_view array, Pair reference, Pair shifted) {
    if (reference.size() != shifted.size() || reference.empty())
      throw std::invalid_argument("ESPRIT correspondences must have equal nonzero lengths");
    curf_array_position displacement{};
    curf_error error = CURF_ERROR_INIT;
    const auto result = curf_validate_array_shift(array,
                                                  reference.data(),
                                                  shifted.data(),
                                                  reference.size(),
                                                  &displacement,
                                                  &error);
    if (result != CURF_SUCCESS) throw Error(result, error);
    return direction(displacement);
  }

  inline void automatic_pair(const Aperture& aperture, bool second, std::vector<Index>& indices) {
    const auto m = static_cast<Index>(aperture.description.first_count);
    const auto n = static_cast<Index>(aperture.description.second_count);
    for (const bool shifted : {false, true})
      for (Index y = 0; y < n - second; ++y)
        for (Index x = 0; x < m - !second; ++x)
          indices.push_back(
              aperture.channels[(y + (second && shifted)) * m + x + (!second && shifted)]);
  }

  inline Geometry geometry(curf_array_view array,
                           curf_direction reference,
                           bool root,
                           Pair first_ref,
                           Pair first_shift,
                           Pair second_ref,
                           Pair second_shift,
                           bool explicit_geometry) {
    validate_array(array);
    const double reference_norm = length(reference);
    if (!std::isfinite(reference_norm) || !(reference_norm > 0))
      throw std::invalid_argument("A finite reference direction is required");
    reference = scaled(reference, 1 / reference_norm);
    const auto aperture = explicit_geometry ? Aperture{} : classify_array(array);
    if (!explicit_geometry && !aperture.description.kind)
      throw std::invalid_argument("Automatic gridless estimation requires a filled ULA or URA");
    const bool planar =
        explicit_geometry ? !second_ref.empty() : aperture.description.kind == CURF_APERTURE_URA;
    const auto a = explicit_geometry ? checked_shift(array, first_ref, first_shift)
                                     : direction(aperture.description.first_step_m);
    const auto b = !planar             ? curf_direction{}
                   : explicit_geometry ? checked_shift(array, second_ref, second_shift)
                                       : direction(aperture.description.second_step_m);
    const auto m = static_cast<Index>(aperture.description.first_count);
    const auto n = static_cast<Index>(aperture.description.second_count);
    const double la = length(a), lb = length(b);
    constexpr double tau = 6.283185307179586476925286766559;
    const double first_period = tau * (la / array.wavelength_m);
    const double second_period = tau * (lb / array.wavelength_m);
    if (!(first_period > 0) || !std::isfinite(first_period) ||
        (planar && (!(second_period > 0) || !std::isfinite(second_period))))
      throw std::invalid_argument("Invalid physical wavelength or subarray displacement");
    const auto first = scaled(a, 1 / la);
    const auto second = planar ? scaled(b, 1 / lb) : curf_direction{};
    auto perpendicular =
        planar ? normal(first, second)
               : difference(reference, scaled(first, direction_dot(reference, first)));
    const double perpendicular_length = length(perpendicular);
    if (!(perpendicular_length > 1e-8))
      throw std::invalid_argument("Array shifts or reference direction are degenerate");
    perpendicular = scaled(perpendicular, 1 / perpendicular_length);
    if (planar) {
      const double side = direction_dot(reference, perpendicular);
      if (std::abs(side) <= 1e-8)
        throw std::invalid_argument("Reference direction must select a hemisphere");
      if (side < 0) perpendicular = scaled(perpendicular, -1);
    }
    const auto first_pairs = explicit_geometry ? static_cast<Index>(first_ref.size()) : (m - 1) * n;
    const auto second_pairs = !planar             ? 0
                              : explicit_geometry ? static_cast<Index>(second_ref.size())
                                                  : m * (n - 1);
    Geometry result{{first,
                     second,
                     perpendicular,
                     first_period,
                     second_period,
                     first_pairs,
                     second_pairs,
                     m,
                     n,
                     planar},
                    {}};
    if (root) {
      result.indices = aperture.channels;
    } else if (explicit_geometry) {
      for (const auto span : {first_ref, first_shift, second_ref, second_shift})
        result.indices.insert(result.indices.end(), span.begin(), span.end());
    } else {
      automatic_pair(aperture, false, result.indices);
      if (planar) automatic_pair(aperture, true, result.indices);
    }
    return result;
  }

  template <class T>
  __device__ inline bool projected_direction(const RotationGeometry& g,
                                             double u,
                                             double v,
                                             curf_direction& out) {
    const auto a = g.first, b = g.second, h = g.reference;
    const double common = direction_dot(a, b);
    const double gram = 1 - common * common;
    const double x = g.planar ? (u - common * v) / gram : u;
    const double y = g.planar ? (v - common * u) / gram : 0;
    const double px = x * a.x + y * b.x, py = x * a.y + y * b.y, pz = x * a.z + y * b.z;
    const double square = px * px + py * py + pz * pz;
    if (!isfinite(square) || square > 1 + 128 * cuda::std::numeric_limits<T>::epsilon())
      return false;
    const double z = sqrt(fmax(0., 1 - square));
    out = {px + z * h.x, py + z * h.y, pz + z * h.z};
    return true;
  }

  template <class T>
  __device__ inline double subspace_power(const Eigenvectors<T>& e,
                                          Index item,
                                          Index first,
                                          Index end,
                                          const curf_array_position* positions,
                                          double wavenumber,
                                          curf_direction d,
                                          bool bartlett) {
    double result = 0;
    for (Index column = first; column < end; ++column) {
      Complex<T> inner{};
      for (Index row = 0; row < e.channels; ++row)
        inner += cuda::std::conj(e.at(item, row, column)) *
                 steering_sample<T>(positions, row, wavenumber, d);
      result += cuda::std::norm(inner) * (bartlett ? e.value(item, column) : T{1});
    }
    return result;
  }

  struct Candidate {
    curf_direction direction;
    double score;
  };

  template <class T>
  __device__ inline void publish_candidates(const Models& model,
                                            const AngleResult& output,
                                            AngleFrame frame,
                                            Candidate* candidates,
                                            Index item,
                                            Index resolved,
                                            Index requested) {
    clear_angles<T>(output, item);
    auto status = load<uint32_t>(model.status, item);
    Index written = 0;
    bool overflow = false;
    if (status == CURF_SUBSPACE_SUCCESS) {
      for (Index i = 0; i < resolved; ++i) {
        Index next = i;
        for (Index j = i + 1; j < resolved; ++j)
          if (candidates[j].score > candidates[next].score) next = j;
        const auto first = candidates[i];
        candidates[i] = candidates[next];
        candidates[next] = first;
        double a = 0, b = 0;
        if (!from_direction(frame,
                            candidates[i].direction,
                            128 * cuda::std::numeric_limits<T>::epsilon(),
                            a,
                            b))
          continue;
        if (written >= output.capacity) {
          overflow = true;
          break;
        }
        const auto offset = (item * output.capacity + written++) * 2;
        store(output.angles, offset, static_cast<T>(a));
        store(output.angles, offset + 1, static_cast<T>(b));
      }
      if (overflow || written < requested)
        status = written || overflow ? CURF_SUBSPACE_INCOMPLETE : CURF_SUBSPACE_NO_SOLUTION;
    }
    finish_angles<T>(output, model.status, item, written, overflow, status);
  }

  // General complex eigensolves are eager and consume fixed, host-known storage.
  template <class T>
  inline void solve_general(Index c,
                            Index items,
                            Complex<T>* matrix,
                            Complex<T>* values,
                            Complex<T>* vectors,
                            int* info,
                            cudaMemPool_t memory_pool,
                            cudaStream_t stream) {
    constexpr auto type = sizeof(T) == 4 ? CUDA_C_32F : CUDA_C_64F;
    const auto mode = vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    const auto solver = resource_cache().device().cusolver(stream);
    std::size_t device_size = 0, host_size = 0;
    solver_check(cusolverDnXgeev_bufferSize(solver.handle,
                                            solver.parameters,
                                            CUSOLVER_EIG_MODE_NOVECTOR,
                                            mode,
                                            c,
                                            type,
                                            matrix,
                                            c,
                                            type,
                                            values,
                                            type,
                                            nullptr,
                                            1,
                                            type,
                                            vectors,
                                            vectors ? c : 1,
                                            type,
                                            &device_size,
                                            &host_size));
    AsyncMemory device(std::max<std::size_t>(1, device_size), memory_pool, stream);
    const auto host_stride = host_size ? 1 + (host_size - 1) / sizeof(std::max_align_t) : 0;
    const auto host_bytes =
        bytes({items}, bytes({static_cast<Index>(host_stride)}, sizeof(std::max_align_t)));
    std::vector<std::max_align_t> host(host_bytes / sizeof(std::max_align_t));
    auto* host_workspace = host.data();
    try {
      cuda_check(cudaMemsetAsync(values, 0, bytes({items, c}, sizeof(Complex<T>)), stream));
      cuda_check(cudaMemsetAsync(info, 0, bytes({items}, sizeof(int)), stream));
      if (vectors)
        cuda_check(cudaMemsetAsync(vectors, 0, bytes({items, c, c}, sizeof(Complex<T>)), stream));
      for (Index item = 0; item < items; ++item) {
        // CUDA 13's balancing kernels also address padded workspace lanes.
        if (device_size) cuda_check(cudaMemsetAsync(device.data, 0, device_size, stream));
        solver_check(cusolverDnXgeev(solver.handle,
                                     solver.parameters,
                                     CUSOLVER_EIG_MODE_NOVECTOR,
                                     mode,
                                     c,
                                     type,
                                     matrix + item * c * c,
                                     c,
                                     type,
                                     values + item * c,
                                     type,
                                     nullptr,
                                     1,
                                     type,
                                     vectors ? vectors + item * c * c : nullptr,
                                     vectors ? c : 1,
                                     type,
                                     device.data,
                                     device_size,
                                     host_size ? host_workspace + item * host_stride : nullptr,
                                     host_size,
                                     info + item));
      }
      cuda_check(cudaStreamSynchronize(stream));
    } catch (...) {
      static_cast<void>(cudaStreamSynchronize(stream));
      throw;
    }
    device.release();
  }

  template <class T>
  struct GridlessLaunch {
    const Models& model;
    const Eigenvectors<T>& e;
    const RotationGeometry& g;
    AngleFrame frame;
    AngleResult output;
    Index max_sources;
    const Index* map;
    const curf_array_position* physical;
    double wave;
    bool bartlett;
    cudaMemPool_t memory_pool;
    cudaStream_t stream;
  };

  template <class T>
  inline void submit_root(const GridlessLaunch<T>& launch, RuntimeIndex covariance);

  template <class T>
  inline void submit_esprit(const GridlessLaunch<T>& launch);
  template <bool Root, class T>
  inline void submit_gridless(const Geometry& geometry,
                              const Models& model,
                              const Eigenvectors<T>& e,
                              RuntimeIndex covariance,
                              curf_array_view array,
                              Index max_sources,
                              AngleFrame frame,
                              AngleResult output,
                              bool bartlett,
                              cudaStream_t stream) {
    const cudaMemPool_t memory_pool = current_device_pool();
    const auto& g = geometry.rotation;
    const auto index_bytes = bytes({static_cast<Index>(geometry.indices.size())}, sizeof(Index));
    const auto position_bytes =
        bytes({static_cast<Index>(array.channels)}, sizeof(curf_array_position));
    AsyncMemory indices(index_bytes, memory_pool, stream),
        positions(position_bytes, memory_pool, stream);
    try {
      cuda_check(cudaMemcpyAsync(indices.data,
                                 geometry.indices.data(),
                                 index_bytes,
                                 cudaMemcpyHostToDevice,
                                 stream));
      cuda_check(cudaMemcpyAsync(positions.data,
                                 array.positions,
                                 position_bytes,
                                 cudaMemcpyHostToDevice,
                                 stream));
      cuda_check(cudaStreamSynchronize(stream));
    } catch (...) {
      static_cast<void>(cudaStreamSynchronize(stream));
      throw;
    }
    const auto* map = static_cast<const Index*>(indices.data);
    const auto* physical = static_cast<const curf_array_position*>(positions.data);
    const double wave = 6.283185307179586476925286766559 / array.wavelength_m;
    const GridlessLaunch<T> launch{model,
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
                                   stream};
    if constexpr (Root)
      submit_root(launch, covariance);
    else
      submit_esprit(launch);
    indices.release();
    positions.release();
  }

  __global__ inline void validate_models(const __grid_constant__ Models model, Index max_sources) {
    for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; item < model.items;
         item += static_cast<Index>(gridDim.x) * blockDim.x)
      if (load<uint32_t>(model.status, item) == 0 && source_count(model, item) > max_sources)
        store(model.status, item, CURF_SUBSPACE_INVALID_SOURCE_COUNT);
  }

  template <class T>
  __global__ inline void empty_angles(const __grid_constant__ Models model,
                                      const __grid_constant__ AngleResult output) {
    for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; item < model.items;
         item += static_cast<Index>(gridDim.x) * blockDim.x) {
      clear_angles<T>(output, item);
      store(output.written, item, Index{0});
      store(output.overflow, item, uint8_t{0});
    }
  }

  inline Index validate_gridless_model(const RotationGeometry& r,
                                       curf_array_view array,
                                       const Input& in,
                                       bool root,
                                       int32_t scalar,
                                       const DLTensor* counts) {
    if (static_cast<uint64_t>(in.channels) != array.channels)
      throw std::invalid_argument("Geometry and covariance channel extents disagree");
    const Index hw =
        root       ? (r.planar ? std::min(r.first_extent, r.second_extent) : r.first_extent) - 1
        : r.planar ? std::min(r.first_pairs, r.second_pairs)
                   : r.first_pairs;
    const Index max_sources = std::min<Index>(static_cast<Index>(array.channels) - 1, hw);
    if (max_sources < 1 || (!counts && scalar > max_sources))
      throw std::invalid_argument("Model exceeds the reduced aperture or shift-pair dimension");
    return max_sources;
  }

  template <bool Root>
  inline void execute_gridless(Source source,
                               const DLTensor* primary,
                               const DLTensor* vectors,
                               const DLTensor* mask,
                               curf_array_view array,
                               curf_direction reference,
                               Pair first,
                               Pair shifted,
                               Pair other,
                               Pair other_shifted,
                               bool explicit_geometry,
                               const DLTensor* active,
                               int32_t scalar,
                               const DLTensor* counts,
                               const DLTensor* angles,
                               const DLTensor* written,
                               const DLTensor* overflow,
                               const DLTensor* status,
                               const DLTensor* row_status,
                               uint8_t ordering,
                               uint8_t partial,
                               curf_angle_convention convention,
                               cudaStream_t stream) {
    if (ordering > CURF_ANGLE_SELECTION_BARTLETT_POWER ||
        partial > CURF_ANGLE_SELECTION_TOP_RESULTS)
      throw std::invalid_argument("Invalid gridless ordering or partial-result policy");
    const auto frame = angle_frame(convention);
    const auto g =
        geometry(array, reference, Root, first, shifted, other, other_shifted, explicit_geometry);
    const auto& r = g.rotation;
    check_stream_context(stream);
    reject_capture(stream);
    const auto in = describe(source, primary, vectors, mask, active, scalar, counts, true);
    const auto max_sources = validate_gridless_model(r, array, in, Root, scalar, counts);
    const auto out =
        angle_outputs(in.batch, in.bits, active, angles, written, overflow, status, row_status);
    const std::array writable{out.angles.region,
                              out.written.region,
                              out.overflow.region,
                              out.status.region,
                              out.row_status.region};
    const std::array borrowed{in.primary.region,
                              in.vectors.region,
                              in.mask.region,
                              in.batch.rows.region,
                              in.counts.region};
    check_spatial_metadata(writable, borrowed);
    validate_rows(in.batch, out.row_status, stream);
    if (!in.batch.count) return;
    const Models model{runtime_index(in.batch.rows),
                       runtime_index(in.counts),
                       runtime_index(out.status),
                       in.batch.count,
                       in.batch.capacity,
                       in.channels,
                       scalar};
    initialize(model, stream);
    validate_models<<<blocks(model.items), threads, 0, stream>>>(model, max_sources);
    cuda_check(cudaGetLastError());
    const AngleResult target{runtime_index(out.angles),
                             runtime_index(out.written),
                             runtime_index(out.overflow),
                             out.capacity,
                             partial == CURF_ANGLE_SELECTION_TOP_RESULTS};
    const auto submit = [&]<class T>() {
      if (!counts && scalar == 0) {
        empty_angles<T><<<blocks(model.items), threads, 0, stream>>>(model, target);
        cuda_check(cudaGetLastError());
        return;
      }
      with_eigenvectors<T>(source,
                           in,
                           model,
                           primary,
                           active,
                           row_status,
                           stream,
                           [&](const Eigenvectors<T>& eigen, const RuntimeIndex& covariance) {
                             submit_gridless<Root>(g,
                                                   model,
                                                   eigen,
                                                   covariance,
                                                   array,
                                                   max_sources,
                                                   frame,
                                                   target,
                                                   ordering == CURF_ANGLE_SELECTION_BARTLETT_POWER,
                                                   stream);
                           });
    };
    if (in.bits == 32)
      submit.template operator()<float>();
    else
      submit.template operator()<double>();
  }

  inline Pair span_checked(const Index* indices, uint64_t length) {
    if ((!indices && length) || length > PTRDIFF_MAX / sizeof(Index))
      throw std::invalid_argument("Invalid index span");
    return {indices, length};
  }
}  // namespace curf::detail::subspace
