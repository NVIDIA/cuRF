// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "subspace_internal.cuh"

namespace curf::detail::subspace {
  namespace {
    struct Residual {
      Input input;
      RuntimeLayout response;
      bool shared;
    };

    Residual residual_shape(const DLTensor* snapshots,
                            const DLTensor* response,
                            const DLTensor* mask,
                            const DLTensor* rows,
                            bool execution,
                            bool angles = false) {
      auto input =
          describe(Source::snapshots, snapshots, nullptr, mask, rows, 0, nullptr, execution);
      const bool shared = response && response->ndim == 1;
      const Index length = angles ? 2 : input.channels;
      const auto shape = shared ? Shape{length} : with(input.batch.items, {length});
      auto model = role(response,
                        shape,
                        angles ? kDLFloat : kDLComplex,
                        angles ? input.bits : 2 * input.bits,
                        execution);
      return {std::move(input), std::move(model), shared};
    }

    struct ResidualViews {
      RuntimeIndex snapshots, response, mask, rows, residual, status;
      Index items, channels, looks, capacity;
      bool shared;
    };

    template <class T>
    __global__ void residual_steering(const __grid_constant__ ResidualViews views,
                                      const curf_array_position* positions,
                                      double wavenumber,
                                      AngleFrame frame,
                                      Complex<T>* steering) {
      const Index steering_items = views.shared ? 1 : views.items;
      if (views.shared && views.rows.data) {
        __shared__ bool any_active;
        if (threadIdx.x == 0) {
          any_active = false;
          for (Index collection = 0; collection < views.items / views.capacity; ++collection) {
            const auto rows = load<Index>(views.rows, collection);
            if (rows > 0 && rows <= views.capacity) {
              any_active = true;
              break;
            }
          }
        }
        __syncthreads();
        if (!any_active) return;
      }
      for (Index sample = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
           sample < steering_items * views.channels;
           sample += static_cast<Index>(gridDim.x) * blockDim.x) {
        const Index item = sample / views.channels;
        if (!views.shared && !active_item(views.rows, item, views.capacity)) continue;
        const Index angle = views.shared ? 0 : item * 2;
        curf_direction direction{};
        const bool valid = to_direction(frame,
                                        load<T>(views.response, angle),
                                        load<T>(views.response, angle + 1),
                                        32 * cuda::std::numeric_limits<T>::epsilon(),
                                        direction);
        steering[sample] =
            valid ? steering_sample<T>(positions, sample % views.channels, wavenumber, direction)
                  : Complex<T>{cuda::std::numeric_limits<T>::quiet_NaN(), T{}};
      }
    }

    template <class T>
    __global__ void residual_kernel(const __grid_constant__ ResidualViews v,
                                    const Complex<T>* geometry_steering) {
      for (Index item = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; item < v.items;
           item += static_cast<Index>(gridDim.x) * blockDim.x) {
        T result = cuda::std::numeric_limits<T>::quiet_NaN();
        uint32_t status = CURF_SUBSPACE_INACTIVE_ROW;
        if (active_item(v.rows, item, v.capacity)) {
          const Index base = v.shared ? 0 : item * v.channels;
          const auto* expected = geometry_steering ? geometry_steering + base : nullptr;
          const bool valid_model = !expected || finite(expected[0]);
          double norm = 0, energy = 0, projection_energy = 0;
          Index active = 0;
          for (Index k = 0; valid_model && k < v.looks; ++k) {
            if (v.mask.data && !load<uint8_t>(v.mask, item * v.looks + k)) continue;
            ++active;
            Complex<double> projection{};
            for (Index c = 0; c < v.channels; ++c) {
              const auto a = expected ? expected[c] : load<Complex<T>>(v.response, base + c);
              const auto x = load<Complex<T>>(v.snapshots, (item * v.channels + c) * v.looks + k);
              const Complex<double> response{a.real(), a.imag()}, sample{x.real(), x.imag()};
              if (active == 1) norm += cuda::std::norm(response);
              energy += cuda::std::norm(sample);
              projection += cuda::std::conj(response) * sample;
            }
            projection_energy += cuda::std::norm(projection);
          }
          const double ratio = (projection_energy / norm) / energy;
          status =
              valid_model && !active ? CURF_SUBSPACE_NO_VALID_LOOKS : CURF_SUBSPACE_INVALID_DATA;
          if (active && norm > 0 && energy > 0 && isfinite(norm) && isfinite(energy) &&
              isfinite(ratio)) {
            result = static_cast<T>(fmin(1., fmax(0., 1. - ratio)));
            status = CURF_SUBSPACE_SUCCESS;
          }
        }
        store(v.residual, item, result);
        store(v.status, item, status);
      }
    }

    void execute_residual(const DLTensor* snapshots,
                          const DLTensor* response,
                          const DLTensor* mask,
                          const DLTensor* active,
                          const DLTensor* residual,
                          const DLTensor* status,
                          const DLTensor* row_status,
                          cudaStream_t stream,
                          const curf_array_view* array = nullptr,
                          curf_angle_convention convention = CURF_ANGLE_DEFAULTS) {
      const auto frame = angle_frame(convention);
      if (array) validate_array(*array);
      check_stream_context(stream);
      if (array) reject_capture(stream);
      const auto r = residual_shape(snapshots, response, mask, active, true, array != nullptr);
      const auto& in = r.input;
      if (array && static_cast<uint64_t>(in.channels) != array->channels)
        throw std::invalid_argument("Response geometry and snapshot channels disagree");
      const auto out = role(residual, in.batch.items, kDLFloat, in.bits, true);
      const auto flags = role(status, in.batch.items, kDLUInt, 32, true);
      const auto row_flags = row_output(in.batch, active, row_status);
      const std::array writable{out.region, flags.region, row_flags.region};
      const std::array borrowed{in.primary.region,
                                r.response.region,
                                in.mask.region,
                                in.batch.rows.region};
      check_spatial_metadata(writable, borrowed);
      validate_rows(in.batch, row_flags, stream);
      if (!in.batch.count) return;
      const ResidualViews v{runtime_index(in.primary),
                            runtime_index(r.response),
                            runtime_index(in.mask),
                            runtime_index(in.batch.rows),
                            runtime_index(out),
                            runtime_index(flags),
                            in.batch.count,
                            in.channels,
                            in.looks,
                            in.batch.capacity,
                            r.shared};
      const curf_array_position* positions = nullptr;
      double wave = 0;
      std::optional<AsyncMemory> geometry;
      if (array) {
        wave = 6.283185307179586476925286766559 / array->wavelength_m;
        const auto size = bytes({in.channels}, sizeof(curf_array_position));
        geometry.emplace(size, current_device_pool(), stream);
        try {
          cuda_check(cudaMemcpyAsync(geometry->data,
                                     array->positions,
                                     size,
                                     cudaMemcpyHostToDevice,
                                     stream));
          cuda_check(cudaStreamSynchronize(stream));
        } catch (...) {
          static_cast<void>(cudaStreamSynchronize(stream));
          throw;
        }
        positions = static_cast<const curf_array_position*>(geometry->data);
      }
      const auto launch = [&]<class T>() {
        std::optional<AsyncMemory> steering;
        Complex<T>* expected = nullptr;
        if (positions) {
          const Index steering_items = v.shared ? 1 : v.items;
          steering.emplace(bytes({steering_items, v.channels}, sizeof(Complex<T>)),
                           current_device_pool(),
                           stream);
          expected = static_cast<Complex<T>*>(steering->data);
          residual_steering<T>
              <<<blocks(steering_items * v.channels), threads, 0, stream>>>(v,
                                                                            positions,
                                                                            wave,
                                                                            frame,
                                                                            expected);
          cuda_check(cudaGetLastError());
        }
        residual_kernel<T><<<blocks(v.items), threads, 0, stream>>>(v, expected);
        cuda_check(cudaGetLastError());
        if (steering) steering->release();
      };
      if (in.bits == 32)
        launch.template operator()<float>();
      else
        launch.template operator()<double>();
      if (geometry) geometry->release();
    }

  }  // namespace
}  // namespace curf::detail::subspace

using namespace curf::detail;
using namespace curf::detail::subspace;

extern "C" curf_status curf_rank_one_residual(const DLTensor* snapshots,
                                              const DLTensor* expected_response,
                                              const DLTensor* look_mask,
                                              const DLTensor* valid_rows,
                                              const DLTensor* residual,
                                              const DLTensor* status,
                                              const DLTensor* row_count_status,
                                              cudaStream_t stream,
                                              curf_error* error) {
  return guard_call("curf_rank_one_residual", error, [&] {
    execute_residual(snapshots,
                     expected_response,
                     look_mask,
                     valid_rows,
                     residual,
                     status,
                     row_count_status,
                     stream);
  });
}

extern "C" curf_status curf_rank_one_residual_requirements(const DLTensor* snapshots,
                                                           const DLTensor* expected_response,
                                                           const DLTensor* look_mask,
                                                           const DLTensor* valid_rows,
                                                           curf_subspace_requirements* result,
                                                           int64_t* shapes,
                                                           uint64_t shape_capacity,
                                                           curf_error* error) {
  return guard_call("curf_rank_one_residual_requirements", error, [&] {
    const auto r = residual_shape(snapshots, expected_response, look_mask, valid_rows, false);
    simple_requirements(r.input.batch,
                        r.input.batch.items,
                        r.input.bits,
                        valid_rows != nullptr,
                        {snapshots, expected_response, look_mask, valid_rows},
                        result,
                        shapes,
                        shape_capacity);
  });
}

extern "C" curf_status curf_rank_one_residual_from_angles(const DLTensor* snapshots,
                                                          const DLTensor* baseline_angles,
                                                          const DLTensor* look_mask,
                                                          curf_array_view array,
                                                          curf_angle_convention convention,
                                                          const DLTensor* valid_rows,
                                                          const DLTensor* residual,
                                                          const DLTensor* status,
                                                          const DLTensor* row_count_status,
                                                          cudaStream_t stream,
                                                          curf_error* error) {
  return guard_call("curf_rank_one_residual_from_angles", error, [&] {
    execute_residual(snapshots,
                     baseline_angles,
                     look_mask,
                     valid_rows,
                     residual,
                     status,
                     row_count_status,
                     stream,
                     &array,
                     convention);
  });
}

extern "C" curf_status curf_rank_one_residual_from_angles_requirements(
    const DLTensor* snapshots,
    const DLTensor* baseline_angles,
    const DLTensor* look_mask,
    curf_array_view array,
    curf_angle_convention convention,
    const DLTensor* valid_rows,
    curf_subspace_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_rank_one_residual_from_angles_requirements", error, [&] {
    validate_array(array);
    (void)angle_frame(convention);
    const auto r = residual_shape(snapshots, baseline_angles, look_mask, valid_rows, false, true);
    if (static_cast<uint64_t>(r.input.channels) != array.channels)
      throw std::invalid_argument("Geometry and snapshot channel extents disagree");
    simple_requirements(r.input.batch,
                        r.input.batch.items,
                        r.input.bits,
                        valid_rows != nullptr,
                        {snapshots, baseline_angles, look_mask, valid_rows},
                        result,
                        shapes,
                        shape_capacity);
  });
}
