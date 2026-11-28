// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstddef>
#include <cuda/std/complex>
#include <cuda/std/limits>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/cuda_layout.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/notch.h"

namespace curf::detail {
  namespace {
    struct NotchControls {
      double center, stop, transition;
      bool cyclic, centered;
    };

    NotchControls notch_controls(double center,
                                 double stop,
                                 double transition,
                                 std::uint32_t cyclic,
                                 curf_spectrum_ordering ordering) {
      if (!std::isfinite(center) || !std::isfinite(stop) || stop < 0 ||
          !std::isfinite(transition) || transition < 0 || !std::isfinite(stop + transition) ||
          cyclic > 1 ||
          (ordering != CURF_SPECTRUM_CENTERED && ordering != CURF_SPECTRUM_UNCENTERED))
        throw std::invalid_argument("Notch center, widths, cyclic flag or ordering is invalid");
      return {center, stop, transition, cyclic != 0, ordering == CURF_SPECTRUM_CENTERED};
    }

    RuntimeLayout notch_input(const DLTensor* input, const DLTensor* axis, bool execution) {
      if (!input || input->ndim < 2 || input->dtype.code != kDLComplex ||
          (input->dtype.bits != 64 && input->dtype.bits != 128))
        throw std::invalid_argument(
            "Notch input requires complex (...,Doppler,Range) float/double");
      auto result = runtime_layout(input, kDLComplex, input->dtype.bits, execution);
      const auto velocities = runtime_layout(axis, kDLFloat, input->dtype.bits / 2, execution);
      if (velocities.shape.size() != 1 || velocities.shape[0] != result.shape[input->ndim - 2] ||
          velocities.shape[0] < 1)
        throw std::invalid_argument("Notch velocity vector must match the nonempty Doppler axis");
      return result;
    }

    RuntimeLayout notch_status(const DLTensor* status, const RuntimeLayout& input) {
      const std::vector<std::int64_t> prefix(input.shape.begin(), input.shape.end() - 2);
      if (prefix.empty()) {
        const auto scalar = device_scalar(status, kDLUInt, 32);
        return {scalar.data, 1, {}, {}, scalar.region};
      }
      auto result = runtime_layout(status, kDLUInt, 32);
      if (result.shape != prefix)
        throw std::invalid_argument("Notch status must match the leading item shape");
      return result;
    }

    __device__ std::int64_t notch_storage(std::int64_t canonical,
                                          std::int64_t length,
                                          bool centered) {
      return centered ? canonical : (canonical + (length + 1) / 2) % length;
    }

    template <typename T>
    __device__ double notch_axis_value(const T* axis,
                                       std::int64_t stride,
                                       std::int64_t i,
                                       std::int64_t length,
                                       bool centered) {
      return static_cast<double>(axis[notch_storage(i, length, centered) * stride]);
    }

    /// Axis admission is one O(D) pass; gain/sample application below is parallel.
    template <typename T>
    __global__ void validate_notch(const T* axis,
                                   std::int64_t stride,
                                   std::int64_t length,
                                   NotchControls controls,
                                   std::uint32_t* flags,
                                   std::int64_t* nearest,
                                   double* period) {
      std::uint32_t result = 0;
      *nearest = 0;
      *period = 0;
      for (std::int64_t j = 0; j < length; ++j)
        if (!isfinite(static_cast<double>(axis[j * stride])))
          result |= CURF_NOTCH_STATUS_NONFINITE_AXIS;
      if (result || length == 1) {
        *flags = result;
        return;
      }
      const double first = notch_axis_value(axis, stride, 0, length, controls.centered);
      const double last = notch_axis_value(axis, stride, length - 1, length, controls.centered);
      const bool ascending = first < last;
      const double step = (last - first) / static_cast<double>(length - 1);
      const double cycle = fabs(step) * static_cast<double>(length);
      if (controls.cyclic && (!isfinite(step) || step == 0 || !isfinite(cycle) || cycle == 0))
        result |= CURF_NOTCH_STATUS_INVALID_SPACING;
      double previous = first;
      const double epsilon = cuda::std::numeric_limits<T>::epsilon();
      const double tiny = cuda::std::numeric_limits<T>::denorm_min();
      for (std::int64_t j = 1; j < length; ++j) {
        const double value = notch_axis_value(axis, stride, j, length, controls.centered);
        if (ascending ? value <= previous : value >= previous)
          result |= CURF_NOTCH_STATUS_NONMONOTONIC_AXIS;
        if (controls.cyclic && !(result & CURF_NOTCH_STATUS_INVALID_SPACING)) {
          const double expected = first + step * static_cast<double>(j);
          const double scale =
              fmax(fabs(value), fmax(fabs(first), fabs(step) * static_cast<double>(length)));
          if (fabs(value - expected) > 8 * epsilon * scale + 4 * tiny)
            result |= CURF_NOTCH_STATUS_NONUNIFORM_AXIS;
        }
        previous = value;
      }
      *flags = result;
      if (result) return;
      std::int64_t selected = 0;
      if (controls.cyclic) {
        double best = cuda::std::numeric_limits<double>::infinity();
        for (std::int64_t j = 0; j < length; ++j) {
          const double value = notch_axis_value(axis, stride, j, length, controls.centered);
          double distance = fabs(remainder(value, cycle) - remainder(controls.center, cycle));
          if (!isfinite(distance)) {
            *flags = CURF_NOTCH_STATUS_INVALID_SPACING;
            return;
          }
          distance = fmod(distance, cycle);
          distance = fmin(distance, cycle - distance);
          if (distance < best) {
            best = distance;
            selected = j;
          }
        }
        *period = cycle;
      } else {
        std::int64_t lower = 0, upper = length;
        while (lower < upper) {
          const auto middle = lower + (upper - lower) / 2;
          const double value = notch_axis_value(axis, stride, middle, length, controls.centered);
          if (ascending ? value < controls.center : value > controls.center)
            lower = middle + 1;
          else
            upper = middle;
        }
        selected = lower < length ? lower : length - 1;
        if (lower > 0 &&
            fabs(notch_axis_value(axis, stride, lower - 1, length, controls.centered) -
                 controls.center) <=
                fabs(notch_axis_value(axis, stride, selected, length, controls.centered) -
                     controls.center))
          selected = lower - 1;
      }
      *nearest = notch_storage(selected, length, controls.centered);
    }

    template <typename T>
    __global__ void notch_gains(const T* axis,
                                std::int64_t stride,
                                T* gains,
                                std::int64_t length,
                                NotchControls controls,
                                const std::uint32_t* flags,
                                const std::int64_t* nearest,
                                const double* period) {
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < length;
           j += step) {
        double gain = 0;
        if (!*flags) {
          const double value = static_cast<double>(axis[j * stride]);
          double distance = fabs(value - controls.center);
          if (controls.cyclic && length > 1) {
            distance = fabs(remainder(value, *period) - remainder(controls.center, *period));
            distance = fmod(distance, *period);
            distance = fmin(distance, *period - distance);
          }
          gain = 1;
          if (j == *nearest || distance <= controls.stop)
            gain = 0;
          else if (controls.transition > 0 && distance < controls.stop + controls.transition)
            gain = .5 * (1 - cos(3.14159265358979323846 *
                                 ((distance - controls.stop) / controls.transition)));
        }
        gains[j] = static_cast<T>(gain);
      }
    }

    __global__ void publish_notch_status(RuntimeIndex status,
                                         std::int64_t count,
                                         const std::uint32_t* flags) {
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += step)
        static_cast<std::uint32_t*>(status.data)[status.offset(i)] = *flags;
    }

    template <typename T>
    __global__ void apply_notch(RuntimeIndex input,
                                RuntimeIndex output,
                                const T* gains,
                                const std::uint32_t* flags,
                                std::int64_t doppler,
                                std::int64_t range,
                                std::int64_t count) {
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += step) {
        cuda::std::complex<T> result{};
        if (!*flags)
          result = static_cast<const cuda::std::complex<T>*>(input.data)[input.offset(i)] *
                   gains[(i / range) % doppler];
        static_cast<cuda::std::complex<T>*>(output.data)[output.offset(i)] = result;
      }
    }

    unsigned notch_blocks(std::int64_t count) {
      return static_cast<unsigned>(std::min<std::int64_t>(1 + (count - 1) / 256, 65535));
    }

    template <typename T>
    void execute_notch(const RuntimeLayout& input,
                       const DLTensor* axis,
                       const DLTensor* output,
                       const DLTensor* device_status,
                       NotchControls controls,
                       cudaStream_t stream) {
      const auto out = runtime_layout(output, kDLComplex, sizeof(T) * 16);
      if (out.shape != input.shape) throw std::invalid_argument("Notch output shape differs");
      const auto velocities = tensor_view(axis, 1, kDLFloat, sizeof(T) * 8);
      const auto status = notch_status(device_status, input);
      if (metadata_regions_overlap(out.region, input.region) ||
          metadata_regions_overlap(out.region, velocities.region))
        throw std::invalid_argument("Notch output must be disjoint from samples and axis");
      const std::array regions{out.region, input.region, velocities.region};
      for (const auto region : regions)
        if (metadata_regions_overlap(status.region, region))
          throw std::invalid_argument("Notch status overlaps numerical storage");
      check_stream_context(stream);
      if (!status.count) return;
      const auto doppler = velocities.n0, range = input.shape.back();
      cudaMemPool_t pool = current_device_pool();
      struct Scalars {
        double period;
        std::int64_t nearest;
        std::uint32_t flags;
      };
      static_assert(sizeof(Scalars) % alignof(T) == 0);
      const std::uint64_t gain_bytes = checked_span_multiply(doppler, sizeof(T));
      AsyncMemory scratch(checked_span_add(sizeof(Scalars), gain_bytes), pool, stream);
      auto* scalars = static_cast<Scalars*>(scratch.data);
      auto* gains = reinterpret_cast<T*>(static_cast<std::byte*>(scratch.data) + sizeof(Scalars));
      validate_notch<T><<<1, 1, 0, stream>>>(static_cast<const T*>(velocities.data),
                                             velocities.s0,
                                             doppler,
                                             controls,
                                             &scalars->flags,
                                             &scalars->nearest,
                                             &scalars->period);
      publish_notch_status<<<notch_blocks(status.count), 256, 0, stream>>>(runtime_index(status),
                                                                           status.count,
                                                                           &scalars->flags);
      notch_gains<T>
          <<<notch_blocks(doppler), 256, 0, stream>>>(static_cast<const T*>(velocities.data),
                                                      velocities.s0,
                                                      gains,
                                                      doppler,
                                                      controls,
                                                      &scalars->flags,
                                                      &scalars->nearest,
                                                      &scalars->period);
      if (out.count)
        apply_notch<T><<<notch_blocks(out.count), 256, 0, stream>>>(runtime_index(input),
                                                                    runtime_index(out),
                                                                    gains,
                                                                    &scalars->flags,
                                                                    doppler,
                                                                    range,
                                                                    out.count);
      cuda_check(cudaGetLastError());
      scratch.release();
    }
  }  // namespace
}  // namespace curf::detail

extern "C" curf_status curf_velocity_notch(const DLTensor* input,
                                           const DLTensor* axis,
                                           const DLTensor* output,
                                           const DLTensor* status,
                                           double center,
                                           double stop,
                                           double transition,
                                           uint32_t cyclic,
                                           curf_spectrum_ordering ordering,
                                           cudaStream_t stream,
                                           curf_error* error) {
  return curf::detail::guard_call("curf_velocity_notch", error, [=] {
    const auto controls = curf::detail::notch_controls(center, stop, transition, cyclic, ordering);
    const auto shape = curf::detail::notch_input(input, axis, true);
    if (input->dtype.bits == 64)
      curf::detail::execute_notch<float>(shape, axis, output, status, controls, stream);
    else
      curf::detail::execute_notch<double>(shape, axis, output, status, controls, stream);
  });
}

extern "C" curf_status curf_velocity_notch_requirements(const DLTensor* input,
                                                        const DLTensor* axis,
                                                        curf_processing_requirements* output,
                                                        int64_t* shape_storage,
                                                        uint64_t capacity,
                                                        double center,
                                                        double stop,
                                                        double transition,
                                                        uint32_t cyclic,
                                                        curf_spectrum_ordering ordering,
                                                        curf_error* error) {
  return curf::detail::guard_call("curf_velocity_notch_requirements", error, [=] {
    curf::detail::notch_controls(center, stop, transition, cyclic, ordering);
    const auto shape = curf::detail::notch_input(input, axis, false);
    if (!output) throw std::invalid_argument("Notch requirements destination is null");
    std::vector<curf::detail::MetadataRegion> borrowed;
    for (const auto* tensor : {input, axis}) {
      borrowed.push_back(curf::detail::metadata_region_for(std::span(tensor, 1)));
      borrowed.push_back(curf::detail::metadata_region_for(std::span(tensor->shape, tensor->ndim)));
      if (tensor->strides)
        borrowed.push_back(
            curf::detail::metadata_region_for(std::span(tensor->strides, tensor->ndim)));
    }
    const auto record = curf::detail::metadata_region_for(std::span(output, 1));
    for (const auto region : borrowed) curf::detail::require_disjoint_metadata(record, region);
    auto primary = curf::detail::prepare_tensor_requirements(input->dtype,
                                                             shape.shape,
                                                             input->dtype.bits / 8,
                                                             input->dtype.bits / 8,
                                                             &output->output,
                                                             shape_storage,
                                                             capacity,
                                                             borrowed);
    curf::detail::require_disjoint_metadata(
        record,
        curf::detail::metadata_region_for(primary.shape_output));
    const std::span<const std::int64_t> prefix(shape.shape.data(), shape.shape.size() - 2);
    curf_processing_requirements staged{};
    staged.output = primary.record;
    staged.flags = CURF_REQUIREMENTS_HAS_VALIDATION_STATUS;
    staged.validation_status = {{kDLUInt, 32, 1},
                                static_cast<std::int32_t>(prefix.size()),
                                4,
                                curf::detail::compact_storage_bytes(prefix, 4)};
    primary.publish();
    *output = staged;
  });
}
