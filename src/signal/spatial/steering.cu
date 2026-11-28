// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstring>
#include <cuda/std/complex>
#include <cuda/std/limits>
#include <limits>

#include "array_math.hpp"
#include "common/processing/c_api_guard.hpp"
#include "common/processing/cuda_layout.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/coordinates/angles_device.h"
#include "curf/signal/steering.h"
#include "curf/simulation/radio/propagation_math.cuh"

namespace curf::detail {
  namespace {
    using Index = std::int64_t;

    struct Matrix {
      void* data;
      Index row, column;
    };

    Matrix matrix(const RuntimeLayout& tensor) {
      return {tensor.data, tensor.strides[0], tensor.strides[1]};
    }

    template <typename T>
    __device__ curf_direction read_direction(Matrix input, Index row) {
      const auto* values = static_cast<const T*>(input.data) + row * input.row;
      return {values[0], values[input.column], values[2 * input.column]};
    }

    unsigned blocks(Index work) {
      return static_cast<unsigned>(std::min<Index>(1 + (work - 1) / 256, 65535));
    }

    int real_bits(const DLTensor* input) {
      if (!input || input->dtype.code != kDLFloat ||
          (input->dtype.bits != 32 && input->dtype.bits != 64))
        throw std::invalid_argument("Input must be float32 or float64");
      return input->dtype.bits;
    }

    RuntimeLayout rows(const DLTensor* input, Index columns, int bits, bool execution) {
      auto layout = runtime_layout(input, kDLFloat, bits, execution);
      if (layout.shape.size() != 2 || layout.shape[1] != columns)
        throw std::invalid_argument("Unexpected direction or angle tensor shape");
      return layout;
    }

    RuntimeLayout mask_layout(const DLTensor* mask, Index count) {
      auto layout = runtime_layout(mask, kDLUInt, 8);
      if (layout.shape.size() != 1 || layout.shape[0] != count)
        throw std::invalid_argument("Validity requires one element per row");
      return layout;
    }

    template <typename T, bool ToDirection>
    __global__ void convert_angles(const __grid_constant__ RuntimeIndex input,
                                   const __grid_constant__ RuntimeIndex output,
                                   const __grid_constant__ RuntimeIndex validity,
                                   Index count,
                                   AngleFrame frame) {
      constexpr Index width_in = ToDirection ? 2 : 3;
      constexpr Index width_out = ToDirection ? 3 : 2;
      const auto* src = static_cast<const T*>(input.data);
      auto* dst = static_cast<T*>(output.data);
      auto* flags = static_cast<std::uint8_t*>(validity.data);
      const Index step = static_cast<Index>(gridDim.x) * blockDim.x;
      constexpr double tolerance = 32 * cuda::std::numeric_limits<T>::epsilon();
      for (Index row = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; row < count;
           row += step) {
        const Index first = row * width_in, target = row * width_out;
        bool valid = false;
        if constexpr (ToDirection) {
          curf_direction direction{};
          valid = to_direction(frame,
                               src[input.offset(first)],
                               src[input.offset(first + 1)],
                               tolerance,
                               direction);
          dst[output.offset(target)] = static_cast<T>(direction.x);
          dst[output.offset(target + 1)] = static_cast<T>(direction.y);
          dst[output.offset(target + 2)] = static_cast<T>(direction.z);
        } else {
          double a = 0, b = 0;
          valid = from_direction(frame,
                                 {src[input.offset(first)],
                                  src[input.offset(first + 1)],
                                  src[input.offset(first + 2)]},
                                 tolerance,
                                 a,
                                 b);
          dst[output.offset(target)] = static_cast<T>(a);
          dst[output.offset(target + 1)] = static_cast<T>(b);
        }
        flags[validity.offset(row)] = valid;
      }
    }

    template <bool ToDirection>
    void convert(const DLTensor* input,
                 const DLTensor* output,
                 const DLTensor* validity,
                 curf_angle_convention convention,
                 cudaStream_t stream) {
      const auto frame = angle_frame(convention);
      const int bits = real_bits(input);
      if (!output || !validity || input->ndim < 1 || input->ndim > kMaximumProcessingRank ||
          output->ndim != input->ndim || validity->ndim != input->ndim - 1)
        throw std::invalid_argument("Angle tensors and validity ranks disagree");
      check_stream_context(stream);
      const auto in = runtime_layout(input, kDLFloat, bits);
      const auto out = runtime_layout(output, kDLFloat, bits);
      const auto prefix = std::span(in.shape).first(in.shape.size() - 1);
      if (in.shape.back() != (ToDirection ? 2 : 3) || out.shape.back() != (ToDirection ? 3 : 2) ||
          !std::equal(prefix.begin(), prefix.end(), out.shape.begin()))
        throw std::invalid_argument("Angle and direction shapes disagree");
      auto validity_view = *validity;
      Index scalar_extent = 1;
      if (prefix.empty()) {
        validity_view.ndim = 1;
        validity_view.shape = &scalar_extent;
        validity_view.strides = nullptr;
      }
      const auto mask = runtime_layout(&validity_view, kDLUInt, 8);
      if (!prefix.empty() && !std::ranges::equal(prefix, mask.shape))
        throw std::invalid_argument("Angle validity shape disagrees with the batch shape");
      const std::array writable{out.region, mask.region};
      const std::array borrowed{in.region};
      check_spatial_metadata(writable, borrowed);
      if (!mask.count) return;
      const auto src = runtime_index(in), dst = runtime_index(out), flags = runtime_index(mask);
      if (bits == 32)
        convert_angles<float, ToDirection>
            <<<blocks(mask.count), 256, 0, stream>>>(src, dst, flags, mask.count, frame);
      else
        convert_angles<double, ToDirection>
            <<<blocks(mask.count), 256, 0, stream>>>(src, dst, flags, mask.count, frame);
      cuda_check(cudaGetLastError());
    }

    struct SteeringShape {
      Index rows, channels;
      int bits;
      Aperture aperture;
      double inverse_wavelength;
    };

    SteeringShape describe(curf_array_view array,
                           const DLTensor* directions,
                           const DLTensor* taper,
                           const curf_window_spec* window) {
      validate_array(array);
      const double inverse = 1 / array.wavelength_m;
      if (!std::isfinite(inverse) || (taper && window))
        throw std::invalid_argument("Invalid steering wavelength or taper controls");
      for (const auto p : std::span(array.positions, array.channels)) {
        const double bound = std::abs(p.x) + std::abs(p.y) + std::abs(p.z);
        if (!std::isfinite((2 * bound) * std::max(1., inverse)))
          throw std::invalid_argument("Steering phase overflows");
      }
      const int bits = real_bits(directions);
      const auto in = rows(directions, 3, bits, false);
      const auto channels = static_cast<Index>(array.channels);
      if (taper) {
        const auto taps = runtime_layout(taper, kDLFloat, bits, false);
        if (taps.shape.size() != 1 || taps.shape[0] != channels)
          throw std::invalid_argument("Supplied taper must match the channel count");
      }
      Aperture aperture{};
      if (window) {
        curf_error error = CURF_ERROR_INIT;
        const auto status = curf_window_spec_validate(window, &error);
        if (status != CURF_SUCCESS) throw Error(status, error);
        if (window->type != CURF_WINDOW_NONE && channels > 1) {
          aperture = classify_array(array);
          if (!aperture.description.kind)
            throw std::invalid_argument("A generated taper requires a filled uniform array");
        }
      }
      if (in.shape[0] && channels > INT64_MAX / in.shape[0])
        throw std::invalid_argument("Steering element count overflows");
      return {in.shape[0], channels, bits, std::move(aperture), inverse};
    }

    std::vector<double> window_axis(Index count, const curf_window_spec* window) {
      std::vector<double> coefficients(count);
      const DLTensor
          tensor{coefficients.data(), {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, &count, nullptr, 0};
      curf_error error = CURF_ERROR_INIT;
      const auto status = curf_generate_window_host(&tensor, window, &error);
      if (status != CURF_SUCCESS) throw Error(status, error);
      return coefficients;
    }

    std::vector<double> generated_taps(const Aperture& aperture, const curf_window_spec* window) {
      if (!aperture.description.kind) return {};
      const auto first = window_axis(aperture.description.first_count, window);
      const auto second = aperture.description.second_count == 1
                              ? std::vector<double>{1.}
                              : window_axis(aperture.description.second_count, window);
      std::vector<double> result(aperture.channels.size());
      for (std::size_t i = 0; i < result.size(); ++i)
        result[aperture.channels[i]] = first[i % first.size()] * second[i / first.size()];
      return result;
    }

    constexpr Index inline_capacity = 256;
    constexpr Index lanes = 32;
    constexpr Index warps_per_block = 8;

    struct InlineSteeringTable {
      curf_array_position positions[inline_capacity];
      double generated[inline_capacity];
      bool tapered;

      __device__ double gain(Index channel) const { return tapered ? generated[channel] : 1.; }
    };
    static_assert(sizeof(InlineSteeringTable) + 256 <= 32764);

    struct StagedSteeringTable {
      const curf_array_position* positions;
      const double* generated;

      __device__ double gain(Index channel) const { return generated ? generated[channel] : 1.; }
    };

    template <typename T, typename Table>
    __global__ void steering_kernel(Matrix directions,
                                    Matrix output,
                                    std::uint8_t* mask,
                                    Index mask_stride,
                                    const __grid_constant__ Table table,
                                    const T* taps,
                                    Index tap_stride,
                                    Index rows,
                                    Index channels,
                                    double inverse_wavelength) {
      const Index lane = threadIdx.x % lanes;
      const Index first = static_cast<Index>(blockIdx.x) * warps_per_block + threadIdx.x / lanes;
      const Index step = static_cast<Index>(gridDim.x) * warps_per_block;
      for (Index row = first; row < rows; row += step) {
        curf_direction direction{};
        int valid = 0;
        if (!lane) {
          direction = read_direction<T>(directions, row);
          valid = unit_direction(direction, 32 * cuda::std::numeric_limits<T>::epsilon());
          mask[row * mask_stride] = static_cast<std::uint8_t>(valid);
        }
        constexpr unsigned warp = 0xffffffffu;
        direction = {__shfl_sync(warp, direction.x, 0),
                     __shfl_sync(warp, direction.y, 0),
                     __shfl_sync(warp, direction.z, 0)};
        valid = __shfl_sync(warp, valid, 0);
        auto* dst = static_cast<cuda::std::complex<T>*>(output.data) + row * output.row;
        for (Index channel = lane; channel < channels; channel += lanes) {
          cuda::std::complex<T> value{};
          if (valid) {
            const auto p = table.positions[channel];
            const double cycles = radio::propagation::steering_cycles_from_inverse_wavelength(
                inverse_wavelength,
                {direction.x, direction.y, direction.z},
                {p.x, p.y, p.z});
            double sine = 0, cosine = 0;
            sincos(6.28318530717958647692 * remainder(cycles, 1.), &sine, &cosine);
            const double gain = taps ? taps[channel * tap_stride] : table.gain(channel);
            value = {static_cast<T>(gain * cosine), static_cast<T>(gain * sine)};
          }
          dst[channel * output.column] = value;
        }
      }
    }

    void execute_steering(curf_array_view array,
                          const DLTensor* directions,
                          const DLTensor* taper,
                          const DLTensor* steering,
                          const DLTensor* validity,
                          const curf_window_spec* window,
                          cudaStream_t stream) {
      const auto shape = describe(array, directions, taper, window);
      check_stream_context(stream);
      const auto in = rows(directions, 3, shape.bits, true);
      const auto out = runtime_layout(steering, kDLComplex, 2 * shape.bits);
      if (out.shape.size() != 2 || out.shape[0] != shape.rows || out.shape[1] != shape.channels)
        throw std::invalid_argument("Steering output shape disagrees with the inputs");
      const auto mask = mask_layout(validity, shape.rows);
      const auto taps = taper ? runtime_layout(taper, kDLFloat, shape.bits) : RuntimeLayout{};
      const std::array writable{out.region, mask.region};
      const std::array borrowed{in.region, taps.region};
      check_spatial_metadata(writable, borrowed);
      if (!shape.rows) return;
      if (shape.channels > inline_capacity) reject_capture(stream);
      const auto coefficients = generated_taps(shape.aperture, window);
      const auto submit = [&](const auto& table) {
        const Index stride = taper ? taps.strides[0] : 0;
        auto* flags = static_cast<std::uint8_t*>(mask.data);
        const auto grid =
            static_cast<unsigned>(std::min<Index>(1 + (shape.rows - 1) / warps_per_block, 65535));
        if (shape.bits == 32)
          steering_kernel<float><<<grid, 256, 0, stream>>>(matrix(in),
                                                           matrix(out),
                                                           flags,
                                                           mask.strides[0],
                                                           table,
                                                           static_cast<const float*>(taps.data),
                                                           stride,
                                                           shape.rows,
                                                           shape.channels,
                                                           shape.inverse_wavelength);
        else
          steering_kernel<double><<<grid, 256, 0, stream>>>(matrix(in),
                                                            matrix(out),
                                                            flags,
                                                            mask.strides[0],
                                                            table,
                                                            static_cast<const double*>(taps.data),
                                                            stride,
                                                            shape.rows,
                                                            shape.channels,
                                                            shape.inverse_wavelength);
        cuda_check(cudaGetLastError());
      };
      if (shape.channels <= inline_capacity) {
        InlineSteeringTable table{};
        std::copy_n(array.positions, array.channels, table.positions);
        std::copy(coefficients.begin(), coefficients.end(), table.generated);
        table.tapered = !coefficients.empty();
        submit(table);
        return;
      }
      const std::size_t position_bytes = array.channels * sizeof(curf_array_position);
      const std::size_t tap_bytes = coefficients.size() * sizeof(double);
      const cudaMemPool_t pool = current_device_pool();
      AsyncMemory storage(position_bytes + tap_bytes, pool, stream);
      auto* positions = static_cast<curf_array_position*>(storage.data);
      auto* generated =
          coefficients.empty() ? nullptr : reinterpret_cast<double*>(positions + array.channels);
      try {
        cuda_check(cudaMemcpyAsync(positions,
                                   array.positions,
                                   position_bytes,
                                   cudaMemcpyHostToDevice,
                                   stream));
        if (generated)
          cuda_check(cudaMemcpyAsync(generated,
                                     coefficients.data(),
                                     tap_bytes,
                                     cudaMemcpyHostToDevice,
                                     stream));
        cuda_check(cudaStreamSynchronize(stream));
      } catch (...) {
        (void)cudaStreamSynchronize(stream);
        throw;
      }
      submit(StagedSteeringTable{positions, generated});
      storage.release();
    }

    void add_metadata(std::vector<MetadataRegion>& regions, const DLTensor* tensor) {
      if (!tensor) return;
      regions.push_back(metadata_region_for(std::span(tensor, 1)));
      regions.push_back(metadata_region_for(std::span(tensor->shape, tensor->ndim)));
      if (tensor->strides)
        regions.push_back(metadata_region_for(std::span(tensor->strides, tensor->ndim)));
    }
  }  // namespace
}  // namespace curf::detail
using namespace curf::detail;

extern "C" curf_status curf_angles_to_directions(const DLTensor* angles,
                                                 const DLTensor* directions,
                                                 const DLTensor* validity,
                                                 curf_angle_convention convention,
                                                 cudaStream_t stream,
                                                 curf_error* error) {
  return guard_call("curf_angles_to_directions", error, [&] {
    convert<true>(angles, directions, validity, convention, stream);
  });
}

extern "C" curf_status curf_directions_to_angles(const DLTensor* directions,
                                                 const DLTensor* angles,
                                                 const DLTensor* validity,
                                                 curf_angle_convention convention,
                                                 cudaStream_t stream,
                                                 curf_error* error) {
  return guard_call("curf_directions_to_angles", error, [&] {
    convert<false>(directions, angles, validity, convention, stream);
  });
}

extern "C" curf_status curf_steering_vectors(curf_array_view array,
                                             const DLTensor* directions,
                                             const DLTensor* taper,
                                             const DLTensor* steering,
                                             const DLTensor* validity,
                                             const curf_window_spec* window,
                                             cudaStream_t stream,
                                             curf_error* error) {
  return guard_call("curf_steering_vectors", error, [&] {
    execute_steering(array, directions, taper, steering, validity, window, stream);
  });
}

extern "C" curf_status curf_steering_vectors_requirements(curf_array_view array,
                                                          const DLTensor* directions,
                                                          const DLTensor* taper,
                                                          const curf_window_spec* window,
                                                          curf_steering_requirements* output,
                                                          int64_t* shapes,
                                                          uint64_t capacity,
                                                          curf_error* error) {
  return guard_call("curf_steering_vectors_requirements", error, [&] {
    const auto shape = describe(array, directions, taper, window);
    if (!output || (shapes ? capacity < 3 : capacity != 0))
      throw std::invalid_argument("Steering requirements storage is invalid");
    std::vector<MetadataRegion> borrowed{
        metadata_region_for(std::span(array.positions, array.channels))};
    add_metadata(borrowed, directions);
    add_metadata(borrowed, taper);
    if (window) borrowed.push_back(metadata_region_for(std::span(window, 1)));
    const std::array writable{metadata_region_for(std::span(output, 1)),
                              metadata_region_for(std::span(shapes, shapes ? 3 : 0))};
    check_spatial_metadata(writable, borrowed);
    const std::array steering_shape{shape.rows, shape.channels};
    const std::array validity_shape{shape.rows};
    const auto bits = static_cast<std::uint8_t>(2 * shape.bits);
    const auto bytes = static_cast<std::uint64_t>(bits / 8);
    const auto steering = prepare_tensor_requirements({kDLComplex, bits, 1},
                                                      steering_shape,
                                                      bytes,
                                                      bytes,
                                                      &output->steering,
                                                      shapes,
                                                      shapes ? 2 : 0);
    const auto validity = prepare_tensor_requirements({kDLUInt, 8, 1},
                                                      validity_shape,
                                                      1,
                                                      1,
                                                      &output->validity,
                                                      shapes ? shapes + 2 : nullptr,
                                                      shapes ? 1 : 0);
    steering.publish();
    validity.publish();
  });
}
