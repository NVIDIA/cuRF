// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace curf::detail::beamforming {
  // RuntimeIndex handles only logical-to-physical addressing. Scale and item
  // pairing are explicit in the kernels, including zero and inactive rows.
  template <class T>
  __device__ T read(const RuntimeIndex& i, Index offset) {
    return static_cast<const T*>(i.data)[i.offset(offset)];
  }

  template <class T>
  __device__ void write(const RuntimeIndex& i, Index offset, T value) {
    static_cast<T*>(i.data)[i.offset(offset)] = value;
  }

  __device__ bool active(const RuntimeIndex& rows, Index item, Index capacity) {
    if (!rows.data) return true;
    const auto n = read<Index>(rows, item / capacity);
    return n <= capacity && item % capacity < n;
  }

  __global__ void validate_rows(const __grid_constant__ RuntimeIndex rows,
                                const __grid_constant__ RuntimeIndex status,
                                Index count,
                                Index capacity) {
    for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<Index>(gridDim.x) * blockDim.x) {
      const auto n = read<Index>(rows, i);
      write(status,
            i,
            n < 0 || n > capacity ? CURF_ROW_COUNT_STATUS_INVALID_COUNT
                                  : CURF_ROW_COUNT_STATUS_SUCCESS);
    }
  }

  struct MatrixIndex {
    RuntimeIndex batch;
    Index row, column;
    template <class T>
    __device__ const T* item(Index i) const {
      return static_cast<const T*>(batch.data) + batch.offset(i);
    }
  };

  MatrixIndex matrix_index(const RuntimeLayout& layout, bool vector = false) {
    if (layout.shape.empty()) return {};
    auto prefix = runtime_index(layout);
    const auto axis = layout.shape.size() - 1;
    const Index column = layout.shape[axis] > 1 ? layout.strides[axis] : 0;
    const Index row = !vector && layout.shape[axis - 1] > 1 ? layout.strides[axis - 1] : 0;
    if (layout.count) prefix.rank -= (column != 0) + (row != 0);
    return {prefix, row, column};
  }

  struct Response {
    MatrixIndex weights;
    RuntimeIndex validity;
    bool per_item, item_validity;

    __device__ bool valid(Index item, Index q, Index beams) const {
      return !validity.data || read<std::uint8_t>(validity, item_validity ? item * beams + q : q);
    }

    template <class T>
    __device__ const Complex<T>* at(Index item, Index q) const {
      return weights.item<Complex<T>>(per_item ? item : 0) + q * weights.row;
    }
  };

  Response response(const Description& d) {
    return {matrix_index(d.steering),
            runtime_index(d.directions),
            d.item_steering,
            d.item_validity};
  }

  struct Samples {
    RuntimeIndex input, output, rows;
    MatrixIndex weights;
    Index channels, beams, payload, capacity, channel_stride;
    bool per_item;
  };

  template <class T>
  __global__ void contract(const __grid_constant__ Samples a, Index work) {
    for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < work;
         i += static_cast<Index>(gridDim.x) * blockDim.x) {
      const Index item = i / (a.beams * a.payload);
      const Index q = i / a.payload % a.beams;
      Complex<T> sum{};
      if (active(a.rows, item, a.capacity)) {
        const auto* weights = a.weights.item<Complex<T>>(a.per_item ? item : 0) + q * a.weights.row;
        const auto* samples = static_cast<const Complex<T>*>(a.input.data) +
                              a.input.offset(item * a.channels * a.payload + i % a.payload);
        for (Index c = 0; c < a.channels; ++c)
          sum += cuda::std::conj(weights[c * a.weights.column]) * samples[c * a.channel_stride];
      }
      write(a.output, i, sum);
    }
  }

  __global__ void count_looks(const __grid_constant__ MatrixIndex mask,
                              const __grid_constant__ RuntimeIndex rows,
                              const __grid_constant__ RuntimeIndex looks,
                              Index items,
                              Index payload,
                              Index capacity) {
    __shared__ Index count[threads];
    for (Index item = blockIdx.x; item < items; item += gridDim.x) {
      const bool enabled = active(rows, item, capacity);
      if (!enabled || !mask.batch.data) {
        if (threadIdx.x == 0) write(looks, item, enabled ? payload : Index{0});
        continue;
      }
      const auto* valid = mask.item<std::uint8_t>(item);
      Index local = 0;
      for (Index k = threadIdx.x; k < payload; k += threads) local += valid[k * mask.column] != 0;
      count[threadIdx.x] = local;
      for (int width = threads / 2; width; width /= 2) {
        __syncthreads();
        if (threadIdx.x < width) count[threadIdx.x] += count[threadIdx.x + width];
      }
      if (threadIdx.x == 0) write(looks, item, count[0]);
      __syncthreads();
    }
  }

  struct Bartlett {
    MatrixIndex data, mask;
    Response steering;
    RuntimeIndex rows, spectrum, looks;
    Index items, channels, beams, payload, capacity;
  };

  template <class T, bool Snapshots>
  __global__ void bartlett(const __grid_constant__ Bartlett e) {
    for (Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x; i < e.items * e.beams;
         i += static_cast<Index>(gridDim.x) * blockDim.x) {
      const Index item = i / e.beams, q = i % e.beams;
      T power{};
      if (active(e.rows, item, e.capacity) && e.steering.valid(item, q, e.beams)) {
        const auto* a = e.steering.at<T>(item, q);
        const auto* x = e.data.item<Complex<T>>(item);
        const Index stride = e.steering.weights.column;
        if constexpr (Snapshots) {
          const auto* mask = e.mask.batch.data ? e.mask.item<std::uint8_t>(item) : nullptr;
          const Index count = mask ? read<Index>(e.looks, item) : e.payload;
          if (count) {
            for (Index k = 0; k < e.payload; ++k) {
              if (mask && !mask[k * e.mask.column]) continue;
              Complex<T> projection{};
              for (Index c = 0; c < e.channels; ++c)
                projection +=
                    cuda::std::conj(a[c * stride]) * x[c * e.data.row + k * e.data.column];
              power += cuda::std::norm(projection);
            }
            power /= static_cast<T>(count);
          }
        } else {
          for (Index r = 0; r < e.channels; ++r) {
            Complex<T> row{};
            for (Index c = 0; c < e.channels; ++c)
              row += x[r * e.data.row + c * e.data.column] * a[c * stride];
            power += (cuda::std::conj(a[r * stride]) * row).real();
          }
        }
      }
      write(e.spectrum, i, power);
    }
  }

  template <class T>
  __device__ bool finite(Complex<T> x) {
    return std::isfinite(x.real()) && std::isfinite(x.imag());
  }

  template <class T>
  __global__ void factor(const __grid_constant__ MatrixIndex input,
                         const __grid_constant__ RuntimeIndex rows,
                         const __grid_constant__ RuntimeIndex looks,
                         Complex<T>* factors,
                         std::uint32_t* status,
                         Index items,
                         Index channels,
                         Index capacity) {
    __shared__ int invalid;
    __shared__ T root;
    const Index cells = channels * channels;
    for (Index item = blockIdx.x; item < items; item += gridDim.x) {
      if (!active(rows, item, capacity)) {
        if (!threadIdx.x) status[item] = CURF_MVDR_INACTIVE;
        continue;
      }
      if (looks.data) {
        const auto usable = read<Index>(looks, item);
        if (usable < channels) {
          if (!threadIdx.x)
            status[item] = usable ? CURF_MVDR_INVALID_COVARIANCE : CURF_MVDR_NO_LOOKS;
          continue;
        }
      }
      const auto* covariance = input.item<Complex<T>>(item);
      const Index base = item * cells;
      auto* lower = factors + base;
      if (!threadIdx.x) invalid = 0;
      __syncthreads();
      for (Index c = 0; c < channels; ++c) {
        if (!threadIdx.x) {
          const auto x = covariance[c * (input.row + input.column)];
          T pivot = x.real();
          for (Index k = 0; k < c; ++k) pivot -= cuda::std::norm(lower[c * channels + k]);
          constexpr T tolerance = T{64} * cuda::std::numeric_limits<T>::epsilon();
          if (!finite(x) || !(x.real() > T{}) || std::abs(x.imag()) > tolerance * x.real() ||
              !std::isfinite(pivot) || !(pivot > tolerance * x.real())) {
            invalid = 1;
          } else {
            root = std::sqrt(pivot);
            lower[c * channels + c] = {root, T{}};
          }
        }
        __syncthreads();
        const bool bad_pivot = invalid;
        __syncthreads();
        if (bad_pivot) break;
        for (Index r = c + 1 + threadIdx.x; r < channels; r += threads) {
          auto x = covariance[r * input.row + c * input.column];
          const auto upper = covariance[c * input.row + r * input.column];
          constexpr T tolerance = T{64} * cuda::std::numeric_limits<T>::epsilon();
          const auto amplitude = [](Complex<T> z) {
            return std::fmax(std::abs(z.real()), std::abs(z.imag()));
          };
          const T scale = std::fmax(amplitude(x), amplitude(upper));
          if (!finite(x) || !finite(upper) ||
              amplitude(x - cuda::std::conj(upper)) > tolerance * scale) {
            atomicExch(&invalid, 1);
            continue;
          }
          for (Index k = 0; k < c; ++k)
            x -= lower[r * channels + k] * cuda::std::conj(lower[c * channels + k]);
          lower[r * channels + c] = x / root;
        }
        __syncthreads();
        const bool bad_column = invalid;
        __syncthreads();
        if (bad_column) break;
      }
      if (!threadIdx.x) status[item] = invalid ? CURF_MVDR_INVALID_COVARIANCE : CURF_MVDR_SUCCESS;
      __syncthreads();
    }
  }

  struct Mvdr {
    Response steering;
    RuntimeIndex weights, spectrum, status;
    Index items, channels, beams;
  };

  // Each thread owns one solve vector. Channel-major scratch coalesces
  // loads and stores across a warp of independent directions.
  template <class T>
  __global__ void mvdr(const __grid_constant__ Mvdr e,
                       const Complex<T>* factors,
                       const std::uint32_t* factor_status,
                       Complex<T>* scratch,
                       Index slots) {
    const Index lane = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    const Index step = static_cast<Index>(gridDim.x) * blockDim.x;
    for (Index i = lane; i < e.items * e.beams; i += step) {
      const Index item = i / e.beams, q = i % e.beams;
      auto status = factor_status[item];
      T power{};
      const auto b = [&](Index c) -> Complex<T>& { return scratch[c * slots + lane]; };
      if (!status && !e.steering.valid(item, q, e.beams)) status = CURF_MVDR_INVALID_DIRECTION;
      if (!status) {
        const auto* lower = factors + item * e.channels * e.channels;
        const auto* a = e.steering.at<T>(item, q);
        T denominator{};
        for (Index r = 0; r < e.channels; ++r) {
          auto value = a[r * e.steering.weights.column];
          for (Index c = 0; c < r; ++c) value -= lower[r * e.channels + c] * b(c);
          b(r) = value / lower[r * e.channels + r].real();
          denominator += cuda::std::norm(b(r));
        }
        if (denominator > T{} && std::isfinite(denominator)) power = T{1} / denominator;
        if (!(power > T{}) || !std::isfinite(power)) status = CURF_MVDR_INVALID_DIRECTION;
        if (!status && e.weights.data) {
          for (Index r = e.channels; r-- > 0;) {
            auto value = b(r);
            for (Index c = r + 1; c < e.channels; ++c)
              value -= cuda::std::conj(lower[c * e.channels + r]) * b(c);
            b(r) = value / lower[r * e.channels + r].real();
            if (!finite(b(r) * power)) status = CURF_MVDR_INVALID_DIRECTION;
          }
        }
      }
      if (e.weights.data)
        for (Index c = 0; c < e.channels; ++c)
          write(e.weights, i * e.channels + c, status ? Complex<T>{} : b(c) * power);
      if (e.spectrum.data) write(e.spectrum, i, status ? T{} : power);
      write(e.status, i, status);
    }
  }

}  // namespace curf::detail::beamforming
