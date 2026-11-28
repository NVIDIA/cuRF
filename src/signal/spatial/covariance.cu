// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cuda/std/complex>
#include <numeric>

#include "array_math.hpp"
#include "batched_gemm.cuh"
#include "common/processing/c_api_guard.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/covariance.h"
#include "spatial_common.cuh"

namespace curf::detail {
  namespace {
    using Index = std::int64_t;
    using Shape = std::vector<Index>;
    constexpr int threads = 128;
    constexpr int inline_channels = 256;

    enum class Operation { covariance, smooth, average, absolute, relative };

    using spatial::tensor_role;

    // Host geometry maps.
    struct Geometry {
      std::vector<Index> map;
      std::vector<curf_array_position> positions;
      Index full_first = 1, reduced_first = 1, shifts_first = 1, shifts_second = 1;
      std::uint64_t multiplier = 1;
      bool backward = false;
    };

    Geometry smoothing(curf_array_view array,
                       const Index* subarray_counts,
                       std::uint64_t count,
                       std::uint8_t backward) {
      const auto aperture = classify_array(array);
      const bool line = aperture.description.kind == CURF_APERTURE_ULA;
      if (!aperture.description.kind || !subarray_counts || count != (line ? 1u : 2u) ||
          backward > 1)
        throw std::invalid_argument(
            "Smoothing requires a filled ULA or URA and per-axis subarray_counts");
      const auto m = static_cast<Index>(aperture.description.first_count);
      const auto n = static_cast<Index>(aperture.description.second_count);
      const Index sx = subarray_counts[0], sy = line ? 1 : subarray_counts[1];
      if (sx <= 0 || sx > m || sy <= 0 || sy > n)
        throw std::invalid_argument("Smoothing subarray_counts exceed aperture dimensions");
      Geometry result;
      result.full_first = m;
      result.reduced_first = m - sx + 1;
      result.shifts_first = sx;
      result.shifts_second = sy;
      result.backward = backward;
      result.multiplier = checked_span_multiply(sx * sy, backward ? 2 : 1);
      for (Index y = 0; y < n - sy + 1; ++y)
        for (Index x = 0; x < result.reduced_first; ++x)
          result.positions.push_back(array.positions[aperture.channels[y * m + x]]);
      for (Index channel = 0; channel < static_cast<Index>(array.channels); ++channel)
        if (aperture.channels[channel] != channel) {
          result.map = aperture.channels;
          break;
        }
      return result;
    }

    Geometry mirror(curf_array_view array) {
      validate_array(array);
      const auto point = [&](Index index) {
        const auto p = array.positions[index];
        return std::array{p.x, p.y, p.z};
      };
      auto lo = point(0), hi = lo;
      for (Index i = 1; i < static_cast<Index>(array.channels); ++i) {
        const auto p = point(i);
        for (int dim = 0; dim < 3; ++dim) {
          lo[dim] = std::min(lo[dim], p[dim]);
          hi[dim] = std::max(hi[dim], p[dim]);
        }
      }
      const std::array span{hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
      const auto axis = std::max_element(span.begin(), span.end()) - span.begin();
      const double tolerance = 1e-6 * std::max(span[axis], array.wavelength_m);
      if (!std::isfinite(span[axis])) throw std::invalid_argument("Aperture span overflows");
      std::vector<Index> sorted(array.channels);
      std::iota(sorted.begin(), sorted.end(), Index{0});
      std::sort(sorted.begin(), sorted.end(), [&](Index a, Index b) {
        return point(a)[axis] < point(b)[axis];
      });
      Geometry result;
      result.map.resize(array.channels);
      bool reverse = true;
      for (Index i = 0; i < static_cast<Index>(array.channels); ++i) {
        auto target = point(i);
        for (int dim = 0; dim < 3; ++dim) target[dim] = lo[dim] + (hi[dim] - target[dim]);
        auto it = std::lower_bound(sorted.begin(),
                                   sorted.end(),
                                   target[axis] - tolerance,
                                   [&](Index j, double value) { return point(j)[axis] < value; });
        Index match = -1;
        for (; it != sorted.end() && point(*it)[axis] - target[axis] <= tolerance; ++it) {
          const auto p = point(*it);
          if (std::hypot(p[0] - target[0], p[1] - target[1], p[2] - target[2]) > tolerance)
            continue;
          if (match >= 0) throw std::invalid_argument("Ambiguous aperture mirror pairing");
          match = *it;
        }
        if (match < 0) throw std::invalid_argument("Aperture has no mirror partner");
        result.map[i] = match;
        reverse &= match == static_cast<Index>(array.channels) - 1 - i;
      }
      for (Index i = 0; i < static_cast<Index>(array.channels); ++i)
        if (result.map[result.map[i]] != i)
          throw std::invalid_argument("Aperture mirror pairing is not reciprocal");
      if (reverse) result.map.clear();
      return result;
    }

    // Tensor roles and launch metadata.
    struct Description {
      RuntimeLayout input, mask, rows;
      Shape output, item_shape, status;
      Index items, channels, num_looks, reduced, capacity;
      int bits;
    };

    Description describe(const DLTensor* input,
                         const DLTensor* mask,
                         const DLTensor* rows,
                         Operation op,
                         const Geometry& geometry,
                         bool execution) {
      if (!input || input->ndim < 2 || (input->dtype.bits != 64 && input->dtype.bits != 128))
        throw std::invalid_argument(
            "Expected complex snapshots or covariance with rank at least two");
      const int bits = input->dtype.bits;
      auto in = runtime_layout(input, kDLComplex, bits, execution);
      const auto num_looks = in.shape.back(), channels = in.shape[in.shape.size() - 2];
      if (channels <= 0 || num_looks <= 0 || (op != Operation::covariance && num_looks != channels))
        throw std::invalid_argument("Invalid snapshot or covariance payload shape");
      Shape item_shape(in.shape.begin(), in.shape.end() - 2);
      Shape status = item_shape;
      Index capacity = 1;
      if (rows) {
        if (status.empty()) throw std::invalid_argument("A row axis is required with valid_rows");
        capacity = status.back();
        status.pop_back();
      }
      Shape mask_shape = item_shape;
      mask_shape.push_back(num_looks);
      const int mask_code = mask && mask->dtype.code == kDLBool ? kDLBool : kDLUInt;
      auto mask_layout = tensor_role(mask, mask_shape, mask_code, 8, execution);
      auto row_layout = tensor_role(rows, status, kDLInt, 64, execution, true);
      const Index reduced = op == Operation::smooth ? geometry.positions.size() : channels;
      Shape output = item_shape;
      output.insert(output.end(), {reduced, reduced});
      if (compact_storage_bytes(output, bits / 8) > INT64_MAX)
        throw std::invalid_argument("Spatial output byte size overflows");
      const Index items = in.count ? in.count / channels / num_looks : 0;
      if (rows && compact_storage_bytes(status, 4) > INT64_MAX)
        throw std::invalid_argument("Row status byte size overflows");
      return {std::move(in),
              std::move(mask_layout),
              std::move(row_layout),
              std::move(output),
              std::move(item_shape),
              std::move(status),
              items,
              channels,
              num_looks,
              reduced,
              capacity,
              bits};
    }

    template <class T>
    __device__ T read(RuntimeIndex const& index, Index i) {
      return static_cast<const T*>(index.data)[index.offset(i)];
    }

    template <class T>
    __device__ void write(RuntimeIndex const& index, Index i, T value) {
      static_cast<T*>(index.data)[index.offset(i)] = value;
    }

    using spatial::active_item;

    // Keep the leading batch index separate from affine channel/look addressing.
    struct MatrixIndex {
      RuntimeIndex batch;
      Index row_stride, column_stride;

      template <class T>
      __device__ T* item(Index i) const {
        return static_cast<T*>(batch.data) + batch.offset(i);
      }

      __device__ Index cell(Index row, Index column) const {
        return row * row_stride + column * column_stride;
      }
    };

    MatrixIndex matrix_index(const RuntimeLayout& layout, std::size_t trailing = 2) {
      if (layout.shape.empty()) return {};
      auto batch = runtime_index(layout);
      const auto last = layout.shape.size() - 1;
      const Index column = layout.shape[last] > 1 ? layout.strides[last] : 0;
      const Index row = trailing == 2 && layout.shape[last - 1] > 1 ? layout.strides[last - 1] : 0;
      if (layout.count) batch.rank -= (column != 0) + (row != 0);
      return {batch, row, column};
    }

    struct Tables {
      MatrixIndex input, output, mask;
      RuntimeIndex rows, looks;
      Index items, channels, num_looks, reduced, capacity;
    };

    __global__ void usable_looks(const __grid_constant__ Tables a) {
      __shared__ Index counts[threads];
      for (Index item = blockIdx.x; item < a.items; item += gridDim.x) {
        const bool enabled = active_item(a.rows, item, a.capacity);
        if (!enabled || !a.mask.batch.data) {
          if (threadIdx.x == 0) write(a.looks, item, enabled ? a.num_looks : Index{0});
          continue;
        }
        const auto* mask = a.mask.item<const std::uint8_t>(item);
        Index count = 0;
        for (Index k = threadIdx.x; k < a.num_looks; k += threads)
          count += mask[k * a.mask.column_stride] != 0;
        counts[threadIdx.x] = count;
        for (int stride = threads / 2; stride; stride /= 2) {
          __syncthreads();
          if (threadIdx.x < stride) counts[threadIdx.x] += counts[threadIdx.x + stride];
        }
        if (threadIdx.x == 0) write(a.looks, item, counts[0]);
        __syncthreads();
      }
    }

    constexpr Index tile = 8;

    template <class T>
    __global__ void covariance_kernel(const __grid_constant__ Tables a, Index tiles, Index work) {
      using Complex = cuda::std::complex<T>;
      __shared__ T real[2][tile][tile], imag[2][tile][tile];
      const Index lane = threadIdx.x;
      const Index half = lane / (tile * tile), local = lane % (tile * tile);
      for (Index index = blockIdx.x; index < work; index += gridDim.x) {
        const Index item = index / (tiles * tiles);
        const Index r0 = index / tiles % tiles * tile, c0 = index % tiles * tile;
        if (r0 > c0) continue;
        const Index row = r0 + local / tile, col = c0 + local % tile;
        const Index count = a.mask.batch.data                       ? read<Index>(a.looks, item)
                            : active_item(a.rows, item, a.capacity) ? a.num_looks
                                                                    : 0;
        Complex sum{};
        if (count) {
          // The row and mask checks precede all sample loads.
          const auto* input = a.input.item<const Complex>(item);
          const auto* mask = a.mask.batch.data ? a.mask.item<const std::uint8_t>(item) : nullptr;
          const Index channel = (half ? c0 : r0) + local / tile;
          for (Index k0 = 0; k0 < a.num_looks; k0 += tile) {
            const Index k = k0 + local % tile;
            Complex value{};
            if (k < a.num_looks && channel < a.channels &&
                (!mask || mask[k * a.mask.column_stride]))
              value = input[a.input.cell(channel, k)];
            real[half][local / tile][local % tile] = value.real();
            imag[half][local / tile][local % tile] = value.imag();
            __syncthreads();
            if (half == 0) {
              for (Index j = 0; j < tile; ++j) {
                const Complex x{real[0][local / tile][j], imag[0][local / tile][j]};
                const Complex y{real[1][local % tile][j], imag[1][local % tile][j]};
                sum += x * cuda::std::conj(y);
              }
            }
            __syncthreads();
          }
          sum /= static_cast<T>(count);
        }
        if (half == 0 && row <= col && col < a.channels) {
          if (row == col) sum.imag(T{});
          auto* output = a.output.item<Complex>(item);
          output[a.output.cell(row, col)] = sum;
          if (row != col) output[a.output.cell(col, row)] = cuda::std::conj(sum);
        }
      }
    }

    struct ChannelMap {
      Index channels[inline_channels];
      const Index* staged = nullptr;
      bool mapped = false;
      __device__ Index operator[](Index i) const {
        return !mapped ? i : staged ? staged[i] : channels[i];
      }
    };

    struct Lattice {
      Index full_first, reduced_first, shifts_first, shifts_second;
      bool backward;
    };

    template <class T>
    __global__ void condition_kernel(const __grid_constant__ Tables a,
                                     const __grid_constant__ ChannelMap map,
                                     Lattice lattice,
                                     Operation op,
                                     T scalar,
                                     Index tiles,
                                     Index work) {
      using Complex = cuda::std::complex<T>;
      __shared__ T trace[threads];
      const Index cells = a.reduced * a.reduced;
      for (Index index = blockIdx.x; index < work; index += gridDim.x) {
        const Index item = index / tiles;
        const bool enabled = active_item(a.rows, item, a.capacity);
        const auto* input = enabled ? a.input.item<const Complex>(item) : nullptr;
        auto* output = a.output.item<Complex>(item);
        T delta = scalar;
        if (op == Operation::relative && scalar != T{}) {
          T sum{};
          if (enabled)
            for (Index c = threadIdx.x; c < a.channels; c += threads)
              sum += input[a.input.cell(c, c)].real();
          trace[threadIdx.x] = sum;
          for (int stride = threads / 2; stride; stride /= 2) {
            __syncthreads();
            if (threadIdx.x < stride) trace[threadIdx.x] += trace[threadIdx.x + stride];
          }
          __syncthreads();
          delta = scalar * (trace[0] / static_cast<T>(a.channels));
        }
        const Index p = index % tiles * threads + threadIdx.x;
        if (p < cells) {
          const Index r = p / a.reduced, c = p % a.reduced;
          Complex value{};
          if (enabled) {
            if (op == Operation::smooth) {
              const auto lattice_offset = [&](Index i) {
                return i / lattice.reduced_first * lattice.full_first + i % lattice.reduced_first;
              };
              const Index r0 = lattice_offset(r), c0 = lattice_offset(c);
              const Index rb = lattice_offset(a.reduced - 1 - r);
              const Index cb = lattice_offset(a.reduced - 1 - c);
              for (Index y = 0; y < lattice.shifts_second; ++y)
                for (Index x = 0; x < lattice.shifts_first; ++x) {
                  const Index origin = y * lattice.full_first + x;
                  value += input[a.input.cell(map[origin + r0], map[origin + c0])];
                  if (lattice.backward)
                    value +=
                        cuda::std::conj(input[a.input.cell(map[origin + rb], map[origin + cb])]);
                }
              value /= static_cast<T>(lattice.shifts_first * lattice.shifts_second) *
                       (lattice.backward ? T{2} : T{1});
            } else {
              value = input[a.input.cell(r, c)];
              if (op == Operation::average) {
                const auto r2 = map.mapped ? map[r] : a.channels - 1 - r;
                const auto c2 = map.mapped ? map[c] : a.channels - 1 - c;
                value = value * T{0.5} + T{0.5} * cuda::std::conj(input[a.input.cell(r2, c2)]);
              } else if (r == c && delta != T{}) {
                value.real(value.real() + delta);
              }
            }
          }
          output[a.output.cell(r, c)] = value;
        }
        __syncthreads();
      }
    }

    unsigned blocks(Index count) { return static_cast<unsigned>(std::min<Index>(count, 65535)); }

    template <class T>
    __global__ void hermitian(const __grid_constant__ Tables a, Index tiles, Index work) {
      using Complex = cuda::std::complex<T>;
      const Index cells = a.channels * a.channels;
      for (Index index = blockIdx.x; index < work; index += gridDim.x) {
        auto* output = a.output.item<Complex>(index / tiles);
        const Index cell = index % tiles * threads + threadIdx.x;
        if (cell >= cells) continue;
        const Index row = cell / a.channels, col = cell % a.channels;
        if (row < col) continue;
        const auto value = output[a.output.cell(col, row)];
        output[a.output.cell(row, col)] =
            row == col ? Complex{value.real(), T{}} : cuda::std::conj(value);
      }
    }

    template <class T>
    bool dense_covariance(const Description& d,
                          const RuntimeLayout& out,
                          const Tables& tables,
                          cudaStream_t stream) {
      // The GB10 crossover favors the general kernel on small FP64 batches.
      if constexpr (sizeof(T) == sizeof(double))
        if (d.channels < 64 || d.items < 8) return false;
      if (d.mask.data || d.rows.data || d.channels < 32 || d.num_looks < 64 ||
          d.num_looks > INT_MAX || d.channels > INT_MAX || d.items > INT_MAX ||
          !d.input.is_compact() || !out.is_compact())
        return false;
      cudaStreamCaptureStatus capture{};
      cuda_check(cudaStreamIsCapturing(stream, &capture));
      if (capture != cudaStreamCaptureStatusNone) return false;

      using Gemm = spatial::ZeroWorkspaceBatchedGemm<T>;
      const auto items = static_cast<int>(d.items);
      // Compute X times its conjugate transpose using row-major layouts.
      const spatial::BatchedGemmMatrix input = Gemm::matrix(d.channels,
                                                            d.num_looks,
                                                            d.num_looks,
                                                            d.channels * d.num_looks,
                                                            items,
                                                            CUBLASLT_ORDER_ROW);
      const spatial::BatchedGemmMatrix output = Gemm::matrix(d.channels,
                                                             d.channels,
                                                             d.channels,
                                                             d.channels * d.channels,
                                                             items,
                                                             CUBLASLT_ORDER_ROW);
      std::optional<Gemm> gemm = Gemm::select(resource_cache().device().blas(),
                                              CUBLAS_OP_C,
                                              input,
                                              input,
                                              output,
                                              d.input.data,
                                              d.input.data,
                                              out.data);
      if (!gemm) return false;
      gemm->submit(d.input.data,
                   d.input.data,
                   out.data,
                   T{1} / static_cast<T>(d.num_looks),
                   stream);
      const Index tiles = 1 + (d.channels * d.channels - 1) / threads;
      const Index work = d.items * tiles;
      hermitian<T><<<blocks(work), threads, 0, stream>>>(tables, tiles, work);
      cuda_check(cudaGetLastError());
      return true;
    }

    void check_controls(Operation op, double scalar, int bits) {
      if ((op == Operation::absolute || op == Operation::relative) &&
          (!std::isfinite(scalar) || scalar < 0 ||
           (bits == 64 && scalar > std::numeric_limits<float>::max())))
        throw std::invalid_argument(
            "Loading requires a finite nonnegative scalar in output precision");
    }

    template <class T>
    void submit(const Description& d,
                const RuntimeLayout& out,
                const Tables& tables,
                const Geometry& geometry,
                Operation op,
                double scalar,
                cudaStream_t stream) {
      if (op == Operation::covariance) {
        if (tables.looks.data && tables.mask.batch.data) {
          usable_looks<<<blocks(d.items), threads, 0, stream>>>(tables);
          cuda_check(cudaGetLastError());
        }
        if (!dense_covariance<T>(d, out, tables, stream)) {
          const Index tiles = 1 + (d.channels - 1) / tile;
          const Index work = d.items * tiles * tiles;
          covariance_kernel<T><<<blocks(work), threads, 0, stream>>>(tables, tiles, work);
          cuda_check(cudaGetLastError());
        }
        if (tables.looks.data && !tables.mask.batch.data) {
          usable_looks<<<blocks(d.items), threads, 0, stream>>>(tables);
          cuda_check(cudaGetLastError());
        }
        return;
      }
      ChannelMap map{};
      map.mapped = !geometry.map.empty();
      const Lattice lattice{geometry.full_first,
                            geometry.reduced_first,
                            geometry.shifts_first,
                            geometry.shifts_second,
                            geometry.backward};
      const Index tiles = 1 + (d.reduced * d.reduced - 1) / threads;
      const Index work = d.items * tiles;
      const auto launch = [&] {
        condition_kernel<T><<<blocks(work), threads, 0, stream>>>(tables,
                                                                  map,
                                                                  lattice,
                                                                  op,
                                                                  static_cast<T>(scalar),
                                                                  tiles,
                                                                  work);
        cuda_check(cudaGetLastError());
      };
      if (geometry.map.size() <= inline_channels) {
        std::copy(geometry.map.begin(), geometry.map.end(), map.channels);
        launch();
        return;
      }
      const cudaMemPool_t pool = current_device_pool();
      const auto bytes = geometry.map.size() * sizeof(Index);
      AsyncMemory memory(bytes, pool, stream);
      try {
        cuda_check(cudaMemcpyAsync(memory.data,
                                   geometry.map.data(),
                                   bytes,
                                   cudaMemcpyHostToDevice,
                                   stream));
        cuda_check(cudaStreamSynchronize(stream));
      } catch (...) {
        static_cast<void>(cudaStreamSynchronize(stream));
        throw;
      }
      map.staged = static_cast<const Index*>(memory.data);
      launch();
      memory.release();
    }

    void execute(const DLTensor* input,
                 const DLTensor* mask,
                 const DLTensor* rows,
                 const DLTensor* output,
                 const DLTensor* looks,
                 const DLTensor* status,
                 const Geometry& geometry,
                 Index channels,
                 Operation op,
                 double scalar,
                 cudaStream_t stream) {
      if (!input || !output || (mask && !looks) || bool(rows) != bool(status))
        throw std::invalid_argument(
            "Spatial statistics input and required outputs must be supplied");
      check_controls(op, scalar, input->dtype.bits);
      check_stream_context(stream);
      if (geometry.map.size() > inline_channels) reject_capture(stream);
      const auto d = describe(input, mask, rows, op, geometry, true);
      if (channels && d.channels != channels)
        throw std::invalid_argument("Array geometry and covariance channel count disagree");
      const auto out = tensor_role(output, d.output, kDLComplex, d.bits, true);
      const auto counts = tensor_role(looks, d.item_shape, kDLInt, 64, true);
      const auto flags = tensor_role(status, d.status, kDLUInt, 32, true, true);
      const std::array writable{out.region, counts.region, flags.region};
      const std::array borrowed{d.input.region, d.mask.region, d.rows.region};
      check_spatial_metadata(writable, borrowed);
      const Tables tables{matrix_index(d.input),
                          matrix_index(out),
                          matrix_index(d.mask, 1),
                          runtime_index(d.rows),
                          runtime_index(counts),
                          d.items,
                          d.channels,
                          d.num_looks,
                          d.reduced,
                          d.capacity};
      if (flags.count) {
        spatial::validate_row_counts(d.rows, flags, d.capacity, stream);
      }
      if (!d.items) return;
      if (d.bits == 64)
        submit<float>(d, out, tables, geometry, op, scalar, stream);
      else
        submit<double>(d, out, tables, geometry, op, scalar, stream);
    }

    // Host-only sizing and atomic metadata publication.
    template <class Requirements>
    void requirements(const DLTensor* input,
                      const DLTensor* mask,
                      const DLTensor* rows,
                      bool looks,
                      const Geometry& geometry,
                      curf_array_view array,
                      std::span<const Index> subarray_counts,
                      Operation op,
                      double scalar,
                      Requirements* result,
                      Index* shapes,
                      std::uint64_t capacity,
                      curf_array_position* positions,
                      std::uint64_t position_capacity,
                      std::uint64_t* channels,
                      std::uint64_t* multiplier) {
      const auto d = describe(input, mask, rows, op, geometry, false);
      check_controls(op, scalar, d.bits);
      if (array.channels && d.channels != static_cast<Index>(array.channels))
        throw std::invalid_argument("Array geometry and covariance channel count disagree");
      const auto rank =
          d.output.size() + (looks ? d.item_shape.size() : 0) + (rows ? d.status.size() : 0);
      if (!result || (shapes ? capacity < rank : capacity != 0) ||
          (op == Operation::smooth && (!channels || !multiplier)) ||
          (positions ? position_capacity < geometry.positions.size() : position_capacity != 0))
        throw std::invalid_argument("Invalid spatial requirements destination or capacity");
      const std::size_t position_count = geometry.positions.size();
      std::vector<MetadataRegion> borrowed{
          metadata_region_for(std::span(array.positions, array.channels)),
          metadata_region_for(subarray_counts)};
      for (const auto* tensor : {input, mask, rows})
        spatial::append_tensor_metadata(borrowed, tensor);
      const std::array writable{
          metadata_region_for(std::span(result, 1)),
          metadata_region_for(std::span(shapes, shapes ? rank : 0)),
          metadata_region_for(std::span(positions, positions ? position_count : 0)),
          metadata_region_for(std::span(channels, channels ? 1 : 0)),
          metadata_region_for(std::span(multiplier, multiplier ? 1 : 0))};
      check_spatial_metadata(writable, borrowed);
      Requirements value{};
      const auto record = [](std::span<const Index> shape, std::uint8_t code, std::uint8_t bits) {
        return spatial::compact_requirement(shape, {code, bits, 1});
      };
      value.output = record(d.output, kDLComplex, d.bits);
      if constexpr (std::is_same_v<Requirements, curf_covariance_requirements_result>) {
        if (looks) {
          value.look_counts = record(d.item_shape, kDLInt, 64);
          value.flags |= CURF_COVARIANCE_HAS_LOOK_COUNTS;
        }
        if (rows) value.row_status = record(d.status, kDLUInt, 32);
      } else {
        if (rows) value.validation_status = record(d.status, kDLUInt, 32);
      }
      if (rows) value.flags |= CURF_REQUIREMENTS_HAS_VALIDATION_STATUS;
      if (shapes) {
        auto* next = std::copy(d.output.begin(), d.output.end(), shapes);
        if (looks) next = std::copy(d.item_shape.begin(), d.item_shape.end(), next);
        if (rows) std::copy(d.status.begin(), d.status.end(), next);
      }
      if (positions) std::copy(geometry.positions.begin(), geometry.positions.end(), positions);
      if (channels) *channels = position_count;
      if (multiplier) *multiplier = geometry.multiplier;
      *result = value;
    }

  }  // namespace
}  // namespace curf::detail

using namespace curf::detail;

extern "C" curf_status curf_covariance(const DLTensor* input,
                                       const DLTensor* mask,
                                       const DLTensor* valid_rows,
                                       const DLTensor* output,
                                       const DLTensor* look_counts,
                                       const DLTensor* row_status,
                                       cudaStream_t stream,
                                       curf_error* error) {
  return guard_call("curf_covariance", error, [&] {
    execute(input,
            mask,
            valid_rows,
            output,
            look_counts,
            row_status,
            {},
            0,
            Operation::covariance,
            0,
            stream);
  });
}

extern "C" curf_status curf_covariance_requirements(const DLTensor* input,
                                                    const DLTensor* mask,
                                                    uint8_t report_look_counts,
                                                    const DLTensor* valid_rows,
                                                    curf_covariance_requirements_result* result,
                                                    int64_t* shapes,
                                                    uint64_t shape_capacity,
                                                    curf_error* error) {
  return guard_call("curf_covariance_requirements", error, [&] {
    if (report_look_counts > 1) throw std::invalid_argument("Invalid look-count output flag");
    requirements(input,
                 mask,
                 valid_rows,
                 mask || report_look_counts,
                 {},
                 {},
                 {},
                 Operation::covariance,
                 0,
                 result,
                 shapes,
                 shape_capacity,
                 nullptr,
                 0,
                 nullptr,
                 nullptr);
  });
}

extern "C" curf_status curf_spatial_smoothing(const DLTensor* input,
                                              curf_array_view array,
                                              const DLTensor* valid_rows,
                                              const DLTensor* output,
                                              const DLTensor* row_status,
                                              const int64_t* subarray_counts,
                                              uint64_t axis_count,
                                              uint8_t forward_backward,
                                              cudaStream_t stream,
                                              curf_error* error) {
  return guard_call("curf_spatial_smoothing", error, [&] {
    const auto geometry = smoothing(array, subarray_counts, axis_count, forward_backward);
    execute(input,
            nullptr,
            valid_rows,
            output,
            nullptr,
            row_status,
            geometry,
            array.channels,
            Operation::smooth,
            0,
            stream);
  });
}

extern "C" curf_status curf_spatial_smoothing_requirements(const DLTensor* input,
                                                           curf_array_view array,
                                                           const DLTensor* valid_rows,
                                                           const int64_t* subarray_counts,
                                                           uint64_t axis_count,
                                                           uint8_t forward_backward,
                                                           curf_processing_requirements* result,
                                                           int64_t* shapes,
                                                           uint64_t shape_capacity,
                                                           curf_array_position* positions,
                                                           uint64_t position_capacity,
                                                           uint64_t* channels,
                                                           uint64_t* nominal_multiplier,
                                                           curf_error* error) {
  return guard_call("curf_spatial_smoothing_requirements", error, [&] {
    const auto geometry = smoothing(array, subarray_counts, axis_count, forward_backward);
    requirements(input,
                 nullptr,
                 valid_rows,
                 false,
                 geometry,
                 array,
                 std::span(subarray_counts, axis_count),
                 Operation::smooth,
                 0,
                 result,
                 shapes,
                 shape_capacity,
                 positions,
                 position_capacity,
                 channels,
                 nominal_multiplier);
  });
}

extern "C" curf_status curf_forward_backward_average(const DLTensor* input,
                                                     curf_array_view array,
                                                     const DLTensor* valid_rows,
                                                     const DLTensor* output,
                                                     const DLTensor* row_status,
                                                     cudaStream_t stream,
                                                     curf_error* error) {
  return guard_call("curf_forward_backward_average", error, [&] {
    const auto geometry = mirror(array);
    execute(input,
            nullptr,
            valid_rows,
            output,
            nullptr,
            row_status,
            geometry,
            array.channels,
            Operation::average,
            0,
            stream);
  });
}

extern "C" curf_status curf_forward_backward_average_requirements(
    const DLTensor* input,
    curf_array_view array,
    const DLTensor* valid_rows,
    curf_processing_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_forward_backward_average_requirements", error, [&] {
    const auto geometry = mirror(array);
    requirements(input,
                 nullptr,
                 valid_rows,
                 false,
                 geometry,
                 array,
                 {},
                 Operation::average,
                 0,
                 result,
                 shapes,
                 shape_capacity,
                 nullptr,
                 0,
                 nullptr,
                 nullptr);
  });
}

extern "C" curf_status curf_diagonal_load_absolute(const DLTensor* input,
                                                   const DLTensor* valid_rows,
                                                   const DLTensor* output,
                                                   const DLTensor* row_status,
                                                   double delta,
                                                   cudaStream_t stream,
                                                   curf_error* error) {
  return guard_call("curf_diagonal_load_absolute", error, [&] {
    execute(input,
            nullptr,
            valid_rows,
            output,
            nullptr,
            row_status,
            {},
            0,
            Operation::absolute,
            delta,
            stream);
  });
}

extern "C" curf_status curf_diagonal_load_absolute_requirements(
    const DLTensor* input,
    const DLTensor* valid_rows,
    double delta,
    curf_processing_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_diagonal_load_absolute_requirements", error, [&] {
    requirements(input,
                 nullptr,
                 valid_rows,
                 false,
                 {},
                 {},
                 {},
                 Operation::absolute,
                 delta,
                 result,
                 shapes,
                 shape_capacity,
                 nullptr,
                 0,
                 nullptr,
                 nullptr);
  });
}

extern "C" curf_status curf_diagonal_load_relative(const DLTensor* input,
                                                   const DLTensor* valid_rows,
                                                   const DLTensor* output,
                                                   const DLTensor* row_status,
                                                   double alpha,
                                                   cudaStream_t stream,
                                                   curf_error* error) {
  return guard_call("curf_diagonal_load_relative", error, [&] {
    execute(input,
            nullptr,
            valid_rows,
            output,
            nullptr,
            row_status,
            {},
            0,
            Operation::relative,
            alpha,
            stream);
  });
}

extern "C" curf_status curf_diagonal_load_relative_requirements(
    const DLTensor* input,
    const DLTensor* valid_rows,
    double alpha,
    curf_processing_requirements* result,
    int64_t* shapes,
    uint64_t shape_capacity,
    curf_error* error) {
  return guard_call("curf_diagonal_load_relative_requirements", error, [&] {
    requirements(input,
                 nullptr,
                 valid_rows,
                 false,
                 {},
                 {},
                 {},
                 Operation::relative,
                 alpha,
                 result,
                 shapes,
                 shape_capacity,
                 nullptr,
                 0,
                 nullptr,
                 nullptr);
  });
}
