// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Explicit centered DDM transforms.
 */
#include <array>
#include <complex>
#include <cuda/std/complex>
#include <curf_internal/zadoff_chu.hpp>
#include <numeric>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/runtime_layout.hpp"
#include "ddm_math.cuh"

namespace curf::detail {
  namespace {
    using Shape = std::vector<std::int64_t>;
    template <typename T>
    using Complex = cuda::std::complex<T>;

    RuntimeLayout complex_layout(const DLTensor* tensor, bool execute) {
      if (!tensor || (tensor->dtype.bits != 64 && tensor->dtype.bits != 128))
        throw std::invalid_argument("DDM requires complex float or double");
      return runtime_layout(tensor, kDLComplex, tensor->dtype.bits, execute);
    }

    int axis_index(int axis, int rank) {
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) throw std::invalid_argument("Invalid DDM axis");
      return axis;
    }

    void move_axis_to_end(RuntimeLayout& layout, int axis) {
      std::rotate(layout.shape.begin() + axis, layout.shape.begin() + axis + 1, layout.shape.end());
      std::rotate(layout.strides.begin() + axis,
                  layout.strides.begin() + axis + 1,
                  layout.strides.end());
    }

    struct DenseLayout {
      RuntimeLayout input;
      Shape shape;
      std::int64_t doppler;
      std::int64_t rx;
      int output_doppler;
      int output_tx;
    };

    DenseLayout describe(const DLTensor* input,
                         int doppler,
                         int other,
                         std::int64_t tx,
                         std::int64_t width,
                         bool fold,
                         bool execute) {
      auto source = complex_layout(input, execute);
      doppler = axis_index(doppler, input->ndim);
      other = axis_index(other, input->ndim + (fold ? 0 : 1));
      const std::int64_t d = source.shape[doppler];
      if (d <= 0 || tx <= 0 || width <= 0 ||
          (fold && (doppler == other || source.shape[other] < 1)))
        throw std::invalid_argument("DDM axis extents are invalid");
      const std::int64_t rx = fold ? source.shape[other] : 1;
      Shape shape = source.shape;
      shape[doppler] = width;
      if (fold) {
        shape.erase(shape.begin() + other);
        move_axis_to_end(source, other);
        doppler -= other < doppler;
        move_axis_to_end(source, doppler);
      } else {
        shape.insert(shape.begin() + other, tx);
        move_axis_to_end(source, doppler);
        doppler += other <= doppler;
      }
      return {std::move(source), std::move(shape), d, rx, doppler, other};
    }

    void disjoint(const RuntimeLayout& a, const RuntimeLayout& b) {
      if (metadata_regions_overlap(a.region, b.region))
        throw std::invalid_argument("DDM tensor storage overlaps");
    }

    RuntimeLayout output_layout(const DLTensor* output,
                                const DenseLayout& layout,
                                int code,
                                int bits,
                                bool fold) {
      auto out = runtime_layout(output, code, bits);
      if (out.shape != layout.shape) throw std::invalid_argument("DDM output shape differs");
      disjoint(out, layout.input);
      move_axis_to_end(out, layout.output_doppler);
      if (!fold) {
        const int tx_axis = layout.output_tx - (layout.output_doppler < layout.output_tx);
        // Order the internal logical iteration as independent axes, TX, Doppler.
        std::rotate(out.shape.begin() + tx_axis,
                    out.shape.begin() + tx_axis + 1,
                    out.shape.end() - 1);
        std::rotate(out.strides.begin() + tx_axis,
                    out.strides.begin() + tx_axis + 1,
                    out.strides.end() - 1);
      }
      return out;
    }

    void upload(void* destination, const void* source, std::size_t bytes, cudaStream_t stream) {
      try {
        cuda_check(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, stream));
        cuda_check(cudaStreamSynchronize(stream));
      } catch (...) {
        (void)cudaStreamSynchronize(stream);
        throw;
      }
    }

    unsigned ddm_blocks(std::int64_t count) {
      return static_cast<unsigned>(std::min<std::int64_t>(65535, (count - 1) / 256 + 1));
    }

    template <typename T, bool Fold, typename Map>
    __global__ void band_transform(const __grid_constant__ RuntimeIndex in,
                                   const __grid_constant__ RuntimeIndex out,
                                   const Complex<T>* initial,
                                   std::int64_t initial_stride,
                                   const __grid_constant__ Map band,
                                   std::int64_t tx,
                                   std::int64_t rx,
                                   std::int64_t d,
                                   std::int64_t w,
                                   std::int64_t count) {
      const auto* input = static_cast<const Complex<T>*>(in.data);
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
           i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t bin = i % w;
        if constexpr (Fold) {
          T sum = 0;
          for (std::int64_t r = 0; r < rx; ++r)
            for (std::int64_t m = 0; m < tx; ++m) {
              const std::int64_t source = (i / w * rx + r) * d + ddm_source_bin(m, tx, d, w, bin);
              sum += cuda::std::norm(input[in.offset(source)]);
            }
          static_cast<T*>(out.data)[out.offset(i)] = sum;
        } else {
          const std::int64_t m = i / w % tx;
          const std::int64_t source = i / w / tx * d + ddm_source_bin(band[m], tx, d, w, bin);
          Complex<T> sample = input[in.offset(source)];
          if (initial) sample *= cuda::std::conj(initial[m * initial_stride]);
          static_cast<Complex<T>*>(out.data)[out.offset(i)] = sample;
        }
      }
    }

    template <typename T, bool Fold>
    void band_execute(const DenseLayout& layout,
                      const RuntimeLayout& out,
                      const RuntimeLayout& initial,
                      const DdmBands& bands,
                      cudaStream_t stream) {
      const auto tx = static_cast<std::int64_t>(bands.band_by_tx.size());
      const auto submit = [&](auto map) {
        band_transform<T, Fold, decltype(map)><<<ddm_blocks(out.count), 256, 0, stream>>>(
            runtime_index(layout.input),
            runtime_index(out),
            static_cast<const Complex<T>*>(initial.data),
            initial.strides.empty() ? 0 : initial.strides[0],
            map,
            tx,
            layout.rx,
            layout.doppler,
            bands.width,
            out.count);
        cuda_check(cudaGetLastError());
      };
      if constexpr (Fold) {
        submit(nullptr);
      } else if (bands.band_by_tx.size() <= kInlineDdmBands) {
        submit(inline_ddm_bands(bands));
      } else {
        reject_capture(stream);
        const std::size_t bytes = bands.band_by_tx.size() * sizeof(std::int64_t);
        AsyncMemory map(bytes, current_device_pool(), stream);
        upload(map.data, bands.band_by_tx.data(), bytes, stream);
        submit(static_cast<const std::int64_t*>(map.data));
        map.release();
      }
    }

    DdmBands bands_for(const DLTensor* input, int axis, curf_ddm_band_spec spec) {
      const auto meta = complex_layout(input, false);
      return ddm_bands(spec, meta.shape[axis_index(axis, input->ndim)]);
    }

    void execute_bands(const DLTensor* input,
                       const DLTensor* initial_codes,
                       const DLTensor* output,
                       curf_ddm_band_spec spec,
                       int d,
                       int other,
                       bool fold,
                       cudaStream_t stream) {
      const auto bands = bands_for(input, d, spec);
      const auto tx = static_cast<std::int64_t>(spec.num_tx);
      const auto layout = describe(input, d, other, tx, bands.width, fold, true);
      const int bits = input->dtype.bits;
      const auto out =
          output_layout(output, layout, fold ? kDLFloat : kDLComplex, fold ? bits / 2 : bits, fold);
      RuntimeLayout initial;
      if (initial_codes) {
        initial = runtime_layout(initial_codes, kDLComplex, bits);
        if (initial.shape != Shape{tx})
          throw std::invalid_argument("DDM initial code must be [TX]");
        disjoint(initial, out);
        disjoint(initial, layout.input);
      }
      check_stream_context(stream);
      if (!out.count) return;
      if (fold && bits == 64)
        band_execute<float, true>(layout, out, initial, bands, stream);
      else if (fold)
        band_execute<double, true>(layout, out, initial, bands, stream);
      else if (bits == 64)
        band_execute<float, false>(layout, out, initial, bands, stream);
      else
        band_execute<double, false>(layout, out, initial, bands, stream);
    }

    void tensor_requirements(const DLTensor* input,
                             Shape const& shape,
                             DLDataType dtype,
                             curf_tensor_requirements* result,
                             int64_t* storage,
                             uint64_t cap,
                             std::span<const MetadataRegion> extra = {}) {
      std::vector<MetadataRegion> borrowed{
          metadata_region_for(std::span(input, 1)),
          metadata_region_for(std::span(input->shape, input->ndim)),
          metadata_region_for(std::span(input->strides, input->strides ? input->ndim : 0))};
      borrowed.insert(borrowed.end(), extra.begin(), extra.end());
      prepare_tensor_requirements(dtype,
                                  shape,
                                  dtype.bits / 8,
                                  dtype.bits / 8,
                                  result,
                                  storage,
                                  cap,
                                  borrowed)
          .publish();
    }

    void band_requirements(const DLTensor* input,
                           curf_ddm_band_spec spec,
                           int d,
                           int other,
                           curf_ddm_band_requirements& output,
                           int64_t* storage,
                           uint64_t cap,
                           bool fold,
                           int64_t* looks) {
      const auto bands = bands_for(input, d, spec);
      const auto tx = static_cast<std::int64_t>(spec.num_tx);
      const auto layout = describe(input, d, other, tx, bands.width, fold, false);
      if (fold && layout.rx > INT64_MAX / tx)
        throw std::invalid_argument("DDM contribution count overflows");
      const std::array borrowed{metadata_region_for(std::span(spec.offsets, spec.num_tx))};
      auto dtype = input->dtype;
      if (fold) dtype = {kDLFloat, static_cast<std::uint8_t>(dtype.bits / 2), 1};
      const auto shape_region =
          metadata_region_for(std::span(storage, storage ? layout.shape.size() : 0));
      require_disjoint_metadata(shape_region, metadata_region_for(std::span(&output, 1)));
      if (looks) require_disjoint_metadata(shape_region, metadata_region_for(std::span(looks, 1)));
      tensor_requirements(input, layout.shape, dtype, &output.output, storage, cap, borrowed);
      output.band_extent = bands.width;
      output.centered_axis_start = bands.doppler / 2 - bands.width / 2;
      if (looks) *looks = tx * layout.rx;
    }

    template <typename T>
    __global__ void copy_codes(const Complex<T>* source,
                               const __grid_constant__ RuntimeIndex output,
                               std::int64_t count) {
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
           i += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
        static_cast<Complex<T>*>(output.data)[output.offset(i)] = source[i];
    }

    template <typename T>
    void zadoff_chu(std::span<const std::int64_t> roots,
                    const DLTensor* output,
                    cudaStream_t stream) {
      const bool host =
          output->device.device_type == kDLCPU || output->device.device_type == kDLCUDAHost;
      const auto meta = complex_layout(output, false);
      if (meta.shape.size() != 2 || meta.shape[0] != static_cast<std::int64_t>(roots.size()) ||
          roots.empty() || meta.shape[1] < 2)
        throw std::invalid_argument("Zadoff-Chu output must be [TX, code length]");
      const std::int64_t n = meta.shape[1];
      std::vector<std::int64_t> ordered(roots.begin(), roots.end());
      std::sort(ordered.begin(), ordered.end());
      if (std::adjacent_find(ordered.begin(), ordered.end()) != ordered.end())
        throw std::invalid_argument("Zadoff-Chu roots must be distinct");
      for (const auto root : roots)
        if (root < 1 || root >= n || std::gcd(root, n) != 1)
          throw std::invalid_argument("Zadoff-Chu roots must be in range and coprime to length");
      const auto view = tensor_view(output, 2, kDLComplex, sizeof(T) * 16, host);
      if (!host) {
        check_stream_context(stream);
        reject_capture(stream);
      }
      std::vector<std::complex<T>> staging(host ? n : meta.count);
      auto* destination = static_cast<std::complex<T>*>(view.data);
      for (std::size_t m = 0; m < roots.size(); ++m) {
        auto* row = staging.data() + (host ? 0 : m * n);
        generate_zadoff_chu_row(row, n, roots[m]);
        if (host) {
          auto* target = destination + m * view.s0;
          for (std::int64_t k = 0; k < n; ++k) target[k * view.s1] = row[k];
        }
      }
      if (host) return;
      const std::size_t bytes = staging.size() * sizeof(staging.front());
      if ((meta.shape[0] == 1 || view.s0 == n) && view.s1 == 1) {
        upload(destination, staging.data(), bytes, stream);
        return;
      }
      const auto layout = complex_layout(output, true);
      AsyncMemory packed(bytes, current_device_pool(), stream);
      upload(packed.data, staging.data(), bytes, stream);
      copy_codes<T>
          <<<ddm_blocks(meta.count), 256, 0, stream>>>(static_cast<const Complex<T>*>(packed.data),
                                                       runtime_index(layout),
                                                       meta.count);
      cuda_check(cudaGetLastError());
      packed.release();
    }

    template <typename T>
    __global__ void pack_spectrum(const __grid_constant__ RuntimeIndex in,
                                  Complex<T>* packed,
                                  std::int64_t first,
                                  std::int64_t count) {
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
           i += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
        packed[i] = static_cast<const Complex<T>*>(in.data)[in.offset(first + i)];
    }

    template <typename T>
    __global__ void weight_spectrum(const Complex<T>* transformed,
                                    Complex<T>* weighted,
                                    const __grid_constant__ RuntimeIndex code,
                                    std::int64_t count,
                                    std::int64_t d,
                                    std::int64_t tx) {
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
           i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t k = i % d;
        const auto c =
            static_cast<const Complex<T>*>(code.data)[code.offset(tx * d + (k ? d - k : 0))];
        weighted[i] = transformed[i] * cuda::std::conj(c);
      }
    }

    template <typename T>
    __global__ void scatter_correlation(const Complex<T>* transformed,
                                        const __grid_constant__ RuntimeIndex out,
                                        std::int64_t first_row,
                                        std::int64_t count,
                                        std::int64_t d,
                                        std::int64_t tx,
                                        std::int64_t m) {
      for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
           i += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
        static_cast<Complex<T>*>(out.data)[out.offset(((first_row + i / d) * tx + m) * d + i % d)] =
            transformed[i] / static_cast<T>(d);
    }

    DenseLayout correlation_layout(const DLTensor* input,
                                   const DLTensor* codes,
                                   int d,
                                   int tx,
                                   bool execute) {
      const auto meta = complex_layout(input, false);
      const auto code = runtime_layout(codes, kDLComplex, input->dtype.bits, false);
      const std::int64_t extent = meta.shape[axis_index(d, input->ndim)];
      if (code.shape.size() != 2 || code.shape[1] != extent)
        throw std::invalid_argument("DDM correlation code must be [TX, full Doppler]");
      if (extent > INT_MAX)
        throw std::invalid_argument("DDM correlation exceeds the FFT backend extent");
      return describe(input, d, tx, code.shape[0], extent, false, execute);
    }

    template <typename T>
    void correlate(const DenseLayout& layout,
                   const RuntimeLayout& codes,
                   const RuntimeLayout& out,
                   cudaStream_t stream) {
      const std::int64_t d = layout.doppler;
      const std::int64_t rows = layout.input.count / d;
      // Bound the two packed sample buffers together. A single Doppler line
      // is the minimum useful unit, even when it exceeds the tile target.
      constexpr std::int64_t sample_tile_bytes = 32 * 1024 * 1024;
      const std::int64_t bytes_per_row = d * static_cast<std::int64_t>(sizeof(Complex<T>));
      const std::int64_t tile =
          std::min(rows, std::max<std::int64_t>(1, sample_tile_bytes / (2 * bytes_per_row)));
      const std::int64_t tail = rows % tile;
      constexpr cufftType type = sizeof(T) == 4 ? CUFFT_C2C : CUFFT_Z2Z;
      reject_capture(stream);
      auto& device = resource_cache().device();
      const std::lock_guard lock(device.mutex);
      device.prepare();
      auto& full = device.plan({static_cast<int>(d), static_cast<int>(tile), type}, stream);
      ResourceUse full_use{&full.done, nullptr, stream};
      auto* last =
          tail
              ? &device.plan({static_cast<int>(d), static_cast<int>(tail), type}, stream, {}, &full)
              : nullptr;
      ResourceUse tail_use{last ? &last->done : nullptr, nullptr, stream};
      AsyncMemory packed(tile * bytes_per_row, device.pool, stream);
      AsyncMemory weighted(tile * bytes_per_row, device.pool, stream);
      const std::size_t work_bytes = std::max(full.work_bytes, last ? last->work_bytes : 0);
      AsyncMemory workspace(std::max<std::size_t>(1, work_bytes), device.pool, stream);
      auto* source = static_cast<Complex<T>*>(packed.data);
      auto* inverse = static_cast<Complex<T>*>(weighted.data);
      const auto input = runtime_index(layout.input);
      const auto code = runtime_index(codes);
      const auto output = runtime_index(out);
      for (std::int64_t first = 0; first < rows;) {
        const std::int64_t active = std::min(tile, rows - first);
        PlanEntry& plan = active == tile ? full : *last;
        const std::int64_t count = active * d;
        const unsigned blocks = ddm_blocks(count);
        pack_spectrum<T><<<blocks, 256, 0, stream>>>(input, source, first * d, count);
        cuda_check(cudaGetLastError());
        plan.execute(source, workspace.data, CUFFT_FORWARD, stream);
        for (std::int64_t m = 0; m < codes.shape[0]; ++m) {
          weight_spectrum<T><<<blocks, 256, 0, stream>>>(source, inverse, code, count, d, m);
          cuda_check(cudaGetLastError());
          plan.execute(inverse, workspace.data, CUFFT_INVERSE, stream);
          scatter_correlation<T>
              <<<blocks, 256, 0, stream>>>(inverse, output, first, count, d, codes.shape[0], m);
          cuda_check(cudaGetLastError());
        }
        first += active;
      }
      workspace.release();
      weighted.release();
      packed.release();
      tail_use.finish();
      full_use.finish();
    }

  }  // namespace
}  // namespace curf::detail

using namespace curf::detail;

extern "C" curf_status curf_generate_zadoff_chu_codes(const int64_t* roots,
                                                      uint64_t count,
                                                      const DLTensor* output,
                                                      cudaStream_t stream,
                                                      curf_error* error) {
  return guard_call("generate_zadoff_chu_codes", error, [&] {
    if (!roots || !output || count > INT64_MAX)
      throw std::invalid_argument("Zadoff-Chu inputs are absent");
    if (output->dtype.bits == 64)
      zadoff_chu<float>({roots, count}, output, stream);
    else
      zadoff_chu<double>({roots, count}, output, stream);
  });
}

extern "C" curf_status curf_demultiplex_ddm_bands(const DLTensor* input,
                                                  const DLTensor* codes,
                                                  const DLTensor* output,
                                                  curf_ddm_band_spec bands,
                                                  int32_t d,
                                                  int32_t tx,
                                                  cudaStream_t stream,
                                                  curf_error* error) {
  return guard_call("demultiplex_ddm_bands", error, [&] {
    execute_bands(input, codes, output, bands, d, tx, false, stream);
  });
}

extern "C" curf_status curf_fold_ddm_power(const DLTensor* input,
                                           const DLTensor* output,
                                           curf_ddm_band_spec bands,
                                           int32_t rx,
                                           int32_t d,
                                           cudaStream_t stream,
                                           curf_error* error) {
  return guard_call("fold_ddm_power", error, [&] {
    execute_bands(input, nullptr, output, bands, d, rx, true, stream);
  });
}

extern "C" curf_status curf_demultiplex_ddm_bands_requirements(const DLTensor* input,
                                                               curf_ddm_band_spec bands,
                                                               int32_t d,
                                                               int32_t tx,
                                                               curf_ddm_band_requirements* out,
                                                               int64_t* shape,
                                                               uint64_t capacity,
                                                               curf_error* error) {
  return guard_call("demultiplex_ddm_bands_requirements", error, [&] {
    if (!out) throw std::invalid_argument("DDM output requirements are absent");
    band_requirements(input, bands, d, tx, *out, shape, capacity, false, nullptr);
  });
}

extern "C" curf_status curf_fold_ddm_power_requirements(const DLTensor* input,
                                                        curf_ddm_band_spec bands,
                                                        int32_t rx,
                                                        int32_t d,
                                                        curf_ddm_power_requirements* out,
                                                        int64_t* shape,
                                                        uint64_t capacity,
                                                        curf_error* error) {
  return guard_call("fold_ddm_power_requirements", error, [&] {
    if (!out) throw std::invalid_argument("DDM power requirements are absent");
    band_requirements(input, bands, d, rx, out->bands, shape, capacity, true, &out->nominal_looks);
  });
}

extern "C" curf_status curf_correlate_ddm_codes(const DLTensor* input,
                                                const DLTensor* code,
                                                const DLTensor* output,
                                                int32_t d,
                                                int32_t tx,
                                                cudaStream_t stream,
                                                curf_error* error) {
  return guard_call("correlate_ddm_codes", error, [&] {
    const auto layout = correlation_layout(input, code, d, tx, true);
    const auto codes = runtime_layout(code, kDLComplex, input->dtype.bits);
    const auto out = output_layout(output, layout, kDLComplex, input->dtype.bits, false);
    disjoint(codes, out);
    disjoint(codes, layout.input);
    check_stream_context(stream);
    if (!out.count) return;
    if (input->dtype.bits == 64)
      correlate<float>(layout, codes, out, stream);
    else
      correlate<double>(layout, codes, out, stream);
  });
}

extern "C" curf_status curf_correlate_ddm_codes_requirements(const DLTensor* input,
                                                             const DLTensor* code,
                                                             int32_t d,
                                                             int32_t tx,
                                                             curf_tensor_requirements* out,
                                                             int64_t* shape,
                                                             uint64_t capacity,
                                                             curf_error* error) {
  return guard_call("correlate_ddm_codes_requirements", error, [&] {
    const auto layout = correlation_layout(input, code, d, tx, false);
    const std::array borrowed{
        metadata_region_for(std::span(code, 1)),
        metadata_region_for(std::span(code->shape, code->ndim)),
        metadata_region_for(std::span(code->strides, code->strides ? code->ndim : 0))};
    tensor_requirements(input, layout.shape, input->dtype, out, shape, capacity, borrowed);
  });
}
