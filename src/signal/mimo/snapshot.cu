// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cuda/std/complex>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/snapshot.h"
#include "ddm_math.cuh"
#include "tdm_math.cuh"
#include "virtual_map.hpp"

namespace curf::detail {
  namespace {
    using Shape = std::vector<std::int64_t>;

    struct SnapshotLayout {
      RuntimeLayout input, indices, counts, folds;
      Shape samples, validity, status;
      std::int64_t rows, columns, channels, doppler, range, looks;
    };

    RuntimeLayout collection(const DLTensor* tensor,
                             int code,
                             int bits,
                             const Shape& shape,
                             bool execution) {
      if (shape.empty() && tensor && tensor->ndim == 0) {
        auto scalar = *tensor;
        std::int64_t one = 1;
        scalar.ndim = 1;
        scalar.shape = &one;
        scalar.strides = &one;
        return runtime_layout(&scalar, code, bits, execution);
      }
      auto layout = runtime_layout(tensor, code, bits, execution);
      if (layout.shape != shape && !(shape.empty() && layout.shape == Shape{1}))
        throw std::invalid_argument("Sparse count/status shape must match the selection prefix");
      return layout;
    }

    std::int64_t footprint(std::int64_t half, std::int64_t extent, std::uint32_t boundary) {
      if (half < 0 || half > (INT64_MAX - 1) / 2 || boundary < CURF_SNAPSHOT_WRAP ||
          boundary > CURF_SNAPSHOT_SHIFT)
        throw std::invalid_argument("Sparse neighborhood width or boundary mode is invalid");
      const std::int64_t width = 2 * half + 1;
      if (boundary == CURF_SNAPSHOT_SHIFT && width > extent)
        throw std::invalid_argument("Shift neighborhood must fit the sampled extent");
      return width;
    }

    SnapshotLayout describe(bool global,
                            const DLTensor* source,
                            const DLTensor* indices,
                            const DLTensor* count,
                            curf_snapshot_options options,
                            bool execution,
                            const VirtualDimensions* dims = nullptr,
                            const DLTensor* folds = nullptr,
                            std::int64_t ddm_width = 0) {
      const int payload_rank = dims && !ddm_width ? 4 : 3;
      if (!source || source->ndim < payload_rank ||
          (source->dtype.bits != 64 && source->dtype.bits != 128))
        throw std::invalid_argument("Snapshots require complex float/double channel cubes");
      auto input = runtime_layout(source, kDLComplex, source->dtype.bits, execution);
      auto selection = runtime_layout(indices, kDLInt, 64, execution);
      const Shape batch(input.shape.begin(), input.shape.end() - payload_rank);
      const Shape prefix = global ? Shape{} : batch;
      const auto columns = static_cast<std::int64_t>(global ? batch.size() + 2 : 2);
      if (selection.shape.size() != prefix.size() + 2 || selection.shape.back() != columns ||
          !std::equal(prefix.begin(), prefix.end(), selection.shape.begin()))
        throw std::invalid_argument("Sparse selection shape disagrees with input");
      const std::int64_t rows = selection.shape[selection.shape.size() - 2];
      const std::int64_t rx = input.shape[input.shape.size() - 3];
      if (dims &&
          (rx != dims->rx || (!ddm_width && input.shape[input.shape.size() - 4] != dims->tx)))
        throw std::invalid_argument("Sparse MIMO input disagrees with geometry");
      const std::int64_t channels = dims ? dims->channels : rx;
      const std::int64_t doppler = ddm_width ? ddm_width : input.shape[input.shape.size() - 2];
      const std::int64_t range = input.shape.back();
      if (!channels || !doppler || !range)
        throw std::invalid_argument("Channel, Doppler and range extents must be positive");
      const std::int64_t width = footprint(options.range_half_width, range, options.range_boundary);
      const std::int64_t height =
          footprint(options.doppler_half_width, doppler, options.doppler_boundary);
      if (height > INT64_MAX / width) throw std::invalid_argument("Snapshot extent overflows");
      const std::int64_t looks = width * height;
      Shape samples = prefix;
      samples.insert(samples.end(), {rows, channels, looks});
      Shape validity = prefix;
      validity.insert(validity.end(), {rows, looks});
      auto counts = count ? collection(count, kDLInt, 64, prefix, execution) : RuntimeLayout{};
      RuntimeLayout fold_layout;
      if (folds) {
        fold_layout = runtime_layout(folds, kDLInt, 64, execution);
        auto fold_shape = prefix;
        fold_shape.push_back(rows);
        if (fold_layout.shape != fold_shape)
          throw std::invalid_argument("Sparse MIMO fold shape must match selection rows");
      }
      return {std::move(input),
              std::move(selection),
              std::move(counts),
              std::move(fold_layout),
              std::move(samples),
              std::move(validity),
              prefix,
              rows,
              columns,
              channels,
              doppler,
              range,
              looks};
    }

    unsigned blocks_for(std::int64_t count) {
      return static_cast<unsigned>(std::min<std::int64_t>(1 + (count - 1) / 256, 65535));
    }

    __global__ void initialize_status(RuntimeIndex flags,
                                      RuntimeIndex counts,
                                      std::int64_t items,
                                      std::int64_t rows) {
      const std::int64_t step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto item = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           item < items;
           item += step) {
        const std::int64_t active =
            counts.data ? static_cast<const std::int64_t*>(counts.data)[counts.offset(item)] : rows;
        static_cast<std::uint32_t*>(flags.data)[flags.offset(item)] =
            active < 0 || active > rows ? CURF_SNAPSHOT_INVALID_COUNT : 0;
      }
    }

    struct BatchAxes {
      int count = 0;
      bool empty = false;
      int axes[62]{};
      std::int64_t extents[62]{};
    };

    struct Gather {
      RuntimeIndex input, selection, counts, samples, validity, flags;
      BatchAxes batch;
      curf_snapshot_options options;
      std::int64_t rows, columns, channels, doppler, range, looks, work;
    };

    __device__ std::int64_t resolve_look(std::int64_t center,
                                         std::int64_t slot,
                                         std::int64_t half,
                                         std::int64_t extent,
                                         std::uint32_t boundary) {
      if (boundary == CURF_SNAPSHOT_SHIFT) {
        const std::int64_t start =
            min(max(center - half, std::int64_t{0}), extent - (2 * half + 1));
        return start + slot;
      }
      const std::int64_t delta = slot - half;
      if (boundary == CURF_SNAPSHOT_MASK)
        return delta < -center || delta >= extent - center ? -1 : center + delta;
      const std::int64_t wrapped = delta % extent;
      if (wrapped < -center) return extent + (center + wrapped);
      if (wrapped >= extent - center) return wrapped - (extent - center);
      return center + wrapped;
    }

    template <bool Global>
    __device__ std::int64_t source_item(const Gather& arguments,
                                        const std::int64_t* selection,
                                        std::int64_t row,
                                        std::int64_t item) {
      if constexpr (!Global) return item;
      if (arguments.batch.empty) return -1;
      std::int64_t source = 0;
      int significant = 0;
      for (int column = 0; column < arguments.columns - 2; ++column) {
        const std::int64_t coordinate = selection[arguments.selection.offset(row + column)];
        if (significant < arguments.batch.count && arguments.batch.axes[significant] == column) {
          const std::int64_t extent = arguments.batch.extents[significant++];
          if (coordinate < 0 || coordinate >= extent) return -1;
          source = source * extent + coordinate;
        } else if (coordinate != 0)
          return -1;
      }
      return source;
    }

    struct TdmSampling {
      RuntimeIndex folds;
      const std::int64_t* offsets;
      const std::int64_t* members;
      const std::int64_t* firing_slots;
      std::int64_t tx, rx;
      bool centered;
      const void* initial;
      std::int64_t initial_stride, full_doppler;
    };

    struct NoDdmBands {};

    struct Look {
      std::int64_t source;
      std::int64_t doppler;
      std::int64_t range;
      double normalized_doppler;
      bool valid;
      std::int64_t fold;
    };

    template <bool Global, bool Tdm, bool Ddm>
    __device__ Look resolve_sample(const Gather& args,
                                   const TdmSampling& tdm,
                                   std::int64_t look_index) {
      const std::int64_t row_index = look_index / args.looks;
      const std::int64_t item = row_index / args.rows;
      const std::int64_t row = row_index % args.rows;
      const std::int64_t active =
          args.counts.data
              ? static_cast<const std::int64_t*>(args.counts.data)[args.counts.offset(item)]
              : args.rows;
      if (active <= row || active > args.rows) return {};

      const auto* indices = static_cast<const std::int64_t*>(args.selection.data);
      const std::int64_t start = row_index * args.columns;
      const std::int64_t center_doppler = indices[args.selection.offset(start + args.columns - 2)];
      const std::int64_t center_range = indices[args.selection.offset(start + args.columns - 1)];
      const std::int64_t source = source_item<Global>(args, indices, start, item);
      auto* flags = static_cast<std::uint32_t*>(args.flags.data) + args.flags.offset(item);
      if (source < 0 || center_doppler < 0 || center_doppler >= args.doppler || center_range < 0 ||
          center_range >= args.range) {
        atomicOr(flags, CURF_SNAPSHOT_INVALID_INDEX);
        return {};
      }

      std::int64_t fold = 0;
      if constexpr (Tdm || Ddm) {
        if (tdm.folds.data)
          fold = static_cast<const std::int64_t*>(tdm.folds.data)[tdm.folds.offset(row_index)];
        if (fold < 0 || fold >= tdm.tx) {
          atomicOr(flags, CURF_SNAPSHOT_INVALID_FOLD);
          return {};
        }
      }

      const std::int64_t look = look_index % args.looks;
      const std::int64_t range_width = 2 * args.options.range_half_width + 1;
      const std::int64_t doppler = resolve_look(center_doppler,
                                                look / range_width,
                                                args.options.doppler_half_width,
                                                args.doppler,
                                                args.options.doppler_boundary);
      const std::int64_t range = resolve_look(center_range,
                                              look % range_width,
                                              args.options.range_half_width,
                                              args.range,
                                              args.options.range_boundary);
      const bool valid = doppler >= 0 && range >= 0;
      static_cast<std::uint8_t*>(args.validity.data)[args.validity.offset(look_index)] = valid;
      if (!valid) return {};

      double normalized_doppler = 0;
      if constexpr (Tdm) {
        const std::int64_t delta = args.options.doppler_boundary == CURF_SNAPSHOT_SHIFT
                                       ? doppler - center_doppler
                                       : look / range_width - args.options.doppler_half_width;
        const std::int64_t bin = tdm_signed_bin(doppler, args.doppler, tdm.centered);
        const std::int64_t center = tdm_signed_bin(center_doppler, args.doppler, tdm.centered);
        // center + delta and bin are congruent modulo D. Decompose delta into its
        // quotient and remainder so the exact turn count does not overflow when adding delta.
        const std::int64_t turns =
            delta / args.doppler + (center - bin + delta % args.doppler) / args.doppler;
        fold = (fold + turns % tdm.tx) % tdm.tx;
        if (fold < 0) fold += tdm.tx;
        normalized_doppler = static_cast<double>(fold) +
                             static_cast<double>(bin) / static_cast<double>(args.doppler);
      }
      return {source, doppler, range, normalized_doppler, true, fold};
    }

    __device__ void phase_for_tx(const TdmSampling& tdm,
                                 const Look& look,
                                 std::int64_t tx,
                                 double& sine,
                                 double& cosine) {
      sincos(tdm_slot_scale(tdm.firing_slots[tx], tdm.tx) * look.normalized_doppler,
             &sine,
             &cosine);
    }

    template <typename T, bool Global, bool Tdm, bool Ddm>
    __global__ void gather(
        const __grid_constant__ Gather args,
        const __grid_constant__ TdmSampling tdm,
        const __grid_constant__ std::conditional_t<Ddm, InlineDdmBands, NoDdmBands> bands,
        bool cache_phases) {
      using Complex = cuda::std::complex<T>;
      __shared__ Look selected;
      extern __shared__ double phases[];
      const auto* input = static_cast<const Complex*>(args.input.data);
      auto* output = static_cast<Complex*>(args.samples.data);
      for (std::int64_t look_index = blockIdx.x; look_index < args.work; look_index += gridDim.x) {
        if (threadIdx.x == 0) selected = resolve_sample<Global, Tdm, Ddm>(args, tdm, look_index);
        __syncthreads();
        if (selected.valid) {
          if constexpr (Tdm) {
            if (cache_phases) {
              for (std::int64_t tx = threadIdx.x; tx < tdm.tx; tx += blockDim.x)
                phase_for_tx(tdm, selected, tx, phases[2 * tx], phases[2 * tx + 1]);
              __syncthreads();
            }
          }
          for (std::int64_t channel = threadIdx.x; channel < args.channels; channel += blockDim.x) {
            Complex sample{};
            if constexpr (Tdm) {
              const std::int64_t begin = tdm.offsets[channel], end = tdm.offsets[channel + 1];
              const std::int64_t source_base = selected.source * tdm.tx * tdm.rx;
              for (std::int64_t j = begin; j < end; ++j) {
                const std::int64_t member = tdm.members[j];
                const std::int64_t tx = member / tdm.rx;
                double sine, cosine;
                if (cache_phases) {
                  sine = phases[2 * tx];
                  cosine = phases[2 * tx + 1];
                } else {
                  phase_for_tx(tdm, selected, tx, sine, cosine);
                }
                const std::int64_t in =
                    ((source_base + member) * args.doppler + selected.doppler) * args.range +
                    selected.range;
                sample += input[args.input.offset(in)] *
                          Complex(static_cast<T>(cosine), static_cast<T>(sine)) /
                          static_cast<T>(end - begin);
              }
            } else if constexpr (Ddm) {
              const std::int64_t begin = tdm.offsets[channel], end = tdm.offsets[channel + 1];
              for (std::int64_t j = begin; j < end; ++j) {
                const std::int64_t member = tdm.members[j];
                const std::int64_t tx = member / tdm.rx;
                const std::int64_t origin = tdm.firing_slots ? tdm.firing_slots[tx] : bands[tx];
                const std::int64_t band = origin >= tdm.tx - selected.fold
                                              ? origin - (tdm.tx - selected.fold)
                                              : origin + selected.fold;
                const std::int64_t doppler =
                    ddm_source_bin(band, tdm.tx, tdm.full_doppler, args.doppler, selected.doppler);
                const std::int64_t in =
                    ((selected.source * tdm.rx + member % tdm.rx) * tdm.full_doppler + doppler) *
                        args.range +
                    selected.range;
                Complex value = input[args.input.offset(in)];
                if (tdm.initial)
                  value *= cuda::std::conj(
                      static_cast<const Complex*>(tdm.initial)[tx * tdm.initial_stride]);
                sample += value / static_cast<T>(end - begin);
              }
            } else {
              const std::int64_t in =
                  ((selected.source * args.channels + channel) * args.doppler + selected.doppler) *
                      args.range +
                  selected.range;
              sample = input[args.input.offset(in)];
            }
            const std::int64_t out =
                (look_index / args.looks * args.channels + channel) * args.looks +
                look_index % args.looks;
            output[args.samples.offset(out)] = sample;
          }
        }
        __syncthreads();
      }
    }

    struct SnapshotLaunch {
      Gather arguments;
      RuntimeIndex folds;
      std::int64_t flag_count;
      bool single_precision;
    };

    template <bool Global>
    SnapshotLaunch validate_snapshot(const DLTensor* input,
                                     const DLTensor* indices,
                                     const DLTensor* count,
                                     const DLTensor* output,
                                     const DLTensor* validity,
                                     const DLTensor* status,
                                     curf_snapshot_options options,
                                     const VirtualDimensions* dims,
                                     const DLTensor* folds,
                                     std::int64_t ddm_width = 0,
                                     const RuntimeLayout& initial = {}) {
      const auto desc =
          describe(Global, input, indices, count, options, true, dims, folds, ddm_width);
      const auto samples = runtime_layout(output, kDLComplex, input->dtype.bits);
      const auto mask = runtime_layout(validity, kDLUInt, 8);
      const auto flags = collection(status, kDLUInt, 32, desc.status, true);
      if (samples.shape != desc.samples || mask.shape != desc.validity)
        throw std::invalid_argument("Sparse output shape does not match sizing");
      const std::array regions{desc.input.region,
                               desc.indices.region,
                               desc.counts.region,
                               desc.folds.region,
                               initial.region,
                               samples.region,
                               mask.region,
                               flags.region};
      for (std::size_t current = ddm_width ? 1 : 5; current < regions.size(); ++current)
        for (std::size_t prior = 0; prior < current; ++prior)
          if (metadata_regions_overlap(regions[current], regions[prior]))
            throw std::invalid_argument("Sparse tensor storage overlaps another tensor");
      BatchAxes batch;
      if constexpr (Global) {
        batch.empty = !desc.input.count;
        if (!batch.empty)
          for (int axis = 0; axis < input->ndim - 3; ++axis) {
            if (desc.input.shape[axis] == 1) continue;
            batch.axes[batch.count] = axis;
            batch.extents[batch.count++] = desc.input.shape[axis];
          }
      }
      const Gather arguments{runtime_index(desc.input),
                             runtime_index(desc.indices),
                             runtime_index(desc.counts),
                             runtime_index(samples),
                             runtime_index(mask),
                             runtime_index(flags),
                             batch,
                             options,
                             desc.rows,
                             desc.columns,
                             desc.channels,
                             desc.doppler,
                             desc.range,
                             desc.looks,
                             mask.count};
      return {arguments, runtime_index(desc.folds), flags.count, input->dtype.bits == 64};
    }

    template <bool Global, bool Tdm, bool Ddm = false>
    void submit_snapshot(const SnapshotLaunch& launch,
                         cudaStream_t stream,
                         const DeviceVirtualMap& map,
                         curf_spectrum_ordering ordering,
                         std::int64_t full_doppler = 0,
                         const RuntimeLayout& initial = {},
                         InlineDdmBands inline_bands = {}) {
      const Gather& arguments = launch.arguments;
      if (!launch.flag_count) return;
      initialize_status<<<blocks_for(launch.flag_count), 256, 0, stream>>>(arguments.flags,
                                                                           arguments.counts,
                                                                           launch.flag_count,
                                                                           arguments.rows);
      cuda_check(cudaGetLastError());
      if (!arguments.work) return;
      TdmSampling tdm{};
      if constexpr (Tdm || Ddm)
        tdm = {launch.folds,
               map.offsets,
               map.members,
               map.firing_slots,
               map.tx,
               map.rx,
               ordering == CURF_SPECTRUM_CENTERED,
               initial.data,
               initial.strides.empty() ? 0 : initial.strides.front(),
               full_doppler};
      // Stay below the default shared-memory limit, without device queries during capture.
      constexpr std::int64_t phase_capacity = 32 * 1024 / (2 * sizeof(double));
      const bool cache_phases = Tdm && tdm.tx <= phase_capacity;
      const std::size_t phase_bytes = cache_phases ? 2 * tdm.tx * sizeof(double) : 0;
      const auto blocks = static_cast<unsigned>(std::min<std::int64_t>(65535, arguments.work));
      const unsigned threads = arguments.channels > 64 ? 128 : 64;
      const auto bands = [&] {
        if constexpr (Ddm)
          return inline_bands;
        else
          return NoDdmBands{};
      }();
      if (launch.single_precision)
        gather<float, Global, Tdm, Ddm>
            <<<blocks, threads, phase_bytes, stream>>>(arguments, tdm, bands, cache_phases);
      else
        gather<double, Global, Tdm, Ddm>
            <<<blocks, threads, phase_bytes, stream>>>(arguments, tdm, bands, cache_phases);
      cuda_check(cudaGetLastError());
    }

    void check_snapshot_arguments(const DLTensor* input,
                                  const DLTensor* indices,
                                  const DLTensor* samples,
                                  const DLTensor* validity,
                                  const DLTensor* status) {
      if (!input || !indices || !samples || !validity || !status)
        throw std::invalid_argument(
            "Snapshots require input, indices, samples, validity and status");
    }

    template <bool Global, bool Tdm = false>
    void execute(const DLTensor* input,
                 const DLTensor* indices,
                 const DLTensor* count,
                 const DLTensor* output,
                 const DLTensor* validity,
                 const DLTensor* status,
                 curf_snapshot_options options,
                 cudaStream_t stream,
                 const curf_virtual_channel_assembly* map = nullptr,
                 const DLTensor* folds = nullptr,
                 curf_spectrum_ordering ordering = CURF_SPECTRUM_CENTERED) {
      check_snapshot_arguments(input, indices, output, validity, status);
      check_stream_context(stream);
      VirtualDimensions dims{};
      DeviceVirtualMap device_map{};
      if constexpr (Tdm) {
        map->check_device();
        dims = virtual_dimensions(*map);
        device_map = device_virtual_map(*map);
      }
      const auto launch = validate_snapshot<Global>(input,
                                                    indices,
                                                    count,
                                                    output,
                                                    validity,
                                                    status,
                                                    options,
                                                    Tdm ? &dims : nullptr,
                                                    folds);
      submit_snapshot<Global, Tdm>(launch, stream, device_map, ordering);
    }

    void requirements(bool global,
                      const DLTensor* input,
                      const DLTensor* indices,
                      const DLTensor* count,
                      curf_snapshot_requirements* output,
                      std::int64_t* storage,
                      std::uint64_t capacity,
                      curf_snapshot_options options,
                      const VirtualDimensions* dims = nullptr,
                      const DLTensor* folds = nullptr,
                      std::span<const MetadataRegion> geometry_metadata = {},
                      std::int64_t ddm_width = 0) {
      const auto desc =
          describe(global, input, indices, count, options, false, dims, folds, ddm_width);
      if (!output) throw std::invalid_argument("Sparse requirements destination is required");
      const std::array shapes{std::span(desc.samples),
                              std::span(desc.validity),
                              std::span(desc.status)};
      const std::size_t total = desc.samples.size() + desc.validity.size() + desc.status.size();
      if ((!storage && capacity) || (storage && capacity < total))
        throw std::invalid_argument("Sparse requirements shape storage is inadequate");
      const auto record = metadata_region_for(std::span(output, 1));
      const auto shape_region = metadata_region_for(std::span(storage, storage ? total : 0));
      require_disjoint_metadata(record, shape_region);
      for (const auto* tensor : {input, indices, count, folds}) {
        if (!tensor) continue;
        const std::array borrowed{
            metadata_region_for(std::span(tensor, 1)),
            metadata_region_for(std::span(tensor->shape, tensor->ndim)),
            metadata_region_for(std::span(tensor->strides, tensor->strides ? tensor->ndim : 0))};
        for (const auto region : borrowed) {
          require_disjoint_metadata(record, region);
          require_disjoint_metadata(shape_region, region);
        }
      }
      for (const auto region : geometry_metadata) {
        require_disjoint_metadata(record, region);
        require_disjoint_metadata(shape_region, region);
      }
      curf_snapshot_requirements staged{};
      const std::array records{&staged.samples, &staged.validity, &staged.validation_status};
      const std::array types{input->dtype, DLDataType{kDLUInt, 8, 1}, DLDataType{kDLUInt, 32, 1}};
      for (std::size_t i = 0; i < shapes.size(); ++i) {
        const auto bytes = static_cast<std::uint64_t>(types[i].bits / 8);
        *records[i] = {types[i],
                       static_cast<std::int32_t>(shapes[i].size()),
                       bytes,
                       compact_storage_bytes(shapes[i], bytes)};
      }
      if (storage)
        for (const auto shape : shapes) storage = std::copy(shape.begin(), shape.end(), storage);
      *output = staged;
    }
  }  // namespace
}  // namespace curf::detail

extern "C" curf_status curf_gather_snapshots(const DLTensor* input,
                                             const DLTensor* indices,
                                             const DLTensor* valid_rows,
                                             const DLTensor* samples,
                                             const DLTensor* validity,
                                             const DLTensor* validation_status,
                                             curf_snapshot_options options,
                                             cudaStream_t stream,
                                             curf_error* error) {
  return curf::detail::guard_call("curf_gather_snapshots", error, [&] {
    curf::detail::execute<false>(input,
                                 indices,
                                 valid_rows,
                                 samples,
                                 validity,
                                 validation_status,
                                 options,
                                 stream);
  });
}

extern "C" curf_status curf_gather_snapshots_requirements(const DLTensor* input,
                                                          const DLTensor* indices,
                                                          const DLTensor* valid_rows,
                                                          curf_snapshot_requirements* output,
                                                          int64_t* shape_storage,
                                                          uint64_t shape_capacity,
                                                          curf_snapshot_options options,
                                                          curf_error* error) {
  return curf::detail::guard_call("curf_gather_snapshots_requirements", error, [&] {
    curf::detail::requirements(false,
                               input,
                               indices,
                               valid_rows,
                               output,
                               shape_storage,
                               shape_capacity,
                               options);
  });
}

extern "C" curf_status curf_gather_indexed_snapshots(const DLTensor* input,
                                                     const DLTensor* indices,
                                                     const DLTensor* valid_rows,
                                                     const DLTensor* samples,
                                                     const DLTensor* validity,
                                                     const DLTensor* validation_status,
                                                     curf_snapshot_options options,
                                                     cudaStream_t stream,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_gather_indexed_snapshots", error, [&] {
    curf::detail::execute<true>(input,
                                indices,
                                valid_rows,
                                samples,
                                validity,
                                validation_status,
                                options,
                                stream);
  });
}

extern "C" curf_status curf_gather_indexed_snapshots_requirements(
    const DLTensor* input,
    const DLTensor* indices,
    const DLTensor* valid_rows,
    curf_snapshot_requirements* output,
    int64_t* shape_storage,
    uint64_t shape_capacity,
    curf_snapshot_options options,
    curf_error* error) {
  return curf::detail::guard_call("curf_gather_indexed_snapshots_requirements", error, [&] {
    curf::detail::requirements(true,
                               input,
                               indices,
                               valid_rows,
                               output,
                               shape_storage,
                               shape_capacity,
                               options);
  });
}

namespace {
  void validate_tdm_gather(const DLTensor* folds,
                           std::uint32_t principal,
                           curf_spectrum_ordering ordering) {
    if ((folds ? principal != 0 : principal != CURF_ASSUME_PRINCIPAL_INTERVAL) ||
        (ordering != CURF_SPECTRUM_CENTERED && ordering != CURF_SPECTRUM_UNCENTERED))
      throw std::invalid_argument("Sparse TDM requires an explicit fold choice and FFT ordering");
  }
}  // namespace

extern "C" curf_status curf_gather_tdm_snapshots(const DLTensor* input,
                                                 const DLTensor* indices,
                                                 const DLTensor* folds,
                                                 const DLTensor* valid_rows,
                                                 const curf_tdm_virtual_channel_assembly* assembly,
                                                 const DLTensor* samples,
                                                 const DLTensor* validity,
                                                 const DLTensor* validation_status,
                                                 uint32_t principal,
                                                 curf_spectrum_ordering ordering,
                                                 curf_snapshot_options options,
                                                 cudaStream_t stream,
                                                 curf_error* error) {
  return curf::detail::guard_call("curf_gather_tdm_snapshots", error, [&] {
    validate_tdm_gather(folds, principal, ordering);
    if (!assembly) throw std::invalid_argument("Sparse TDM preparation requires a firing schedule");
    curf::detail::execute<false, true>(input,
                                       indices,
                                       valid_rows,
                                       samples,
                                       validity,
                                       validation_status,
                                       options,
                                       stream,
                                       assembly,
                                       folds,
                                       ordering);
  });
}

extern "C" curf_status curf_gather_tdm_snapshots_requirements(
    const DLTensor* input,
    const DLTensor* indices,
    const DLTensor* folds,
    const DLTensor* valid_rows,
    const curf_tdm_virtual_channel_assembly* assembly,
    curf_snapshot_requirements* output,
    int64_t* shape_storage,
    uint64_t shape_capacity,
    uint32_t principal,
    curf_spectrum_ordering ordering,
    curf_snapshot_options options,
    curf_error* error) {
  return curf::detail::guard_call("curf_gather_tdm_snapshots_requirements", error, [&] {
    validate_tdm_gather(folds, principal, ordering);
    if (!assembly) throw std::invalid_argument("Sparse TDM preparation requires a firing schedule");
    const auto dims = curf::detail::virtual_dimensions(*assembly);
    curf::detail::requirements(false,
                               input,
                               indices,
                               valid_rows,
                               output,
                               shape_storage,
                               shape_capacity,
                               options,
                               &dims,
                               folds);
  });
}

extern "C" curf_status curf_gather_tdm_snapshots_with_geometry(const DLTensor* input,
                                                               const DLTensor* indices,
                                                               const DLTensor* folds,
                                                               const DLTensor* valid_rows,
                                                               const DLTensor* samples,
                                                               const DLTensor* validity,
                                                               const DLTensor* validation_status,
                                                               curf_tdm_geometry config,
                                                               uint32_t principal,
                                                               curf_spectrum_ordering ordering,
                                                               curf_snapshot_options options,
                                                               cudaStream_t stream,
                                                               curf_error* error) {
  return curf::detail::guard_call("curf_gather_tdm_snapshots_with_geometry", error, [&] {
    using namespace curf::detail;
    validate_tdm_gather(folds, principal, ordering);
    check_snapshot_arguments(input, indices, samples, validity, validation_status);
    auto host_map = make_tdm_virtual_mapping(config);
    check_stream_context(stream);
    reject_capture(stream);
    const auto dims = host_map.dimensions();
    const auto launch = validate_snapshot<false>(input,
                                                 indices,
                                                 valid_rows,
                                                 samples,
                                                 validity,
                                                 validation_status,
                                                 options,
                                                 &dims,
                                                 folds);
    warn_if_omitted(host_map, config.array.policy);
    if (!launch.arguments.work) {
      submit_snapshot<false, true>(launch, stream, {}, ordering);
      return;
    }
    TemporaryVirtualMap temporary(host_map, stream);
    submit_snapshot<false, true>(launch, stream, temporary.view, ordering);
    temporary.storage.release();
  });
}

extern "C" curf_status curf_gather_tdm_snapshots_with_geometry_requirements(
    const DLTensor* input,
    const DLTensor* indices,
    const DLTensor* folds,
    const DLTensor* valid_rows,
    curf_snapshot_requirements* output,
    int64_t* shape_storage,
    uint64_t shape_capacity,
    curf_tdm_geometry config,
    uint32_t principal,
    curf_spectrum_ordering ordering,
    curf_snapshot_options options,
    curf_error* error) {
  return curf::detail::guard_call(
      "curf_gather_tdm_snapshots_with_geometry_requirements",
      error,
      [&] {
        using namespace curf::detail;
        validate_tdm_gather(folds, principal, ordering);
        const auto map = make_tdm_virtual_mapping(config);
        const auto dims = map.dimensions();
        const std::array borrowed{
            metadata_region_for(std::span(config.array.tx, config.array.tx_count)),
            metadata_region_for(std::span(config.array.rx, config.array.rx_count)),
            metadata_region_for(
                std::span(config.schedule.firing_order, config.schedule.transmitters))};
        requirements(false,
                     input,
                     indices,
                     valid_rows,
                     output,
                     shape_storage,
                     shape_capacity,
                     options,
                     &dims,
                     folds,
                     borrowed);
      });
}

namespace {
  curf::detail::DdmBands snapshot_bands(const DLTensor* input,
                                        curf_ddm_band_spec bands,
                                        std::uint64_t geometry_tx,
                                        const DLTensor* folds,
                                        std::uint32_t principal) {
    if (folds ? principal != 0 : principal != CURF_ASSUME_PRINCIPAL_INTERVAL)
      throw std::invalid_argument("Sparse DDM requires an explicit fold choice");
    if (!input || !input->shape || input->ndim < 3 || geometry_tx != bands.num_tx ||
        input->dtype.code != kDLComplex || (input->dtype.bits != 64 && input->dtype.bits != 128))
      throw std::invalid_argument("Sparse DDM source or geometry is invalid");
    return curf::detail::ddm_bands(bands, input->shape[input->ndim - 2]);
  }
}  // namespace

namespace {
  using namespace curf::detail;

  struct DdmLaunch {
    SnapshotLaunch snapshot;
    RuntimeLayout initial;
  };

  DdmLaunch validate_ddm_launch(const DLTensor* input,
                                const DLTensor* indices,
                                const DLTensor* folds,
                                const DLTensor* initial_codes,
                                const DLTensor* count,
                                const DLTensor* samples,
                                const DLTensor* validity,
                                const DLTensor* status,
                                curf_snapshot_options options,
                                const VirtualDimensions& dims,
                                std::int64_t width) {
    RuntimeLayout initial;
    if (initial_codes) {
      initial = runtime_layout(initial_codes, kDLComplex, input->dtype.bits);
      if (initial.shape != Shape{dims.tx})
        throw std::invalid_argument("DDM initial code must be [TX]");
    }
    auto launch = validate_snapshot<false>(input,
                                           indices,
                                           count,
                                           samples,
                                           validity,
                                           status,
                                           options,
                                           &dims,
                                           folds,
                                           width,
                                           initial);
    return {std::move(launch), std::move(initial)};
  }
}  // namespace

extern "C" curf_status curf_gather_ddm_snapshots(const DLTensor* input,
                                                 const DLTensor* indices,
                                                 const DLTensor* folds,
                                                 const DLTensor* initial_codes,
                                                 const DLTensor* count,
                                                 const DLTensor* samples,
                                                 const DLTensor* validity,
                                                 const DLTensor* status,
                                                 curf_ddm_band_spec bands,
                                                 curf_virtual_geometry geometry,
                                                 uint32_t principal,
                                                 curf_snapshot_options options,
                                                 cudaStream_t stream,
                                                 curf_error* error) {
  using namespace curf::detail;
  return guard_call("gather_ddm_snapshots", error, [&] {
    check_snapshot_arguments(input, indices, samples, validity, status);
    auto map_bands = snapshot_bands(input, bands, geometry.tx_count, folds, principal);
    auto map = make_virtual_mapping(geometry);
    map.slots = std::move(map_bands.band_by_tx);
    const auto dims = map.dimensions();
    const auto [launch, initial] = validate_ddm_launch(input,
                                                       indices,
                                                       folds,
                                                       initial_codes,
                                                       count,
                                                       samples,
                                                       validity,
                                                       status,
                                                       options,
                                                       dims,
                                                       map_bands.width);
    check_stream_context(stream);
    if (launch.arguments.work) reject_capture(stream);
    warn_if_omitted(map, geometry.policy);
    if (!launch.arguments.work) {
      submit_snapshot<false, false, true>(launch, stream, {}, CURF_SPECTRUM_CENTERED);
      return;
    }
    TemporaryVirtualMap temporary(map, stream);
    submit_snapshot<false, false, true>(launch,
                                        stream,
                                        temporary.view,
                                        CURF_SPECTRUM_CENTERED,
                                        map_bands.doppler,
                                        initial);
    temporary.storage.release();
  });
}

extern "C" curf_status curf_gather_ddm_snapshots_prepared(
    const DLTensor* input,
    const DLTensor* indices,
    const DLTensor* folds,
    const DLTensor* initial_codes,
    const DLTensor* count,
    const DLTensor* samples,
    const DLTensor* validity,
    const DLTensor* status,
    curf_ddm_band_spec bands,
    const curf_virtual_channel_assembly* geometry,
    uint32_t principal,
    curf_snapshot_options options,
    cudaStream_t stream,
    curf_error* error) {
  using namespace curf::detail;
  return guard_call("gather_ddm_snapshots_prepared", error, [&] {
    check_snapshot_arguments(input, indices, samples, validity, status);
    if (!geometry) throw std::invalid_argument("Prepared DDM geometry is required");
    const auto dims = virtual_dimensions(*geometry);
    const auto map_bands = snapshot_bands(input, bands, dims.tx, folds, principal);
    const auto [launch, initial] = validate_ddm_launch(input,
                                                       indices,
                                                       folds,
                                                       initial_codes,
                                                       count,
                                                       samples,
                                                       validity,
                                                       status,
                                                       options,
                                                       dims,
                                                       map_bands.width);
    check_stream_context(stream);
    geometry->check_device();
    auto map = device_virtual_map(*geometry);
    map.firing_slots = nullptr;
    const auto submit = [&](InlineDdmBands inline_bands) {
      submit_snapshot<false, false, true>(launch,
                                          stream,
                                          map,
                                          CURF_SPECTRUM_CENTERED,
                                          map_bands.doppler,
                                          initial,
                                          inline_bands);
    };
    if (!launch.arguments.work) {
      submit({});
      return;
    }
    if (map_bands.band_by_tx.size() <= kInlineDdmBands) {
      submit(inline_ddm_bands(map_bands));
      return;
    }
    reject_capture(stream);
    const cudaMemPool_t pool = current_device_pool();
    const std::size_t bytes = map_bands.band_by_tx.size() * sizeof(std::int64_t);
    AsyncMemory storage(bytes, pool, stream);
    try {
      cuda_check(cudaMemcpyAsync(storage.data,
                                 map_bands.band_by_tx.data(),
                                 bytes,
                                 cudaMemcpyHostToDevice,
                                 stream));
      cuda_check(cudaStreamSynchronize(stream));
    } catch (...) {
      (void)cudaStreamSynchronize(stream);
      throw;
    }
    map.firing_slots = static_cast<const std::int64_t*>(storage.data);
    submit({});
    storage.release();
  });
}

namespace {
  using namespace curf::detail;

  void ddm_snapshot_requirements(const DLTensor* input,
                                 const DLTensor* indices,
                                 const DLTensor* folds,
                                 const DLTensor* initial_codes,
                                 const DLTensor* count,
                                 curf_ddm_band_spec bands,
                                 const VirtualDimensions& dims,
                                 uint32_t principal,
                                 curf_snapshot_options options,
                                 curf_ddm_snapshot_requirements* out,
                                 int64_t* shape,
                                 uint64_t capacity,
                                 std::span<const MetadataRegion> geometry_metadata = {}) {
    if (!out) throw std::invalid_argument("DDM snapshot requirements are absent");
    const auto map_bands = snapshot_bands(input, bands, dims.tx, folds, principal);
    std::vector<MetadataRegion> metadata{
        metadata_region_for(std::span(bands.offsets, bands.num_tx)),
        metadata_region_for(std::span(&out->band_extent, 1)),
        metadata_region_for(std::span(&out->centered_axis_start, 1))};
    metadata.insert(metadata.end(), geometry_metadata.begin(), geometry_metadata.end());
    if (initial_codes) {
      const auto initial = runtime_layout(initial_codes, kDLComplex, input->dtype.bits, false);
      if (initial.shape != Shape{dims.tx})
        throw std::invalid_argument("DDM initial code must be [TX]");
      metadata.push_back(metadata_region_for(std::span(initial_codes, 1)));
      metadata.push_back(metadata_region_for(std::span(initial_codes->shape, 1)));
      if (initial_codes->strides)
        metadata.push_back(metadata_region_for(std::span(initial_codes->strides, 1)));
    }
    requirements(false,
                 input,
                 indices,
                 count,
                 &out->snapshots,
                 shape,
                 capacity,
                 options,
                 &dims,
                 folds,
                 metadata,
                 map_bands.width);
    out->band_extent = map_bands.width;
    out->centered_axis_start = map_bands.doppler / 2 - map_bands.width / 2;
  }
}  // namespace

extern "C" curf_status curf_gather_ddm_snapshots_requirements(const DLTensor* input,
                                                              const DLTensor* indices,
                                                              const DLTensor* folds,
                                                              const DLTensor* initial_codes,
                                                              const DLTensor* count,
                                                              curf_ddm_band_spec bands,
                                                              curf_virtual_geometry geometry,
                                                              uint32_t principal,
                                                              curf_snapshot_options options,
                                                              curf_ddm_snapshot_requirements* out,
                                                              int64_t* shape,
                                                              uint64_t capacity,
                                                              curf_error* error) {
  using namespace curf::detail;
  return guard_call("gather_ddm_snapshots_requirements", error, [&] {
    const auto map = make_virtual_mapping(geometry);
    const std::array borrowed{metadata_region_for(std::span(geometry.tx, geometry.tx_count)),
                              metadata_region_for(std::span(geometry.rx, geometry.rx_count))};
    ddm_snapshot_requirements(input,
                              indices,
                              folds,
                              initial_codes,
                              count,
                              bands,
                              map.dimensions(),
                              principal,
                              options,
                              out,
                              shape,
                              capacity,
                              borrowed);
  });
}

extern "C" curf_status curf_gather_ddm_snapshots_prepared_requirements(
    const DLTensor* input,
    const DLTensor* indices,
    const DLTensor* folds,
    const DLTensor* initial_codes,
    const DLTensor* count,
    curf_ddm_band_spec bands,
    const curf_virtual_channel_assembly* geometry,
    uint32_t principal,
    curf_snapshot_options options,
    curf_ddm_snapshot_requirements* out,
    int64_t* shape,
    uint64_t capacity,
    curf_error* error) {
  using namespace curf::detail;
  return guard_call("gather_ddm_snapshots_prepared_requirements", error, [&] {
    if (!geometry) throw std::invalid_argument("Prepared DDM geometry is required");
    const std::array borrowed{metadata_region_for(std::span(geometry, 1))};
    ddm_snapshot_requirements(input,
                              indices,
                              folds,
                              initial_codes,
                              count,
                              bands,
                              virtual_dimensions(*geometry),
                              principal,
                              options,
                              out,
                              shape,
                              capacity,
                              borrowed);
  });
}
