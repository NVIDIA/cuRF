// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cub/device/device_scan.cuh>

#include "checked_layout.cuh"
#include "common/processing/c_api_guard.hpp"

namespace curf::detail::detection {
  namespace {
    struct Rows {
      Shape batch;
      std::int64_t items, rows;
    };

    Rows rows(const RuntimeLayout& storage) {
      Shape batch(storage.shape.begin(), storage.shape.end() - 1);
      const auto items = elements(batch);
      return {std::move(batch), items, storage.shape.back()};
    }

    struct Collection {
      RuntimeIndex counts, upstream_status, status;
      std::int64_t items, capacity;
    };

    __global__ void initialize(Collection collection) {
      for (std::int64_t item = blockIdx.x * blockDim.x + threadIdx.x; item < collection.items;
           item += gridDim.x * blockDim.x) {
        const auto count = active_count(collection.counts, item, collection.capacity);
        const auto upstream = collection.upstream_status.data
                                  ? read<std::uint32_t>(collection.upstream_status, item)
                                  : 0;
        write<std::uint32_t>(
            collection.status,
            item,
            upstream | (count < 0 || count > collection.capacity ? CURF_SPARSE_INVALID_COUNT : 0));
      }
    }

    struct Gather {
      Collection collection;
      RuntimeIndex parent, slot, source, output;
      std::int64_t count, extent, parent_extent, components;
      bool batched, has_slots;
    };

    template <typename T, bool Attributes>
    __global__ void gather_rows(Gather op) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < op.count;
           index += gridDim.x * blockDim.x) {
        const std::int64_t width = max(std::int64_t{1}, op.components);
        const std::int64_t picked = index / width;
        const std::int64_t capacity = op.collection.capacity;
        const std::int64_t item = picked / capacity;
        const std::int64_t row = picked % capacity;
        const auto count = active_count(op.collection.counts, item, capacity);
        T result{};
        if constexpr (std::is_floating_point_v<T>) result = static_cast<T>(CUDART_NAN);
        if (row < count && count <= capacity) {
          const auto parent = read<std::int64_t>(op.parent, picked);
          if constexpr (Attributes) {
            const std::int64_t slot = op.has_slots ? read<std::int64_t>(op.slot, picked) : 0;
            if (parent >= 0 && parent < op.parent_extent && slot >= 0 && slot < op.extent) {
              if (op.components) {
                const std::int64_t source = (item * op.parent_extent + parent) * op.extent + slot;
                result = read<T>(op.source, source * op.components + index % width);
              }
            } else if (index % width == 0) {
              flag(op.collection.status, item, CURF_SPARSE_INVALID_INDEX);
            }
          } else {
            if (parent >= 0 && parent < op.extent)
              result = read<T>(op.source, (op.batched ? item * op.extent : 0) + parent);
            else
              flag(op.collection.status, item, CURF_SPARSE_INVALID_INDEX);
          }
        }
        if (op.components) write<T>(op.output, index, result);
      }
    }

    DLDataType attribute_dtype(const DLTensor* tensor) {
      if (!tensor) throw std::invalid_argument("Missing attribute tensor");
      const DLDataType dtype = tensor->dtype;
      if (dtype.code == kDLFloat) {
        static_cast<void>(real_bits(tensor));
      } else if ((dtype.code != kDLInt && dtype.code != kDLUInt) ||
                 (dtype.bits != 8 && dtype.bits != 16 && dtype.bits != 32 && dtype.bits != 64)) {
        throw std::invalid_argument("Unsupported detection attribute dtype");
      }
      return dtype;
    }

    Shape attribute_shape(const RuntimeLayout& parents,
                          const RuntimeLayout& source,
                          const Rows& layout,
                          bool has_slots) {
      const std::size_t rank = layout.batch.size() + (has_slots ? 2 : 1);
      if (source.shape.size() < rank ||
          !std::equal(layout.batch.begin(), layout.batch.end(), source.shape.begin()))
        throw std::invalid_argument(
            "Attribute source shape disagrees with batch, parent or child axes");
      Shape shape = parents.shape;
      shape.insert(shape.end(), source.shape.begin() + rank, source.shape.end());
      return shape;
    }

    bool batched_axis(const RuntimeLayout& axis, const Shape& batch) {
      if (axis.shape.size() == 1) return false;
      if (axis.shape.size() != batch.size() + 1 ||
          !std::equal(batch.begin(), batch.end(), axis.shape.begin()))
        throw std::invalid_argument("Source shape does not match collection dimensions");
      return true;
    }

    template <bool Attributes>
    void gather(const DLTensor* source,
                const DLTensor* parent,
                const DLTensor* slot,
                const DLTensor* count,
                const DLTensor* upstream_status,
                const DLTensor* output,
                const DLTensor* status,
                cudaStream_t stream) {
      const DLDataType dtype =
          Attributes ? attribute_dtype(source)
                     : DLDataType{kDLFloat, static_cast<std::uint8_t>(real_bits(source)), 1};
      const auto data = runtime_layout(source, dtype.code, dtype.bits);
      const auto parents = runtime_layout(parent, kDLInt, 64);
      const auto layout = rows(parents);
      const bool has_slots = slot != nullptr;
      const auto slots = optional(slot, kDLInt, 64, parents.shape);
      const auto counts = optional(count, kDLInt, 64, layout.batch);
      const auto upstream = optional(upstream_status, kDLUInt, 32, layout.batch);
      const Shape output_shape =
          Attributes ? attribute_shape(parents, data, layout, has_slots) : parents.shape;
      const auto result = role(output, dtype.code, dtype.bits, output_shape);
      const auto flags = role(status, kDLUInt, 32, layout.batch);

      const bool batched = !Attributes && batched_axis(data, layout.batch);

      disjoint({&data, &parents, &slots, &counts, &upstream}, {&result, &flags});
      check_stream_context(stream);
      const Collection collection{runtime_index(counts),
                                  runtime_index(upstream),
                                  runtime_index(flags),
                                  layout.items,
                                  layout.rows};
      if (layout.items) {
        initialize<<<blocks(layout.items), threads, 0, stream>>>(collection);
        cuda_check(cudaGetLastError());
      }
      if (!parents.count) return;
      const std::size_t batch_rank = layout.batch.size();
      const std::int64_t components =
          Attributes ? elements(Shape(output_shape.begin() + batch_rank + 1, output_shape.end()))
                     : 1;
      const std::int64_t work = components ? result.count : parents.count;
      const Gather args{
          collection,
          runtime_index(parents),
          runtime_index(slots),
          runtime_index(data),
          runtime_index(result),
          work,
          Attributes ? (has_slots ? data.shape[batch_rank + 1] : 1) : data.shape.back(),
          Attributes ? data.shape[batch_rank] : 1,
          components,
          batched,
          has_slots};
      const unsigned grid = blocks(work);
      if (dtype.code == kDLFloat && dtype.bits == 32)
        gather_rows<float, Attributes><<<grid, threads, 0, stream>>>(args);
      else if (dtype.code == kDLFloat)
        gather_rows<double, Attributes><<<grid, threads, 0, stream>>>(args);
      else if (dtype.bits == 8)
        gather_rows<std::uint8_t, Attributes><<<grid, threads, 0, stream>>>(args);
      else if (dtype.bits == 16)
        gather_rows<std::uint16_t, Attributes><<<grid, threads, 0, stream>>>(args);
      else if (dtype.bits == 32)
        gather_rows<std::uint32_t, Attributes><<<grid, threads, 0, stream>>>(args);
      else
        gather_rows<std::uint64_t, Attributes><<<grid, threads, 0, stream>>>(args);
      cuda_check(cudaGetLastError());
    }

    struct Expansion {
      Collection collection;
      RuntimeIndex children, upstream_overflow, parent, slot, count, overflow;
      std::int64_t capacity, child_extent;
      std::uint32_t partial;
    };

    constexpr std::uint64_t invalid_prefix = std::uint64_t{1} << 63;

    struct SaturatedCount {
      __host__ __device__ std::uint64_t operator()(std::uint64_t a, std::uint64_t b) const {
        return a >= invalid_prefix - b ? invalid_prefix : a + b;
      }
    };

    struct ParentCollection {
      std::int64_t capacity;
      __host__ __device__ std::int64_t operator()(std::int64_t index) const {
        return index / capacity;
      }
    };

    __global__ void read_child_counts(Expansion op, std::int64_t rows, std::uint64_t* prefix) {
      const std::int64_t available = op.collection.capacity;
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const std::int64_t active =
            active_count(op.collection.counts, index / available, available);
        std::uint64_t count = 0;
        if (index % available < active && active <= available) {
          const std::int64_t children = read<std::int64_t>(op.children, index);
          count = children < 0 || children > op.child_extent ? invalid_prefix : children;
        }
        prefix[index] = count;
      }
    }

    __global__ void finish_expansion(Expansion op, const std::uint64_t* prefix) {
      const std::int64_t available = op.collection.capacity;
      for (std::int64_t item = blockIdx.x * blockDim.x + threadIdx.x; item < op.collection.items;
           item += gridDim.x * blockDim.x) {
        const std::int64_t active = active_count(op.collection.counts, item, available);
        std::uint32_t status = op.collection.upstream_status.data
                                   ? read<std::uint32_t>(op.collection.upstream_status, item)
                                   : 0;
        bool overflow = op.upstream_overflow.data && read<std::uint8_t>(op.upstream_overflow, item);
        const std::uint64_t total = available ? prefix[(item + 1) * available - 1] : 0;
        std::int64_t written = 0;
        if (active >= 0 && active <= available && total < invalid_prefix) {
          const std::int64_t children = static_cast<std::int64_t>(total);
          overflow |= children > op.capacity;
          written = min(children, op.capacity);
        } else {
          status |= CURF_SPARSE_INVALID_COUNT;
        }
        if (overflow && op.partial == CURF_REQUIRE_COMPLETE) status |= CURF_SPARSE_INCOMPLETE;
        write<std::int64_t>(op.count, item, written);
        write<std::uint8_t>(op.overflow, item, overflow);
        write<std::uint32_t>(op.collection.status, item, status);
      }
    }

    __global__ void scatter_expansion(Expansion op,
                                      std::int64_t rows,
                                      const std::uint64_t* prefix) {
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < rows;
           index += gridDim.x * blockDim.x) {
        const std::int64_t item = index / op.capacity;
        const std::int64_t position = index % op.capacity;
        std::int64_t parent = -1, slot = -1;
        if (position < read<std::int64_t>(op.count, item)) {
          const auto* ends = prefix + item * op.collection.capacity;
          std::int64_t first = 0, last = op.collection.capacity;
          while (first < last) {
            const std::int64_t middle = first + (last - first) / 2;
            if (ends[middle] <= static_cast<std::uint64_t>(position))
              first = middle + 1;
            else
              last = middle;
          }
          parent = first;
          slot = position - (parent ? static_cast<std::int64_t>(ends[parent - 1]) : 0);
        }
        write<std::int64_t>(op.parent, index, parent);
        write<std::int64_t>(op.slot, index, slot);
      }
    }
  }  // namespace
}  // namespace curf::detail::detection

using namespace curf::detail;
using namespace curf::detail::detection;

extern "C" curf_status curf_lookup_detection_coordinates(const DLTensor* indices,
                                                         const DLTensor* valid_rows,
                                                         const DLTensor* axis,
                                                         const DLTensor* upstream_status,
                                                         const DLTensor* output,
                                                         const DLTensor* status,
                                                         cudaStream_t stream,
                                                         curf_error* error) {
  return guard_call("curf_lookup_detection_coordinates", error, [&] {
    gather<false>(axis, indices, nullptr, valid_rows, upstream_status, output, status, stream);
  });
}

extern "C" curf_status curf_gather_detection_results(const DLTensor* source,
                                                     const DLTensor* parent_rows,
                                                     const DLTensor* child_slots,
                                                     const DLTensor* valid_rows,
                                                     const DLTensor* upstream_status,
                                                     const DLTensor* output,
                                                     const DLTensor* status,
                                                     cudaStream_t stream,
                                                     curf_error* error) {
  return guard_call("curf_gather_detection_results", error, [&] {
    gather<true>(source,
                 parent_rows,
                 child_slots,
                 valid_rows,
                 upstream_status,
                 output,
                 status,
                 stream);
  });
}

extern "C" curf_status curf_expand_detection_results(const DLTensor* child_counts,
                                                     const DLTensor* valid_rows,
                                                     std::int64_t child_extent,
                                                     const DLTensor* upstream_status,
                                                     const DLTensor* upstream_overflow,
                                                     const DLTensor* parent_rows,
                                                     const DLTensor* child_slots,
                                                     const DLTensor* written_count,
                                                     const DLTensor* overflow,
                                                     const DLTensor* status,
                                                     std::uint32_t partial,
                                                     cudaStream_t stream,
                                                     curf_error* error) {
  return guard_call("curf_expand_detection_results", error, [&] {
    check_selection(CURF_DETECTION_SCAN_ORDER, partial);
    if (child_extent < 0) throw std::invalid_argument("Child extent must be nonnegative");
    const auto children = runtime_layout(child_counts, kDLInt, 64);
    const auto input = rows(children);
    const auto parents = runtime_layout(parent_rows, kDLInt, 64);
    const auto output = rows(parents);
    if (output.batch != input.batch) throw std::invalid_argument("Expansion batch shapes differ");
    const auto slots = role(child_slots, kDLInt, 64, parents.shape);
    const auto written = role(written_count, kDLInt, 64, input.batch);
    const auto overflow_out = role(overflow, kDLUInt, 8, input.batch);
    const auto status_out = role(status, kDLUInt, 32, input.batch);
    const auto valid = optional(valid_rows, kDLInt, 64, input.batch);
    const auto prior_status = optional(upstream_status, kDLUInt, 32, input.batch);
    const auto prior_overflow = optional(upstream_overflow, kDLUInt, 8, input.batch);
    disjoint({&children, &valid, &prior_status, &prior_overflow},
             {&parents, &slots, &written, &overflow_out, &status_out});
    check_stream_context(stream);
    if (!input.items) return;
    const Collection collection{runtime_index(valid),
                                runtime_index(prior_status),
                                runtime_index(status_out),
                                input.items,
                                input.rows};
    const Expansion args{collection,
                         runtime_index(children),
                         runtime_index(prior_overflow),
                         runtime_index(parents),
                         runtime_index(slots),
                         runtime_index(written),
                         runtime_index(overflow_out),
                         output.rows,
                         child_extent,
                         partial};
    Scratch counts(checked_span_multiply(children.count, sizeof(std::uint64_t)), stream);
    auto* prefix = counts.as<std::uint64_t>();
    if (children.count) {
      read_child_counts<<<blocks(children.count), threads, 0, stream>>>(args,
                                                                        children.count,
                                                                        prefix);
      cuda_check(cudaGetLastError());
      const auto batches =
          thrust::make_transform_iterator(thrust::counting_iterator<std::int64_t>(0),
                                          ParentCollection{input.rows});
      const auto scan = [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceScan::InclusiveScanByKey(scratch,
                                                   bytes,
                                                   batches,
                                                   prefix,
                                                   prefix,
                                                   SaturatedCount{},
                                                   children.count,
                                                   cuda::std::equal_to<>{},
                                                   stream);
      };
      std::size_t bytes = 0;
      cuda_check(scan(nullptr, bytes));
      Scratch scratch(bytes, stream);
      cuda_check(scan(scratch.as<void>(), bytes));
      scratch.close();
    }
    finish_expansion<<<blocks(input.items), threads, 0, stream>>>(args, prefix);
    cuda_check(cudaGetLastError());
    if (parents.count) {
      scatter_expansion<<<blocks(parents.count), threads, 0, stream>>>(args, parents.count, prefix);
      cuda_check(cudaGetLastError());
    }
    counts.close();
  });
}

static curf_status gather_requirements(const char* operation,
                                       bool has_slots,
                                       const DLTensor* source,
                                       const DLTensor* parent_rows,
                                       curf_processing_requirements* output,
                                       std::int64_t* shapes,
                                       std::uint64_t shape_capacity,
                                       curf_error* error) {
  return guard_call(operation, error, [&] {
    const DLDataType dtype = attribute_dtype(source);
    const auto values = runtime_layout(source, dtype.code, dtype.bits, false);
    const auto parents = runtime_layout(parent_rows, kDLInt, 64, false);
    const auto layout = rows(parents);
    const Shape shape = attribute_shape(parents, values, layout, has_slots);
    const curf_processing_requirements result{requirement(shape, dtype.code, dtype.bits),
                                              requirement(layout.batch, kDLUInt, 32),
                                              CURF_REQUIREMENTS_HAS_VALIDATION_STATUS};
    publish_shapes(output, sizeof(result), parent_rows, {&shape}, shapes, shape_capacity, source);
    *output = result;
  });
}

extern "C" curf_status curf_gather_detection_requirements(const DLTensor* source,
                                                          const DLTensor* parent_rows,
                                                          curf_processing_requirements* output,
                                                          std::int64_t* shapes,
                                                          std::uint64_t shape_capacity,
                                                          curf_error* error) {
  return gather_requirements("curf_gather_detection_requirements",
                             true,
                             source,
                             parent_rows,
                             output,
                             shapes,
                             shape_capacity,
                             error);
}

extern "C" curf_status curf_gather_parent_requirements(const DLTensor* source,
                                                       const DLTensor* parent_rows,
                                                       curf_processing_requirements* output,
                                                       std::int64_t* shapes,
                                                       std::uint64_t shape_capacity,
                                                       curf_error* error) {
  return gather_requirements("curf_gather_parent_requirements",
                             false,
                             source,
                             parent_rows,
                             output,
                             shapes,
                             shape_capacity,
                             error);
}

extern "C" curf_status curf_detection_mapping_requirements(const DLTensor* indices,
                                                           const DLTensor* values,
                                                           curf_processing_requirements* output,
                                                           std::int64_t* shapes,
                                                           std::uint64_t shape_capacity,
                                                           curf_error* error) {
  return guard_call("curf_detection_mapping_requirements", error, [&] {
    const auto input = runtime_layout(indices, kDLInt, 64, false);
    const auto layout = rows(input);
    const auto bits = static_cast<std::uint8_t>(real_bits(values));
    const auto axis = runtime_layout(values, kDLFloat, bits, false);
    batched_axis(axis, layout.batch);
    const curf_processing_requirements result{requirement(input.shape, kDLFloat, bits),
                                              requirement(layout.batch, kDLUInt, 32),
                                              CURF_REQUIREMENTS_HAS_VALIDATION_STATUS};
    publish_shapes(output, sizeof(result), indices, {&input.shape}, shapes, shape_capacity, values);
    *output = result;
  });
}

extern "C" curf_status curf_expand_detection_requirements(const DLTensor* child_counts,
                                                          std::int64_t capacity,
                                                          curf_expansion_requirements* output,
                                                          std::int64_t* shapes,
                                                          std::uint64_t shape_capacity,
                                                          curf_error* error) {
  return guard_call("curf_expand_detection_requirements", error, [&] {
    const auto input = runtime_layout(child_counts, kDLInt, 64, false);
    const auto layout = rows(input);
    Shape expanded = layout.batch;
    expanded.push_back(capacity);
    const auto rows_requirement = requirement(expanded, kDLInt, 64);
    const curf_expansion_requirements result{rows_requirement,
                                             rows_requirement,
                                             requirement(layout.batch, kDLInt, 64),
                                             requirement(layout.batch, kDLUInt, 8),
                                             requirement(layout.batch, kDLUInt, 32)};
    publish_shapes(output,
                   sizeof(result),
                   child_counts,
                   {&expanded, &layout.batch},
                   shapes,
                   shape_capacity);
    *output = result;
  });
}
