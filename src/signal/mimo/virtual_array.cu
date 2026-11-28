// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cuda/std/complex>
#include <limits>
#include <memory>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/position_groups.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/runtime_layout.hpp"
#include "virtual_map.hpp"

curf_virtual_channel_assembly::~curf_virtual_channel_assembly() {
  if (storage) (void)cudaFree(storage);
}

void curf_virtual_channel_assembly::check_device() const {
  int active = -1;
  curf::detail::cuda_check(cudaGetDevice(&active));
  if (active != device) throw std::invalid_argument("Virtual assembly device differs");
}

namespace curf::detail {
  namespace {
    bool finite(curf_array_position p) {
      return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
    }

    using position_groups::no_member;
    using position_groups::RepresentativeGrid;

    VirtualMapping mapping(curf_virtual_geometry array) {
      const auto [tx, m, rx, n, policy] = array;
      if (!tx || !rx || !m || !n || m > (INT64_MAX / sizeof(curf_array_position)) / n ||
          policy > CURF_ASSEMBLY_AVERAGE)
        throw std::invalid_argument("Invalid virtual geometry extents or policy");
      const bool keep = policy <= CURF_ASSEMBLY_KEEP_ALL;
      const bool average = policy == CURF_ASSEMBLY_AVERAGE;
      const auto pairs = static_cast<std::size_t>(m * n);
      VirtualMapping result{};
      result.tx = static_cast<std::int64_t>(m);
      result.rx = static_cast<std::int64_t>(n);
      result.positions.reserve(pairs);
      result.members.reserve(pairs);
      result.offsets.reserve(pairs + 1);
      std::vector<curf_array_position> default_representatives;
      auto& representatives = keep ? default_representatives : result.positions;
      RepresentativeGrid grid;
      std::vector<std::size_t> group_heads, group_tails, next_member;
      if (average) {
        group_heads.reserve(pairs);
        group_tails.reserve(pairs);
        next_member.resize(pairs, no_member);
      }
      for (std::uint64_t t = 0; t < m; ++t) {
        for (std::uint64_t r = 0; r < n; ++r) {
          const curf_array_position p{tx[t].x + rx[r].x, tx[t].y + rx[r].y, tx[t].z + rx[r].z};
          if (!finite(p)) throw std::invalid_argument("Virtual position is nonfinite");
          const std::size_t channel = t * n + r;
          if (keep) {
            result.positions.push_back(p);
            result.members.push_back(static_cast<std::int64_t>(channel));
            result.offsets.push_back(static_cast<std::int64_t>(channel + 1));
          }
          if (policy == CURF_ASSEMBLY_KEEP_ALL) continue;
          const auto existing = representatives.size();
          const auto rep = grid.find_or_insert(p, representatives);
          if (average) {
            if (rep == existing) {
              group_heads.push_back(channel);
              group_tails.push_back(channel);
            } else {
              next_member[group_tails[rep]] = channel;
              group_tails[rep] = channel;
            }
          } else if (!keep && rep == existing) {
            result.members.push_back(static_cast<std::int64_t>(channel));
            result.offsets.push_back(static_cast<std::int64_t>(result.members.size()));
          }
        }
      }
      if (average) {
        for (auto head : group_heads) {
          for (auto member = head; member != no_member; member = next_member[member])
            result.members.push_back(static_cast<std::int64_t>(member));
          result.offsets.push_back(static_cast<std::int64_t>(result.members.size()));
        }
      }
      result.unique_count = policy == CURF_ASSEMBLY_KEEP_ALL ? pairs : representatives.size();
      return result;
    }

    void geometry(std::span<const curf_array_position> positions,
                  double wavelength,
                  curf_array_position* output,
                  std::uint64_t capacity,
                  std::uint64_t* channels) {
      if (!std::isfinite(wavelength) || wavelength <= 0 || !channels || (!output && capacity) ||
          (output && capacity < positions.size()))
        throw std::invalid_argument("Invalid wavelength or geometry output");
      const auto values = std::span(output, output ? positions.size() : 0);
      require_disjoint_metadata(metadata_region_for(values),
                                metadata_region_for(std::span(channels, 1)));
      if (output) std::copy(positions.begin(), positions.end(), output);
      *channels = positions.size();
    }

    std::vector<std::int64_t> firing_slots(const std::int64_t* order, std::uint64_t m) {
      if (!order) throw std::invalid_argument("TDM assembly requires a schedule");
      std::vector<std::int64_t> slots(m, -1);
      for (std::uint64_t slot = 0; slot < m; ++slot) {
        const std::int64_t tx = order[slot];
        if (tx < 0 || static_cast<std::uint64_t>(tx) >= m || slots[tx] != -1)
          throw std::invalid_argument("TDM schedule must be a permutation");
        slots[tx] = static_cast<std::int64_t>(slot);
      }
      return slots;
    }

    struct AssemblyShape {
      RuntimeLayout input;
      std::vector<std::int64_t> output;
      int tx, rx, channel_axis;
    };

    AssemblyShape describe(const DLTensor* input,
                           std::uint64_t m,
                           std::uint64_t n,
                           std::size_t channels,
                           int tx,
                           int rx,
                           bool execute) {
      if (!input || input->ndim < 2 || (input->dtype.bits != 64 && input->dtype.bits != 128))
        throw std::invalid_argument("Virtual assembly requires a complex TX/RX tensor");
      auto layout = runtime_layout(input, kDLComplex, input->dtype.bits, execute);
      if (tx < 0) tx += input->ndim;
      if (rx < 0) rx += input->ndim;
      if (tx < 0 || rx < 0 || tx >= input->ndim || rx >= input->ndim || tx == rx ||
          static_cast<std::uint64_t>(layout.shape[tx]) != m ||
          static_cast<std::uint64_t>(layout.shape[rx]) != n)
        throw std::invalid_argument("Virtual assembly axes disagree with geometry");
      auto output = layout.shape;
      output[tx] = static_cast<std::int64_t>(channels);
      output.erase(output.begin() + rx);
      return {std::move(layout), std::move(output), tx, rx, tx - (rx < tx)};
    }

    template <typename T>
    __global__ void assemble(RuntimeIndex in,
                             RuntimeIndex out,
                             std::int64_t tx_stride,
                             std::int64_t rx_stride,
                             std::int64_t rx,
                             const std::int64_t* offsets,
                             const std::int64_t* members,
                             std::int64_t channels,
                             std::int64_t trailing,
                             std::int64_t size) {
      using Complex = cuda::std::complex<T>;
      const std::int64_t step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
           i += step) {
        const std::int64_t channel = (i / trailing) % channels;
        const std::int64_t base = in.offset((i / trailing / channels) * trailing + i % trailing);
        Complex sum{};
        const std::int64_t begin = offsets[channel], end = offsets[channel + 1];
        if (end == begin + 1) {
          const std::int64_t member = members[begin];
          const std::int64_t offset = base + (member / rx) * tx_stride + (member % rx) * rx_stride;
          static_cast<Complex*>(out.data)[out.offset(i)] =
              static_cast<const Complex*>(in.data)[offset];
          continue;
        }
        for (auto j = begin; j < end; ++j) {
          const std::int64_t member = members[j];
          const std::int64_t offset = base + (member / rx) * tx_stride + (member % rx) * rx_stride;
          sum += static_cast<const Complex*>(in.data)[offset] / static_cast<T>(end - begin);
        }
        static_cast<Complex*>(out.data)[out.offset(i)] = sum;
      }
    }

    void publish_assembly_requirements(const DLTensor* input,
                                       std::uint64_t m,
                                       std::uint64_t n,
                                       std::size_t channels,
                                       int tx,
                                       int rx,
                                       curf_tensor_requirements* output,
                                       std::int64_t* shape,
                                       std::uint64_t capacity,
                                       std::span<const MetadataRegion> geometry_metadata) {
      const auto desc = describe(input, m, n, channels, tx, rx, false);
      const int bytes = input->dtype.bits / 8;
      std::vector borrowed{
          metadata_region_for(std::span(input, 1)),
          metadata_region_for(std::span(input->shape, input->ndim)),
          metadata_region_for(std::span(input->strides, input->strides ? input->ndim : 0))};
      borrowed.insert(borrowed.end(), geometry_metadata.begin(), geometry_metadata.end());
      prepare_tensor_requirements(input->dtype,
                                  desc.output,
                                  bytes,
                                  bytes,
                                  output,
                                  shape,
                                  capacity,
                                  borrowed)
          .publish();
    }

    struct AssemblyLaunch {
      RuntimeIndex input, output;
      std::int64_t tx_stride, rx_stride, trailing, count;
      bool single_precision;
    };

    AssemblyLaunch validate_assembly(const DLTensor* input,
                                     VirtualDimensions dims,
                                     const DLTensor* output,
                                     int tx,
                                     int rx) {
      auto desc = describe(input, dims.tx, dims.rx, dims.channels, tx, rx, true);
      const auto out = runtime_layout(output, kDLComplex, input->dtype.bits);
      if (out.shape != desc.output || metadata_regions_overlap(desc.input.region, out.region))
        throw std::invalid_argument("Virtual assembly output shape or alias is invalid");
      if (!out.count) return {};
      const std::int64_t tx_stride = desc.input.strides[desc.tx],
                         rx_stride = desc.input.strides[desc.rx];
      desc.input.shape[desc.tx] = desc.input.shape[desc.rx] = 1;
      std::int64_t trailing = 1;
      for (std::size_t axis = desc.channel_axis + 1; axis < out.shape.size(); ++axis)
        trailing *= out.shape[axis];
      return {runtime_index(desc.input),
              runtime_index(out),
              tx_stride,
              rx_stride,
              trailing,
              out.count,
              input->dtype.bits == 64};
    }

    void submit_assembly(const AssemblyLaunch& launch,
                         const DeviceVirtualMap& map,
                         cudaStream_t stream) {
      if (!launch.count) return;
      const auto blocks =
          static_cast<unsigned>(std::min<std::int64_t>(1 + (launch.count - 1) / 256, 65535));
      if (launch.single_precision)
        assemble<float><<<blocks, 256, 0, stream>>>(launch.input,
                                                    launch.output,
                                                    launch.tx_stride,
                                                    launch.rx_stride,
                                                    map.rx,
                                                    map.offsets,
                                                    map.members,
                                                    map.channels,
                                                    launch.trailing,
                                                    launch.count);
      else
        assemble<double><<<blocks, 256, 0, stream>>>(launch.input,
                                                     launch.output,
                                                     launch.tx_stride,
                                                     launch.rx_stride,
                                                     map.rx,
                                                     map.offsets,
                                                     map.members,
                                                     map.channels,
                                                     launch.trailing,
                                                     launch.count);
      cuda_check(cudaGetLastError());
    }
  }  // namespace

  void warn_if_omitted(const VirtualMapping& map, curf_assembly_policy policy) {
    if (policy == CURF_ASSEMBLY_DEFAULT && map.unique_count != map.positions.size())
      std::fprintf(
          stderr,
          "cuRF: %zu virtual TX/RX pairs map to %zu coincident groups. "
          "Keeping all channels. Select an explicit assembly policy to suppress this warning.\n",
          map.positions.size(),
          map.unique_count);
  }

  namespace {
    std::size_t map_bytes(const VirtualMapping& map) {
      return (map.offsets.size() + map.members.size() + map.slots.size()) * sizeof(std::int64_t);
    }

    DeviceVirtualMap upload_map(VirtualMapping& map, void* storage, cudaStream_t stream) {
      const auto dims = map.dimensions();
      const std::size_t offsets_count = map.offsets.size();
      const std::size_t members_count = map.members.size();
      const std::size_t bytes = map_bytes(map);
      map.offsets.reserve(bytes / sizeof(std::int64_t));
      map.offsets.insert(map.offsets.end(), map.members.begin(), map.members.end());
      map.offsets.insert(map.offsets.end(), map.slots.begin(), map.slots.end());
      try {
        cuda_check(
            cudaMemcpyAsync(storage, map.offsets.data(), bytes, cudaMemcpyHostToDevice, stream));
        cuda_check(cudaStreamSynchronize(stream));
      } catch (...) {
        // A partially submitted transfer can still reference the host staging.
        (void)cudaStreamSynchronize(stream);
        throw;
      }
      const auto* offsets = static_cast<const std::int64_t*>(storage);
      const std::int64_t* members = offsets + offsets_count;
      return {dims.tx,
              dims.rx,
              dims.channels,
              offsets,
              members,
              map.slots.empty() ? nullptr : members + members_count};
    }

    template <typename Assembly = curf_virtual_channel_assembly>
    std::unique_ptr<Assembly> prepare_assembly(VirtualMapping& map, cudaStream_t stream) {
      auto result = std::make_unique<Assembly>();
      cuda_check(cudaGetDevice(&result->device));
      cuda_check(cudaMalloc(&result->storage, map_bytes(map)));
      const auto view = upload_map(map, result->storage, stream);
      result->tx = view.tx;
      result->rx = view.rx;
      result->offsets = view.offsets;
      result->members = view.members;
      result->firing_slots = view.firing_slots;
      result->positions = std::move(map.positions);
      return result;
    }
  }  // namespace

  TemporaryVirtualMap::TemporaryVirtualMap(VirtualMapping& map, cudaStream_t stream)
      : storage(map_bytes(map), current_device_pool(), stream),
        view(upload_map(map, storage.data, stream)) {}

  VirtualMapping make_virtual_mapping(curf_virtual_geometry geometry) { return mapping(geometry); }

  VirtualMapping make_tdm_virtual_mapping(curf_tdm_geometry config) {
    if (config.schedule.transmitters != config.array.tx_count)
      throw std::invalid_argument("TX schedule disagrees with geometry");
    auto map = mapping(config.array);
    map.slots = firing_slots(config.schedule.firing_order, config.schedule.transmitters);
    return map;
  }
}  // namespace curf::detail

using namespace curf::detail;

extern "C" curf_status curf_virtual_array(curf_virtual_geometry array,
                                          double wavelength,
                                          curf_array_position* output,
                                          uint64_t capacity,
                                          uint64_t* channels,
                                          curf_error* error) {
  return guard_call("curf_virtual_array", error, [&] {
    const auto map = mapping(array);
    geometry(map.positions, wavelength, output, capacity, channels);
    if (output) warn_if_omitted(map, array.policy);
  });
}

extern "C" curf_status curf_virtual_channel_assembly_create(curf_virtual_geometry array,
                                                            cudaStream_t stream,
                                                            curf_virtual_channel_assembly** output,
                                                            curf_error* error) {
  return guard_call("curf_virtual_channel_assembly_create", error, [&] {
    if (!output) throw std::invalid_argument("Virtual assembly destination is required");
    auto map = mapping(array);
    check_stream_context(stream);
    reject_capture(stream);
    warn_if_omitted(map, array.policy);
    *output = prepare_assembly(map, stream).release();
  });
}

extern "C" curf_status curf_tdm_virtual_channel_assembly_create(
    curf_tdm_geometry config,
    cudaStream_t stream,
    curf_tdm_virtual_channel_assembly** output,
    curf_error* error) {
  return guard_call("curf_tdm_virtual_channel_assembly_create", error, [&] {
    if (!output) throw std::invalid_argument("TDM assembly requires a schedule and destination");
    auto map = make_tdm_virtual_mapping(config);
    check_stream_context(stream);
    reject_capture(stream);
    warn_if_omitted(map, config.array.policy);
    *output = prepare_assembly<curf_tdm_virtual_channel_assembly>(map, stream).release();
  });
}

extern "C" void curf_virtual_channel_assembly_destroy(curf_virtual_channel_assembly* assembly) {
  delete assembly;
}

extern "C" void curf_tdm_virtual_channel_assembly_destroy(
    curf_tdm_virtual_channel_assembly* assembly) {
  delete assembly;
}

extern "C" const curf_virtual_channel_assembly* curf_tdm_virtual_channel_assembly_as_virtual(
    const curf_tdm_virtual_channel_assembly* assembly) {
  return assembly;
}

extern "C" curf_status curf_virtual_channel_assembly_geometry(
    const curf_virtual_channel_assembly* assembly,
    double wavelength,
    curf_array_position* output,
    uint64_t capacity,
    uint64_t* channels,
    curf_error* error) {
  return guard_call("curf_virtual_channel_assembly_geometry", error, [&] {
    if (!assembly) throw std::invalid_argument("Virtual assembly preparation is required");
    geometry(assembly->positions, wavelength, output, capacity, channels);
  });
}

extern "C" curf_status curf_assemble_virtual_prepared(const DLTensor* input,
                                                      const curf_virtual_channel_assembly* assembly,
                                                      const DLTensor* output,
                                                      int32_t tx,
                                                      int32_t rx,
                                                      cudaStream_t stream,
                                                      curf_error* error) {
  return guard_call("curf_assemble_virtual_prepared", error, [&] {
    if (!assembly || !input || !output)
      throw std::invalid_argument("Prepared virtual assembly requires a map, input and output");
    check_stream_context(stream);
    assembly->check_device();
    const auto launch = validate_assembly(input, virtual_dimensions(*assembly), output, tx, rx);
    submit_assembly(launch, device_virtual_map(*assembly), stream);
  });
}

extern "C" curf_status curf_assemble_virtual(const DLTensor* input,
                                             curf_virtual_geometry array,
                                             const DLTensor* output,
                                             int32_t tx_axis,
                                             int32_t rx_axis,
                                             cudaStream_t stream,
                                             curf_error* error) {
  return guard_call("curf_assemble_virtual", error, [&] {
    if (!input || !output)
      throw std::invalid_argument("Virtual assembly requires input and output");
    auto map = mapping(array);
    check_stream_context(stream);
    reject_capture(stream);
    const auto launch = validate_assembly(input, map.dimensions(), output, tx_axis, rx_axis);
    warn_if_omitted(map, array.policy);
    if (!launch.count) return;
    TemporaryVirtualMap temporary(map, stream);
    submit_assembly(launch, temporary.view, stream);
    temporary.storage.release();
  });
}

extern "C" curf_status curf_assemble_virtual_requirements(const DLTensor* input,
                                                          curf_virtual_geometry array,
                                                          curf_tensor_requirements* output,
                                                          int64_t* shape,
                                                          uint64_t capacity,
                                                          int32_t tx_axis,
                                                          int32_t rx_axis,
                                                          curf_error* error) {
  return guard_call("curf_assemble_virtual_requirements", error, [&] {
    const auto map = mapping(array);
    const std::array borrowed{metadata_region_for(std::span(array.tx, array.tx_count)),
                              metadata_region_for(std::span(array.rx, array.rx_count))};
    publish_assembly_requirements(input,
                                  array.tx_count,
                                  array.rx_count,
                                  map.positions.size(),
                                  tx_axis,
                                  rx_axis,
                                  output,
                                  shape,
                                  capacity,
                                  borrowed);
  });
}

extern "C" curf_status curf_assemble_virtual_prepared_requirements(
    const DLTensor* input,
    const curf_virtual_channel_assembly* assembly,
    curf_tensor_requirements* output,
    int64_t* shape,
    uint64_t capacity,
    int32_t tx_axis,
    int32_t rx_axis,
    curf_error* error) {
  return guard_call("curf_assemble_virtual_prepared_requirements", error, [&] {
    if (!assembly) throw std::invalid_argument("Virtual assembly preparation is required");
    publish_assembly_requirements(input,
                                  assembly->tx,
                                  assembly->rx,
                                  assembly->positions.size(),
                                  tx_axis,
                                  rx_axis,
                                  output,
                                  shape,
                                  capacity,
                                  {});
  });
}
