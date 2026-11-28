// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cmath>
#include <cuda/std/complex>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/tdm.h"
#include "tdm_math.cuh"

namespace curf::detail {
  namespace {
    enum class Operation { deinterleave_tdm, interleave_tdm, compensate_tdm };

    int checked_axis(int axis, int rank) {
      if (axis < 0) axis += rank;
      if (axis < 0 || axis >= rank) throw std::invalid_argument("Invalid TDM axis");
      return axis;
    }

    struct TdmAxes {
      int tx = 0;
      int slow_time = 0;
      int doppler = 0;
    };

    struct Layout {
      RuntimeLayout input;
      std::vector<std::int64_t> shape;
      int tx_axis;
      int chronological_axis;
      int doppler_axis;
    };

    Layout describe(Operation op,
                    const DLTensor* input,
                    std::span<const std::int64_t> order,
                    TdmAxes axes,
                    std::uint32_t principal,
                    curf_spectrum_ordering ordering,
                    bool execution) {
      if (!input || order.empty()) throw std::invalid_argument("TDM requires input and schedule");
      std::vector<bool> seen(order.size());
      for (const std::int64_t tx : order) {
        if (tx < 0 || static_cast<std::uint64_t>(tx) >= order.size() || seen[tx])
          throw std::invalid_argument("TDM schedule must be a permutation");
        seen[tx] = true;
      }
      const DLDataType type = input->dtype;
      const bool complex = type.code == kDLComplex && (type.bits == 64 || type.bits == 128);
      const bool real = type.code == kDLFloat && (type.bits == 32 || type.bits == 64);
      if (!complex && (!real || op == Operation::compensate_tdm))
        throw std::invalid_argument("Invalid TDM sample dtype");
      auto layout = runtime_layout(input, type.code, type.bits, execution);
      auto shape = layout.shape;
      const auto count = static_cast<std::int64_t>(order.size());
      if (op == Operation::deinterleave_tdm) {
        if (input->ndim == INT32_MAX) throw std::invalid_argument("TDM rank overflows");
        const int time = checked_axis(axes.slow_time, input->ndim);
        const int tx = checked_axis(axes.tx, input->ndim + 1);
        if (!shape[time] || shape[time] % count)
          throw std::invalid_argument("TDM input must have complete TX periods");
        shape[time] /= count;
        shape.insert(shape.begin() + tx, count);
        return {std::move(layout), std::move(shape), tx, time, -1};
      }
      const int tx = checked_axis(axes.tx, input->ndim);
      const int time = checked_axis(op == Operation::interleave_tdm ? axes.slow_time : axes.doppler,
                                    input->ndim);
      if (tx == time || shape[tx] != count || !shape[time])
        throw std::invalid_argument("TDM axes or extents disagree with the schedule");
      if (op == Operation::interleave_tdm) {
        if (shape[time] > INT64_MAX / count)
          throw std::invalid_argument("TDM chronological extent overflows");
        shape[time] *= count;
        shape.erase(shape.begin() + tx);
      } else if (principal != CURF_ASSUME_PRINCIPAL_INTERVAL ||
                 (ordering != CURF_SPECTRUM_CENTERED && ordering != CURF_SPECTRUM_UNCENTERED)) {
        throw std::invalid_argument(
            "TDM compensation requires a principal interval and FFT ordering");
      }
      return {std::move(layout),
              std::move(shape),
              tx,
              op == Operation::interleave_tdm ? time - (tx < time) : -1,
              op == Operation::compensate_tdm ? time : -1};
    }

    std::span<const std::int64_t> schedule(const std::int64_t* order, std::uint64_t count) {
      if (!order || !count || count > INT64_MAX / sizeof(*order))
        throw std::invalid_argument("Invalid TDM schedule storage");
      return {order, count};
    }

    std::int64_t trailing_extent(const RuntimeLayout& layout, int axis) {
      std::int64_t trailing = 1;
      for (std::size_t dim = axis + 1; dim < layout.shape.size(); ++dim)
        trailing *= layout.shape[dim];
      return trailing;
    }

    struct ScheduleIndex {
      const std::int64_t* slots;
      std::int64_t transmitters;
      std::int64_t tx_trailing;
    };

    constexpr std::size_t kInlineTdmSlotCapacity = 512;
    struct InlineSchedule {
      std::uint16_t slots[kInlineTdmSlotCapacity]{};
      std::int64_t transmitters;
      std::int64_t tx_trailing;
    };
    static_assert(sizeof(InlineSchedule) <= 1056);
    static_assert(2 * sizeof(RuntimeIndex) + sizeof(InlineSchedule) + 3 * sizeof(std::int64_t) +
                      alignof(std::int64_t) <=
                  4096);

    template <typename Word, bool Split, typename Schedule>
    __global__ void copy_slots(const __grid_constant__ RuntimeIndex grouped,
                               const __grid_constant__ RuntimeIndex chronological,
                               const __grid_constant__ Schedule schedule,
                               std::int64_t count,
                               std::int64_t time_trailing) {
      const std::int64_t step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < count;
           i += step) {
        const std::int64_t tx = i / schedule.tx_trailing % schedule.transmitters;
        const std::int64_t without_tx =
            i / schedule.tx_trailing / schedule.transmitters * schedule.tx_trailing +
            i % schedule.tx_trailing;
        const std::int64_t chronological_i =
            (without_tx / time_trailing * schedule.transmitters + schedule.slots[tx]) *
                time_trailing +
            without_tx % time_trailing;
        const std::int64_t group_offset = grouped.offset(i);
        const std::int64_t time_offset = chronological.offset(chronological_i);
        if constexpr (Split)
          static_cast<Word*>(grouped.data)[group_offset] =
              static_cast<const Word*>(chronological.data)[time_offset];
        else
          static_cast<Word*>(chronological.data)[time_offset] =
              static_cast<const Word*>(grouped.data)[group_offset];
      }
    }

    template <typename T, typename Schedule>
    __global__ void rotate(const __grid_constant__ RuntimeIndex in,
                           const __grid_constant__ RuntimeIndex out,
                           const __grid_constant__ Schedule schedule,
                           std::int64_t count,
                           std::int64_t doppler_trailing,
                           std::int64_t doppler,
                           bool centered) {
      using Complex = cuda::std::complex<T>;
      const std::int64_t step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < count;
           i += step) {
        const std::int64_t tx = i / schedule.tx_trailing % schedule.transmitters;
        const std::int64_t bin = i / doppler_trailing % doppler;
        const std::int64_t signed_bin = tdm_signed_bin(bin, doppler, centered);
        const double phase = tdm_slot_scale(schedule.slots[tx], schedule.transmitters) *
                             static_cast<double>(signed_bin) / static_cast<double>(doppler);
        double sine, cosine;
        sincos(phase, &sine, &cosine);
        static_cast<Complex*>(out.data)[out.offset(i)] =
            static_cast<const Complex*>(in.data)[in.offset(i)] *
            Complex(static_cast<T>(cosine), static_cast<T>(sine));
      }
    }

    template <bool Split, typename Schedule>
    void copy_layout(const RuntimeLayout& input,
                     const RuntimeLayout& output,
                     const Layout& layout,
                     const Schedule& schedule,
                     int bytes,
                     unsigned blocks,
                     cudaStream_t stream) {
      const RuntimeLayout& grouped = Split ? output : input;
      const RuntimeLayout& chronological = Split ? input : output;
      const RuntimeIndex group_index = runtime_index(grouped);
      const RuntimeIndex time_index = runtime_index(chronological);
      const std::int64_t trailing = trailing_extent(chronological, layout.chronological_axis);
      switch (bytes) {
        case 4:
          copy_slots<std::uint32_t, Split><<<blocks, 256, 0, stream>>>(group_index,
                                                                       time_index,
                                                                       schedule,
                                                                       grouped.count,
                                                                       trailing);
          break;
        case 8:
          copy_slots<std::uint64_t, Split><<<blocks, 256, 0, stream>>>(group_index,
                                                                       time_index,
                                                                       schedule,
                                                                       grouped.count,
                                                                       trailing);
          break;
        case 16:
          copy_slots<ulonglong2, Split><<<blocks, 256, 0, stream>>>(group_index,
                                                                    time_index,
                                                                    schedule,
                                                                    grouped.count,
                                                                    trailing);
          break;
      }
    }

    void execute(Operation op,
                 const DLTensor* input,
                 const DLTensor* output,
                 std::span<const std::int64_t> order,
                 TdmAxes axes,
                 std::uint32_t principal,
                 curf_spectrum_ordering ordering,
                 cudaStream_t stream) {
      const auto layout = describe(op, input, order, axes, principal, ordering, true);
      const auto out = runtime_layout(output, input->dtype.code, input->dtype.bits);
      if (out.shape != layout.shape || metadata_regions_overlap(layout.input.region, out.region))
        throw std::invalid_argument("Invalid TDM output shape or alias");
      check_stream_context(stream);
      const bool inline_slots = order.size() <= kInlineTdmSlotCapacity;
      if (!inline_slots) reject_capture(stream);
      if (!out.count) return;
      const auto transmitters = static_cast<std::int64_t>(order.size());
      const auto& grouped = op == Operation::deinterleave_tdm ? out : layout.input;
      const std::int64_t tx_trailing = trailing_extent(grouped, layout.tx_axis);
      const auto blocks =
          static_cast<unsigned>(std::min<std::int64_t>(1 + (out.count - 1) / 256, 65535));
      const int sample_bytes = input->dtype.bits / 8;
      const auto submit = [&](const auto& schedule) {
        if (op == Operation::compensate_tdm) {
          const RuntimeIndex src = runtime_index(layout.input);
          const RuntimeIndex dst = runtime_index(out);
          const std::int64_t trailing = trailing_extent(out, layout.doppler_axis);
          const std::int64_t doppler = out.shape[layout.doppler_axis];
          const bool centered = ordering == CURF_SPECTRUM_CENTERED;
          if (sample_bytes == 8)
            rotate<float><<<blocks, 256, 0, stream>>>(src,
                                                      dst,
                                                      schedule,
                                                      out.count,
                                                      trailing,
                                                      doppler,
                                                      centered);
          else
            rotate<double><<<blocks, 256, 0, stream>>>(src,
                                                       dst,
                                                       schedule,
                                                       out.count,
                                                       trailing,
                                                       doppler,
                                                       centered);
        } else if (op == Operation::deinterleave_tdm) {
          copy_layout<true>(layout.input, out, layout, schedule, sample_bytes, blocks, stream);
        } else {
          copy_layout<false>(layout.input, out, layout, schedule, sample_bytes, blocks, stream);
        }
        cuda_check(cudaGetLastError());
      };
      if (inline_slots) {
        InlineSchedule schedule{{}, transmitters, tx_trailing};
        for (std::size_t slot = 0; slot < order.size(); ++slot)
          schedule.slots[order[slot]] = static_cast<std::uint16_t>(slot);
        submit(schedule);
        return;
      }

      std::vector<std::int64_t> slots(order.size());
      for (std::size_t slot = 0; slot < order.size(); ++slot)
        slots[order[slot]] = static_cast<std::int64_t>(slot);
      const cudaMemPool_t pool = current_device_pool();
      const std::size_t bytes = slots.size() * sizeof(slots.front());
      AsyncMemory storage(bytes, pool, stream);
      try {
        cuda_check(
            cudaMemcpyAsync(storage.data, slots.data(), bytes, cudaMemcpyHostToDevice, stream));
        cuda_check(cudaStreamSynchronize(stream));
      } catch (...) {
        // Keep the host schedule alive through any partially submitted transfer.
        (void)cudaStreamSynchronize(stream);
        throw;
      }
      const auto* device_slots = static_cast<const std::int64_t*>(storage.data);
      submit(ScheduleIndex{device_slots, transmitters, tx_trailing});
      storage.release();
    }

    void requirements(Operation op,
                      const DLTensor* input,
                      curf_tensor_requirements* result,
                      std::int64_t* storage,
                      std::uint64_t capacity,
                      std::span<const std::int64_t> order,
                      TdmAxes axes,
                      std::uint32_t principal,
                      curf_spectrum_ordering ordering) {
      const auto layout = describe(op, input, order, axes, principal, ordering, false);
      const int bytes = input->dtype.bits / 8;
      const std::array borrowed{
          metadata_region_for(std::span(input, 1)),
          metadata_region_for(std::span(input->shape, input->ndim)),
          metadata_region_for(std::span(input->strides, input->strides ? input->ndim : 0)),
          metadata_region_for(order)};
      prepare_tensor_requirements(input->dtype,
                                  layout.shape,
                                  bytes,
                                  bytes,
                                  result,
                                  storage,
                                  capacity,
                                  borrowed)
          .publish();
    }
  }  // namespace
}  // namespace curf::detail

using namespace curf::detail;

extern "C" curf_status curf_deinterleave_tdm(const DLTensor* input,
                                             const DLTensor* output,
                                             curf_tdm_schedule firing,
                                             int32_t slow_time_axis,
                                             int32_t tx_output_axis,
                                             cudaStream_t stream,
                                             curf_error* error) {
  return guard_call("curf_deinterleave_tdm", error, [&] {
    execute(Operation::deinterleave_tdm,
            input,
            output,
            schedule(firing.firing_order, firing.transmitters),
            TdmAxes{.tx = tx_output_axis, .slow_time = slow_time_axis},
            CURF_ASSUME_PRINCIPAL_INTERVAL,
            CURF_SPECTRUM_CENTERED,
            stream);
  });
}

extern "C" curf_status curf_deinterleave_tdm_requirements(const DLTensor* input,
                                                          curf_tensor_requirements* output,
                                                          int64_t* shape_storage,
                                                          uint64_t shape_capacity,
                                                          curf_tdm_schedule firing,
                                                          int32_t slow_time_axis,
                                                          int32_t tx_output_axis,
                                                          curf_error* error) {
  return guard_call("curf_deinterleave_tdm_requirements", error, [&] {
    requirements(Operation::deinterleave_tdm,
                 input,
                 output,
                 shape_storage,
                 shape_capacity,
                 schedule(firing.firing_order, firing.transmitters),
                 TdmAxes{.tx = tx_output_axis, .slow_time = slow_time_axis},
                 CURF_ASSUME_PRINCIPAL_INTERVAL,
                 CURF_SPECTRUM_CENTERED);
  });
}

extern "C" curf_status curf_interleave_tdm(const DLTensor* input,
                                           const DLTensor* output,
                                           curf_tdm_schedule firing,
                                           int32_t tx_axis,
                                           int32_t slow_time_axis,
                                           cudaStream_t stream,
                                           curf_error* error) {
  return guard_call("curf_interleave_tdm", error, [&] {
    execute(Operation::interleave_tdm,
            input,
            output,
            schedule(firing.firing_order, firing.transmitters),
            TdmAxes{.tx = tx_axis, .slow_time = slow_time_axis},
            CURF_ASSUME_PRINCIPAL_INTERVAL,
            CURF_SPECTRUM_CENTERED,
            stream);
  });
}

extern "C" curf_status curf_interleave_tdm_requirements(const DLTensor* input,
                                                        curf_tensor_requirements* output,
                                                        int64_t* shape_storage,
                                                        uint64_t shape_capacity,
                                                        curf_tdm_schedule firing,
                                                        int32_t tx_axis,
                                                        int32_t slow_time_axis,
                                                        curf_error* error) {
  return guard_call("curf_interleave_tdm_requirements", error, [&] {
    requirements(Operation::interleave_tdm,
                 input,
                 output,
                 shape_storage,
                 shape_capacity,
                 schedule(firing.firing_order, firing.transmitters),
                 TdmAxes{.tx = tx_axis, .slow_time = slow_time_axis},
                 CURF_ASSUME_PRINCIPAL_INTERVAL,
                 CURF_SPECTRUM_CENTERED);
  });
}

extern "C" curf_status curf_compensate_tdm(const DLTensor* input,
                                           const DLTensor* output,
                                           curf_tdm_schedule firing,
                                           uint32_t principal_interval,
                                           int32_t tx_axis,
                                           int32_t doppler_axis,
                                           curf_spectrum_ordering ordering,
                                           cudaStream_t stream,
                                           curf_error* error) {
  return guard_call("curf_compensate_tdm", error, [&] {
    execute(Operation::compensate_tdm,
            input,
            output,
            schedule(firing.firing_order, firing.transmitters),
            TdmAxes{.tx = tx_axis, .doppler = doppler_axis},
            principal_interval,
            ordering,
            stream);
  });
}

extern "C" curf_status curf_compensate_tdm_requirements(const DLTensor* input,
                                                        curf_tensor_requirements* output,
                                                        int64_t* shape_storage,
                                                        uint64_t shape_capacity,
                                                        curf_tdm_schedule firing,
                                                        uint32_t principal_interval,
                                                        int32_t tx_axis,
                                                        int32_t doppler_axis,
                                                        curf_spectrum_ordering ordering,
                                                        curf_error* error) {
  return guard_call("curf_compensate_tdm_requirements", error, [&] {
    requirements(Operation::compensate_tdm,
                 input,
                 output,
                 shape_storage,
                 shape_capacity,
                 schedule(firing.firing_order, firing.transmitters),
                 TdmAxes{.tx = tx_axis, .doppler = doppler_axis},
                 principal_interval,
                 ordering);
  });
}
