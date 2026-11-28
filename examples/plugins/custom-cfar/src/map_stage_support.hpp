// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Helpers the two stages share for working with DetectionMapBlock records.
 *
 * Both stages read and write the same record: four dense [batch, Doppler,
 * range] maps (rdmap is complex float, the other three float). The helpers
 * describe those maps to the runtime (IStageCapacity), read an input record
 * off the wire, and borrow the runtime's output tensors into a result record.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/simulator/runtime/capacity.hpp>
#include <curf/simulator/runtime/stage_io.hpp>

namespace example::custom_cfar {
  inline curf::Status reject(const char* why) noexcept {
    return curf::failure(curf::StatusCode::invalid_argument, why);
  }

  // The four maps in the order the runtime numbers a port's tensors. The same
  // order indexes FieldCapacity entries and BlockContext::output_tensor.
  enum MapSlot : std::size_t { kRdmap, kPower, kNoise, kDetects, kMapSlotCount };

  inline constexpr curf::TensorView curf::DetectionMapBlock::*kMapMembers[kMapSlotCount] = {
      &curf::DetectionMapBlock::rdmap,
      &curf::DetectionMapBlock::power,
      &curf::DetectionMapBlock::noise_estimate,
      &curf::DetectionMapBlock::rdmap_detects};

  inline constexpr std::size_t kMapOffsets[kMapSlotCount] = {
      offsetof(curf::DetectionMapBlock, rdmap),
      offsetof(curf::DetectionMapBlock, power),
      offsetof(curf::DetectionMapBlock, noise_estimate),
      offsetof(curf::DetectionMapBlock, rdmap_detects)};

  using MapShape = std::array<std::int64_t, 3>;

  // Describe the four output maps for an rdmap capacity: the same
  // [batch, Doppler, range] shape, rdmap complex float and the rest float.
  // Returns the shape in `shape`.
  inline curf::Status describe_maps(const curf::TensorSpec* rdmap,
                                       std::array<curf::FieldCapacity, kMapSlotCount>& fields,
                                       MapShape& shape) noexcept {
    if (!rdmap || rdmap->rank != 3) return reject("needs a rank-3 rdmap input");
    if (rdmap->dtype != curf::DType::c64) return reject("only a c64 rdmap is supported");
    for (std::size_t axis = 0; axis < 3; ++axis) shape[axis] = rdmap->shape[axis];
    for (std::size_t slot = 0; slot < kMapSlotCount; ++slot) {
      const auto dtype = slot == kRdmap ? curf::DType::c64 : curf::DType::f32;
      fields[slot] = {kMapOffsets[slot],
                      {dtype, curf::Device::cuda, 3, {shape[0], shape[1], shape[2]}}};
    }
    return curf::success();
  }

  // Copy the input record out of the message and validate it.
  inline curf::Status read_map_record(const curf::MessageView& message,
                                         curf::DetectionMapBlock& record) noexcept {
    if (message.contract != curf::kDetectionMapBlockId ||
        message.bytes != sizeof(curf::DetectionMapBlock))
      return reject("input is not a DetectionMapBlock");
    std::memcpy(&record, message.data, sizeof(record));
    return curf::validate(record);
  }

  // True when the view is a dense rank-3 tensor of this dtype and shape.
  inline bool is_map(const curf::TensorView& view,
                     curf::DType dtype,
                     const MapShape& shape) noexcept {
    return view.dtype == dtype && view.rank == 3 && view.shape[0] == shape[0] &&
           view.shape[1] == shape[1] && view.shape[2] == shape[2];
  }

  // Point the result record's four maps at the runtime's output tensors of port 0.
  inline curf::Status borrow_output_maps(const curf::BlockContext& context,
                                            curf::DetectionMapBlock& result) noexcept {
    for (std::size_t slot = 0; slot < kMapSlotCount; ++slot) {
      const auto status = context.output_tensor(0, slot, result.*kMapMembers[slot]);
      if (!curf::is_ok(status)) return status;
    }
    return curf::validate(result);
  }
}  // namespace example::custom_cfar
