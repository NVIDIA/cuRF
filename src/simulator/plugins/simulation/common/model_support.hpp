// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Tensor-view and setup helpers shared by simulation models.
 *
 * Model constructors read configuration with the SDK accessors in
 * curf/simulator/config/params.hpp, which throw ParamError; factories built with
 * curf/simulator/runtime/factory.hpp translate that into Status. Tensor helpers
 * validate borrowed views and stage ports without taking ownership of the
 * storage.
 */
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <curf/contracts/validation.hpp>
#include <curf/coordinates/math.hpp>
#include <curf/core/rng.hpp>
#include <curf/simulation/conventions.hpp>
#include <curf/simulation/radio/fmcw_timeline.hpp>
#include <curf/simulation/radio/processing.hpp>
#include <curf/simulation/scene/swerling.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/receiver_effect.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "common/kernel_limits.hpp"
#include "common/simulation.hpp"

namespace curf::scene::detail {
  inline constexpr std::size_t kDeviceLimit = 32 * 1024 * 1024;
  inline constexpr std::size_t kPinnedLimit = 8 * 1024 * 1024;
  inline constexpr std::size_t kHostLimit = 8 * 1024 * 1024;

  // Schema builders. Every borrowed string, element schema, value list and field array must
  // outlive the registration; static storage always does.

  // Inclusive integer range [minimum, maximum]; IDs and counts are never converted to double.
  constexpr ParamSchema integer_schema(std::int64_t minimum,
                                       std::int64_t maximum,
                                       const char* documentation) {
    ParamSchema schema{};
    schema.type = ParamType::integer;
    schema.description = param_string(documentation);
    schema.has_minimum = true;
    schema.has_maximum = true;
    schema.minimum = integer_value(minimum);
    schema.maximum = integer_value(maximum);
    return schema;
  }

  // List of `item` with a bounded length (an item count, not bytes).
  constexpr ParamSchema list_schema(const ParamSchema* item,
                                    std::size_t minimum,
                                    std::size_t maximum,
                                    const char* documentation) {
    ParamSchema schema{};
    schema.type = ParamType::list;
    schema.description = param_string(documentation);
    schema.element = item;
    schema.min_items = minimum;
    schema.has_max_items = true;
    schema.max_items = maximum;
    return schema;
  }

  // String restricted to `count` exact values.
  constexpr ParamSchema enum_schema(const Params* values,
                                    std::size_t count,
                                    const char* documentation) {
    ParamSchema schema{};
    schema.type = ParamType::string;
    schema.description = param_string(documentation);
    schema.enum_values = values;
    schema.enum_count = count;
    return schema;
  }

  template <std::size_t N>
  constexpr ParamSchema object_schema(const ParamField (&fields)[N], const char* documentation) {
    ParamSchema schema{};
    schema.type = ParamType::object;
    schema.description = param_string(documentation);
    schema.fields = fields;
    schema.field_count = N;
    return schema;
  }

  constexpr ParamField required(const char* field_name, const ParamSchema* schema) {
    return {param_string(field_name), schema, true, false, {}};
  }

  // Optional field filled with `value` when omitted.
  constexpr ParamField optional(const char* field_name, const ParamSchema* schema, Params value) {
    return {param_string(field_name), schema, false, true, value};
  }

  // Optional field whose absence stays visible to the constructor, for options whose meaning
  // depends on other fields.
  constexpr ParamField optional(const char* field_name, const ParamSchema* schema) {
    return {param_string(field_name), schema, false, false, {}};
  }

  // Setup prerequisites for point models: logical CUDA device zero, scene,
  // phases and allocator present, finite frame anchors, round-to-nearest, and
  // queryable runtime pools (shared with the receiver effects).
  using radio::check_run_context;

  // Narrow a dense descriptor to the active dims after checking them against
  // its prepared shape. Only the descriptor changes, not the data.
  inline Status view(TensorView& out,
                     DType dtype,
                     Device device,
                     std::span<const std::int64_t> dims) noexcept {
    if (out.dtype != dtype || out.device != device || out.rank != dims.size())
      return invalid("point tensor type/rank differs");
    for (std::size_t i = 0; i < dims.size(); ++i)
      if (dims[i] < 0 || out.shape[i] < dims[i])
        return invalid("point tensor exceeds prepared shape");
    for (std::size_t i = 0; i < dims.size(); ++i) out.shape[i] = dims[i];
    return validate_dense_view(out);
  }

  // Borrow one runtime output field narrowed to the active shape.
  inline Status output(BlockContext& ctx,
                       std::size_t port,
                       std::size_t index,
                       DType dtype,
                       Device device,
                       std::initializer_list<std::int64_t> dims,
                       TensorView& out) noexcept {
    const Status status = ctx.output_tensor(port, index, out);
    if (!is_ok(status)) return status;
    return view(out, dtype, device, {dims.begin(), dims.size()});
  }

  // Borrow a typed input; null unless contract, version and record size match.
  template <class T>
  inline const T* input(const Inputs& inputs, std::size_t port, ContractId id) noexcept {
    const MessageView* message = inputs.at(port);
    return message && message->contract == id && message->bytes == sizeof(T)
               ? static_cast<const T*>(message->data)
               : nullptr;
  }

  inline Status publish(Outputs& outputs,
                        std::size_t port,
                        ContractId id,
                        const void* value,
                        std::size_t bytes) noexcept {
    return outputs.publish(port, id, value, bytes);
  }

  // Seconds from origin to epoch plus offset, subtracted in long double.
  inline double seconds(Epoch epoch, Epoch origin, double offset) noexcept {
    return static_cast<double>(
        (static_cast<long double>(epoch.gps_ns) - static_cast<long double>(origin.gps_ns)) * 1e-9L +
        offset);
  }

  // Source-TX row whose transmission ID is the window's nominal TX; -1 if absent.
  inline int nominal_row(const PulseBlock& pulse, int window) noexcept {
    const std::int64_t nominal_id =
        static_cast<const std::int64_t*>(pulse.windows.NominalTx.data)[window];
    const auto* transmission_ids = static_cast<const std::int64_t*>(pulse.tx.transmission_id.data);
    for (int row = 0; row < pulse.header.tx_count; ++row)
      if (transmission_ids[row] == nominal_id) return row;
    return -1;
  }

  // Scene position of one receive element: the window's receive reference
  // plus the channel's rotated body offset. Without the spatial cache marker
  // (rx_phase_center rank zero) the reference itself is returned.
  inline std::array<double, 3> receive_position(const PulseBlock& pulse,
                                                int window,
                                                int channel_index = 0) noexcept {
    const auto* reference_m = static_cast<const double*>(pulse.windows.RcvPos.data) + 3 * window;
    if (!pulse.device.rx_phase_center.rank) return {reference_m[0], reference_m[1], reference_m[2]};

    ChannelInfo channel{};
    std::memcpy(
        &channel,
        static_cast<const std::byte*>(pulse.channels.data) + channel_index * sizeof(channel),
        sizeof(channel));
    const std::array<double, 3> offset_m = radio::rotate_array_offset(
        static_cast<const double*>(pulse.windows.RcvAtt.data) + 4 * window,
        channel.phase_center_body);
    return {reference_m[0] + offset_m[0],
            reference_m[1] + offset_m[1],
            reference_m[2] + offset_m[2]};
  }

  // Throw ParamError{message} if an ID repeats: sort a copy, O(N log N).
  inline void require_distinct(std::vector<std::int64_t> ids, const char* message) {
    std::sort(ids.begin(), ids.end());
    require(std::adjacent_find(ids.begin(), ids.end()) == ids.end(), message);
  }

  // Throw ParamError unless the generated IDs first .. first + count - 1 fit
  // in int64.
  inline void require_id_range(std::int64_t first, std::int64_t count) {
    require(count >= 1 && first <= std::numeric_limits<std::int64_t>::max() - (count - 1),
            "generated transmission IDs exceed the int64 range");
  }

  inline ModelInfo model_info(const char* type,
                              const char* interface,
                              ReusePolicy reuse = ReusePolicy::immutable_model) noexcept {
    return {type, interface, 1, 0, 0, reuse};
  }

  // Prepare a simple model once, after the run context passes check_run_context().
  inline Status prepare_once(bool& prepared, const RunContext& run) noexcept {
    if (prepared) return invalid("point model is already prepared");
    const Status status = check_run_context(run);
    if (is_ok(status)) prepared = true;
    return status;
  }

  // Check a host or pinned view against dims. The view is taken by value, so
  // the caller's descriptor is not narrowed.
  inline Status host_view(TensorView value,
                          DType type,
                          std::initializer_list<std::int64_t> dims) noexcept {
    if (value.device != Device::host && value.device != Device::host_pinned)
      return invalid("kinematics/timeline needs host storage");
    return view(value, type, value.device, {dims.begin(), dims.size()});
  }

  // Borrow already validated payload storage.
  template <class T>
  inline T* host_data(const TensorView& value) noexcept {
    return static_cast<T*>(value.data);
  }

  // Validate the active dense byte ranges and reject an output that overlaps
  // the input view, any active PulseBlock device-cache field, or any active
  // carrier-array field.
  using radio::disjoint_views;
  Status disjoint_views(const TensorView&, const PulseBlock&) noexcept;
  Status disjoint_views(const TensorView&, const CarrierBatch&) noexcept;
}  // namespace curf::scene::detail
