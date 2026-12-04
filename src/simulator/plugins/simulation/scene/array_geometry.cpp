// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf.simulation.scene.array: a configured IArrayGeometry.
 *
 * The model stores body-frame RX element and TX antenna offsets in meters and
 * fills the contract's element layout, beam-0 identity weights and TX antenna
 * layout into caller host tensors. radio::array_geometry (radio/processing.hpp) reads any
 * IArrayGeometry into owned offsets for PD, FMCW and the beamformer.
 */
#include <cmath>
#include <cstddef>
#include <curf/core/tensor.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <initializer_list>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

namespace curf::scene {
  namespace {
    using Offset = std::array<double, 3>;

    // Half-open host byte extent, used to refuse aliased outputs.
    struct ByteRange {
      std::uintptr_t begin = 0, end = 0;
    };

    Status byte_range(const void* data, std::size_t bytes, ByteRange& out) noexcept {
      const auto address = reinterpret_cast<std::uintptr_t>(data);
      if ((bytes && !data) || bytes > std::numeric_limits<std::uintptr_t>::max() - address)
        return failure(StatusCode::invalid_argument, "array byte range is invalid");
      out = {address, address + bytes};
      return success();
    }

    // Empty ranges never overlap.
    bool overlaps(ByteRange first, ByteRange second) noexcept {
      return first.begin < first.end && second.begin < second.end && first.begin < second.end &&
             second.begin < first.end;
    }

    // Offsets must fit in float because downstream caches store them as float.
    bool representable(double value) noexcept {
      return std::isfinite(value) && std::abs(value) <= std::numeric_limits<float>::max();
    }

    // Reject device views before generic validation, so this setup bridge
    // never triggers a CUDA device query.
    Status host_output(TensorView view,
                       DType dtype,
                       std::initializer_list<std::int64_t> shape,
                       std::size_t alignment,
                       ByteRange& range) noexcept {
      if ((view.device != Device::host && view.device != Device::host_pinned) ||
          view.dtype != dtype || view.rank != shape.size())
        return failure(StatusCode::invalid_argument, "array output type, rank or memory differs");
      std::size_t axis = 0;
      for (std::int64_t dimension : shape)
        if (view.shape[axis++] != dimension)
          return failure(StatusCode::invalid_argument, "array output shape differs");

      Status status = validate_dense_view(view);
      if (!is_ok(status)) return status;
      TensorLayout layout{};
      status = dense_layout(dtype, {view.shape, view.rank}, layout);
      if (is_ok(status)) status = byte_range(view.data, layout.bytes, range);
      if (!is_ok(status)) return status;
      if (range.begin % alignment)
        return failure(StatusCode::invalid_argument, "array output is misaligned");
      return success();
    }

    constexpr ParamSchema kReal{.type = ParamType::real};
    constexpr ParamSchema kVector{.type = ParamType::list,
                                  .element = &kReal,
                                  .min_items = 3,
                                  .has_max_items = true,
                                  .max_items = 3};
    // The schema caps the configured array at 64 rows; radio::array_geometry also
    // applies the caller's maximum_elements bound.
    constexpr ParamSchema kOffsets{.type = ParamType::list,
                                   .element = &kVector,
                                   .min_items = 1,
                                   .has_max_items = true,
                                   .max_items = 64};
    constexpr ParamField kFields[]{
        {.name = param_string("rx_offsets_body_m"), .schema = &kOffsets, .required = true},
        {.name = param_string("tx_offsets_body_m"), .schema = &kOffsets}};
    constexpr ParamSchema kSchema{.type = ParamType::object,
                                  .fields = kFields,
                                  .field_count = std::size(kFields)};
    constexpr ModelInfo kMetadata{"curf.simulation.scene.array",
                                  "IArrayGeometry",
                                  1,
                                  0,
                                  0,
                                  ReusePolicy::immutable_model};

    // Read one [x,y,z] body offset in meters. Throws Status when invalid.
    Offset read(const Params& row) {
      Offset result{};
      for (std::size_t i = 0; i < 3; ++i) {
        const Params& component = row.value.list.data[i];
        const double value_m = component.kind == ParamKind::integer
                                   ? double(component.value.integer)
                                   : component.value.real;
        if (!representable(value_m))
          throw failure(StatusCode::invalid_argument,
                        "array offset must be finite and representable");
        result[i] = value_m;
      }
      return result;
    }

    // Configured array geometry that owns its body-frame offsets. Every
    // element uses pattern ID zero; beam zero maps channel i to element i.
    // Without tx_offsets_body_m there is one transmit antenna at the origin.
    class Array final : public IArrayGeometry,
                        public CollectionIndependent,
                        public IParamUpdateModel {
      std::vector<Offset> rx_;
      std::vector<Offset> tx_{Offset{}};
      bool prepared_ = false;

     public:
      // Throws Status on invalid configuration.
      explicit Array(const Params& params) {
        config::Error error{};
        // A large finite node cap: the composition applies the real budget, and the
        // default 65,536 nodes would cap long parameter lists a second time.
        config::Limits limits;
        limits.max_nodes = std::size_t{1} << 26;
        const Status status = config::validate_params(kSchema, params, error, limits);
        if (!is_ok(status)) throw status;

        const ParamList& rows = find(params, "rx_offsets_body_m")->value.list;
        rx_.reserve(rows.size);
        for (std::size_t i = 0; i < rows.size; ++i) rx_.push_back(read(rows.data[i]));
        if (const Params* tx = find(params, "tx_offsets_body_m")) {
          tx_.clear();
          tx_.reserve(tx->value.list.size);
          for (std::size_t i = 0; i < tx->value.list.size; ++i)
            tx_.push_back(read(tx->value.list.data[i]));
        }
      }

      [[nodiscard]] ModelInfo info() const noexcept override { return kMetadata; }

      Status prepare(const RunContext& /*run*/) noexcept override {
        if (prepared_) return failure(StatusCode::invalid_argument, "array is already prepared");
        prepared_ = true;
        return success();
      }

      [[nodiscard]] std::int32_t elements() const noexcept override {
        return static_cast<std::int32_t>(rx_.size());
      }

      // Fill f64[E,3] body offsets in meters and u32[E] zero pattern IDs.
      // Views and aliasing are checked before either output is written.
      Status element_layout(TensorView positions, TensorView patterns) const noexcept override {
        ByteRange position_range{}, pattern_range{};
        const auto size = static_cast<std::int64_t>(rx_.size());
        Status status =
            host_output(positions, DType::f64, {size, 3}, alignof(double), position_range);
        if (is_ok(status))
          status = host_output(patterns, DType::u32, {size}, alignof(std::uint32_t), pattern_range);
        if (!is_ok(status)) return status;
        if (overlaps(position_range, pattern_range))
          return failure(StatusCode::invalid_argument, "array layout outputs overlap");

        auto* position_data = static_cast<double*>(positions.data);
        auto* pattern_data = static_cast<std::uint32_t*>(patterns.data);
        for (std::size_t row = 0; row < rx_.size(); ++row) {
          for (std::size_t column = 0; column < 3; ++column)
            position_data[3 * row + column] = rx_[row][column];
          pattern_data[row] = 0;
        }
        return success();
      }

      // Beam zero maps each output channel to one element with unit weight, so
      // the row-major [channel,element] matrix is the identity.
      Status channel_weights(std::uint32_t beam, TensorView weights) const noexcept override {
        if (beam != 0) return failure(StatusCode::not_supported, "array supports beam zero only");
        ByteRange range{};
        const auto size = static_cast<std::int64_t>(rx_.size());
        const Status status = host_output(weights, DType::c64, {size, size}, alignof(c64), range);
        if (!is_ok(status)) return status;
        auto* data = static_cast<c64*>(weights.data);
        for (std::size_t row = 0; row < rx_.size(); ++row)
          for (std::size_t column = 0; column < rx_.size(); ++column)
            data[row * rx_.size() + column] = {row == column ? 1.0f : 0.0f, 0};
        return success();
      }

      [[nodiscard]] std::int32_t transmit_antennas() const noexcept override {
        return static_cast<std::int32_t>(tx_.size());
      }

      // Fill the f64[A,3] body-frame TX antenna offsets in meters.
      Status transmit_layout(TensorView positions) const noexcept override {
        ByteRange range{};
        const auto size = static_cast<std::int64_t>(tx_.size());
        const Status status = host_output(positions, DType::f64, {size, 3}, alignof(double), range);
        if (!is_ok(status)) return status;
        auto* data = static_cast<double*>(positions.data);
        for (std::size_t row = 0; row < tx_.size(); ++row)
          for (std::size_t axis = 0; axis < 3; ++axis) data[3 * row + axis] = tx_[row][axis];
        return success();
      }
    };
  }  // namespace

  Status register_array_models(Registry& registry) noexcept {
    return registry.add_model({kMetadata,
                               &kSchema,
                               {nullptr,
                                [](void*, const Params& params, IModel*& output) noexcept {
                                  return create_model<Array>(output, params);
                                },
                                delete_model},
                               {}});
  }
}  // namespace curf::scene
