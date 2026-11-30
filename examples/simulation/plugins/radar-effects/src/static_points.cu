// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief example.scattering.static_points: a scene generator (IScatteringMechanism).
 *
 * Emits one carrier per configured point and source transmission straight
 * into the scatter stage's sink, without cuRF's point model: a fixed scene
 * position (m), zero velocity and a complex scattering amplitude a in sqrt(m^2),
 * so |a|^2 is the RCS. The scatter stage then applies the antennas and the
 * propagation, and synthesis adds spreading, transmit power and delay. The
 * points may be split over several sub-batches (reservations), and the
 * declared carrier capacity per sub-batch may exceed the points it holds.
 */
#include <algorithm>
#include <array>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/contracts/validation.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <iterator>
#include <limits>

#include "radar_effects.hpp"

namespace example::radar_effects {
  namespace {
    using namespace curf;

    // Points per model; they travel to the kernel as one launch argument.
    constexpr std::size_t maximum_points = 64;

    constexpr ParamSchema component_schema{.type = ParamType::real};
    constexpr ParamSchema position_schema{
        .type = ParamType::list,
        .description = param_string("Scene position [x, y, z], m."),
        .element = &component_schema,
        .min_items = 3,
        .has_max_items = true,
        .max_items = 3};
    constexpr ParamSchema amplitude_schema{
        .type = ParamType::list,
        .description = param_string("Complex scattering amplitude [re, im] in sqrt(m^2)."),
        .element = &component_schema,
        .min_items = 2,
        .has_max_items = true,
        .max_items = 2};
    constexpr ParamField point_fields[] = {
        {.name = param_string("position_m"), .schema = &position_schema, .required = true},
        {.name = param_string("amplitude"), .schema = &amplitude_schema, .required = true}};
    constexpr ParamSchema point_schema{.type = ParamType::object,
                                       .fields = point_fields,
                                       .field_count = std::size(point_fields)};
    constexpr ParamSchema points_schema{.type = ParamType::list,
                                        .description = param_string("Up to 64 static points."),
                                        .element = &point_schema,
                                        .has_max_items = true,
                                        .max_items = maximum_points};
    constexpr ParamSchema sub_batches_schema{
        .type = ParamType::integer,
        .description =
            param_string("Sub-batches the points are split over, in contiguous chunks of "
                         "ceil(points / sub_batches); one reservation each."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = {ParamKind::integer, {.integer = 1}},
        .maximum = {ParamKind::integer, {.integer = maximum_points}}};
    constexpr ParamSchema carrier_capacity_schema{
        .type = ParamType::integer,
        .description = param_string(
            "Declared carriers per sub-batch and source transmission; at least the chunk size "
            "(the default)."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = {ParamKind::integer, {.integer = 0}},
        .maximum = {ParamKind::integer, {.integer = std::numeric_limits<std::int32_t>::max()}}};
    constexpr ParamSchema declared_sub_batches_schema{
        .type = ParamType::integer,
        .description = param_string(
            "Sub-batches capacity() declares; default sub_batches. Declaring fewer than are "
            "emitted shows the scatter stage refusing a sub-batch outside the declared range."),
        .has_minimum = true,
        .has_maximum = true,
        .minimum = {ParamKind::integer, {.integer = 1}},
        .maximum = {ParamKind::integer, {.integer = maximum_points}}};
    constexpr ParamField fields[] = {
        {.name = param_string("points"), .schema = &points_schema, .required = true},
        {.name = param_string("sub_batches"),
         .schema = &sub_batches_schema,
         .has_default = true,
         .default_value = {ParamKind::integer, {.integer = 1}}},
        {.name = param_string("carrier_capacity"), .schema = &carrier_capacity_schema},
        {.name = param_string("declared_sub_batches"), .schema = &declared_sub_batches_schema}};
    constexpr ParamSchema schema{.type = ParamType::object,
                                 .description = param_string("Static points emitted as carriers."),
                                 .fields = fields,
                                 .field_count = std::size(fields)};

    // IScatteringMechanism 1.1; no kMechanismProvidesTruth: it has no truth.
    constexpr ModelInfo metadata{"example.scattering.static_points",
                                 "IScatteringMechanism",
                                 1,
                                 1,
                                 0,
                                 ReusePolicy::immutable_model};

    // The carrier header's mechanism ID for this model's carriers.
    constexpr std::uint32_t mechanism_id = 100;

    Status invalid(const char* message) noexcept {
      return failure(StatusCode::invalid_argument, message);
    }

    struct Points {
      double position_m[maximum_points][3];
      double amplitude[maximum_points][2];
      std::uint32_t count;
    };

    // How the points are split over sub-batches and the declared capacity.
    struct Split {
      std::int32_t sub_batches = 1, declared = 1;  // emitted and declared sub-batches
      std::uint32_t chunk = 0;                     // points per sub-batch; the last may hold fewer
      std::int64_t capacity = 0;                   // declared carriers per sub-batch
    };

    // Read the split params for `count` points; throws ParamError.
    Split read_split(const Params& params, std::uint32_t count) {
      Split split{};
      split.sub_batches = static_cast<std::int32_t>(integer(params, "sub_batches", 1));
      split.chunk = (count + static_cast<std::uint32_t>(split.sub_batches) - 1) /
                    static_cast<std::uint32_t>(split.sub_batches);
      split.declared =
          static_cast<std::int32_t>(integer(params, "declared_sub_batches", split.sub_batches));
      split.capacity = integer(params, "carrier_capacity", split.chunk);
      require(split.capacity >= split.chunk,
              "carrier_capacity must hold the points of one sub-batch");
      return split;
    }

    // Read the configured points; throws ParamError.
    Points read_points(const Params& params) {
      const ParamList rows = list(get(params, "points"), 0, maximum_points);
      Points points{};
      points.count = static_cast<std::uint32_t>(rows.size);
      for (std::uint32_t i = 0; i < points.count; ++i) {
        const std::array<double, 3> position_m = vector3(get(rows.data[i], "position_m"));
        const ParamList amplitude = list(get(rows.data[i], "amplitude"), 2, 2);
        for (int axis = 0; axis < 3; ++axis) points.position_m[i][axis] = position_m[axis];
        for (int part = 0; part < 2; ++part)
          points.amplitude[i][part] = number(amplitude.data[part]);
      }
      return points;
    }

    // One thread per [TX row, point] of points [begin, begin + count); thread
    // 0 also copies the block anchor. Positions are stored relative to the
    // scene's reference anchor in f64.
    __global__ void emit_kernel(CarrierArrays carriers,
                                const double* block_anchor,
                                const __grid_constant__ Points points,
                                std::uint32_t begin,
                                std::uint32_t count,
                                double anchor_x,
                                double anchor_y,
                                double anchor_z,
                                std::uint32_t tx_count) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index == 0)
        for (int axis = 0; axis < 3; ++axis)
          static_cast<double*>(carriers.anchor.data)[axis] = block_anchor[axis];
      if (index >= std::size_t(tx_count) * count) return;

      const std::size_t tx = index / count, local = index % count, point = begin + local;
      const double anchor[3] = {anchor_x, anchor_y, anchor_z};
      for (int axis = 0; axis < 3; ++axis) {
        static_cast<double*>(carriers.entry_pos.data)[3 * index + axis] =
            (points.position_m[point][axis] - anchor[axis]);
        static_cast<float*>(carriers.velocity.data)[3 * index + axis] = 0;
      }
      static_cast<c64*>(carriers.amplitude.data)[index] = {
          static_cast<float>(points.amplitude[point][0]),
          static_cast<float>(points.amplitude[point][1])};
      if (tx == 0) {
        static_cast<std::int64_t*>(carriers.instance_id.data)[local] =
            static_cast<std::int64_t>(point) + 1;
        static_cast<std::uint16_t*>(carriers.class_id.data)[local] = 0;
        static_cast<std::uint8_t*>(carriers.bounce_order.data)[local] = 1;
      }
    }

    class StaticPoints final : public IScatteringMechanism {
     public:
      // Throws ParamError on invalid params.
      explicit StaticPoints(const Params& params)
          : points_(read_points(params)), split_(read_split(params, points_.count)) {}

      ModelInfo info() const noexcept override { return metadata; }

      Status prepare(const RunContext& run) noexcept override {
        return run.device >= 0 && run.scene ? success()
                                            : invalid("static_points needs a CUDA device");
      }

      // declared_sub_batches (default sub_batches) sub-batches of
      // carrier_capacity carriers (by default one per point of a chunk) per
      // source transmission.
      Status capacity(MechanismCapacity& out) const noexcept override {
        out = {split_.capacity, split_.declared};
        return success();
      }

      Status prepare_collection(const SceneSnapshot&,
                                const CollectionLookahead&,
                                const ExecCtx&) noexcept override {
        return success();
      }

      // Reserve each sub-batch, fill it with its chunk of points on
      // ctx.stream and submit it; cancel the reservation if the launch fails.
      Status evaluate(const PulseBlock& pulse,
                      const SceneSnapshot& scene,
                      ICarrierSink& sink,
                      const ExecCtx& ctx) const noexcept override {
        if (!ctx.stream || pulse.header.tx_count < 0) return invalid("static_points call differs");
        for (std::int32_t sub_batch = 0; sub_batch < split_.sub_batches; ++sub_batch) {
          const std::uint32_t begin =
              std::min(points_.count, static_cast<std::uint32_t>(sub_batch) * split_.chunk);
          const std::uint32_t count = std::min(points_.count - begin, split_.chunk);
          const Status status = emit(pulse, scene, sink, ctx, sub_batch, begin, count);
          if (!is_ok(status)) return status;
        }
        return success();
      }

     private:
      // Reserve sub-batch `sub_batch` for points [begin, begin + count), fill
      // and submit it.
      Status emit(const PulseBlock& pulse,
                  const SceneSnapshot& scene,
                  ICarrierSink& sink,
                  const ExecCtx& ctx,
                  std::int32_t sub_batch,
                  std::uint32_t begin,
                  std::uint32_t count) const noexcept {
        CarrierBatchHeader header{};
        header.contract = kCarrierBatchId;
        header.block_index = static_cast<std::uint64_t>(pulse.header.block_index);
        header.mechanism_id = mechanism_id;
        header.presence = kHasVelocity | kHasLabels;
        header.layout = CarrierLayout::per_tx;
        header.freq_dep = FreqDep::none;
        header.end_of_block = 1;
        header.amp_form = AmpForm::scalar_identity;
        header.n_tx = pulse.header.tx_count;
        header.n_ch = 1;
        header.n_carriers = static_cast<std::int32_t>(count);
        header.sub_batch = sub_batch;
        header.n_pol = 1;
        header.n_terms = 1;
        CarrierReservation reservation{};
        Status status = sink.reserve(header, {}, &reservation, ctx);
        if (!is_ok(status)) return status;

        const std::size_t threads = std::size_t(pulse.header.tx_count) * count;
        const unsigned blocks = static_cast<unsigned>(threads / 256 + 1);
        emit_kernel<<<blocks, 256, 0, ctx.stream>>>(
            reservation.arrays,
            static_cast<const double*>(pulse.device.anchor.data),
            points_,
            begin,
            count,
            scene.frame.reference_anchor[0],
            scene.frame.reference_anchor[1],
            scene.frame.reference_anchor[2],
            static_cast<std::uint32_t>(pulse.header.tx_count));
        status = cuda_status(cudaGetLastError());
        if (!is_ok(status)) {
          const Status cancel = sink.cancel(reservation.token, ctx);
          return is_ok(cancel) ? status : cancel;
        }
        return sink.submit(header, reservation.token, ctx);
      }

      Points points_;
      Split split_;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<StaticPoints>(out, params);
    }
  }  // namespace

  curf::Status register_static_points(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace example::radar_effects
