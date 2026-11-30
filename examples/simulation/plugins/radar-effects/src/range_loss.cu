// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief example.propagation.range_loss: a range-proportional loss (IPropagation).
 *
 * Each leg of length R loses power 10^(-alpha_db_per_km * R_km / 10), so a
 * carrier's amplitude is scaled by 10^(-alpha_db_per_km * (R_tx + R_rx)_km / 20).
 * R_tx runs from the transmission's phase center to the carrier; R_rx from the
 * receive window nominally paired with the transmission (the TX position when
 * no window is paired). Positions come from the carrier batch (relative to its
 * anchor) and the pulse block's CUDA caches (relative to the block anchor).
 */
#include <cmath>
#include <cstdint>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/contracts/validation.hpp>
#include <curf/core/status.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <iterator>

#include "radar_effects.hpp"

namespace example::radar_effects {
  namespace {
    using namespace curf;

    constexpr ParamSchema alpha_schema{
        .type = ParamType::real,
        .description = param_string("One-way loss in dB per km; >= 0."),
        .has_minimum = true,
        .minimum = {ParamKind::real, {.real = 0}}};
    constexpr ParamField fields[] = {
        {.name = param_string("alpha_db_per_km"), .schema = &alpha_schema, .required = true}};
    constexpr ParamSchema schema{
        .type = ParamType::object,
        .description = param_string("Range-proportional loss on both legs."),
        .fields = fields,
        .field_count = std::size(fields)};

    // No kAddsCarriers capability.
    constexpr ModelInfo metadata{"example.propagation.range_loss",
                                 "IPropagation",
                                 1,
                                 0,
                                 0,
                                 ReusePolicy::immutable_model};

    Status invalid(const char* message) noexcept {
      return failure(StatusCode::invalid_argument, message);
    }

    // Row `row` of an f64 [N, 3] CUDA tensor, in meters.
    __device__ inline void position(const TensorView& view, std::size_t row, double (&out)[3]) {
      const double* values = static_cast<const double*>(view.data) + 3 * row;
      for (int axis = 0; axis < 3; ++axis) out[axis] = values[axis];
    }

    __device__ inline double distance(const double (&a)[3], const double (&b)[3]) {
      const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
      return sqrt(x * x + y * y + z * z);
    }

    // One thread per [TX row, carrier] of a per_tx batch.
    __global__ void loss_kernel(PulseBlockDevice pulse,
                                CarrierArrays carriers,
                                std::size_t carrier_count,
                                std::size_t count,
                                std::int32_t windows,
                                double alpha_db_per_m) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      const std::size_t tx = index / carrier_count;

      // The carrier in the block anchor frame.
      double point[3], carrier_anchor[3], block_anchor[3];
      position(carriers.entry_pos, index, point);
      position(carriers.anchor, carriers.anchor.rank == 1 ? 0 : tx, carrier_anchor);
      position(pulse.anchor, 0, block_anchor);
      for (int axis = 0; axis < 3; ++axis) point[axis] += carrier_anchor[axis] - block_anchor[axis];

      double transmitter[3], receiver[3];
      position(pulse.tx_pos, tx, transmitter);
      for (int axis = 0; axis < 3; ++axis) receiver[axis] = transmitter[axis];
      const std::int32_t* nominal = static_cast<const std::int32_t*>(pulse.nominal_tx.data);
      for (std::int32_t window = 0; window < windows; ++window)
        if (nominal[window] == static_cast<std::int32_t>(tx)) {
          position(pulse.rcv_pos, window, receiver);
          break;
        }

      const double path_m = distance(point, transmitter) + distance(point, receiver);
      const double scale = pow(10.0, -alpha_db_per_m * path_m / 20);
      c64& amplitude = static_cast<c64*>(carriers.amplitude.data)[index];
      amplitude = {static_cast<float>(amplitude.real() * scale),
                   static_cast<float>(amplitude.imag() * scale)};
    }

    class RangeLoss final : public IPropagation {
     public:
      // Reads alpha_db_per_km; throws ParamError.
      explicit RangeLoss(const Params& params) {
        const double alpha_db_per_km = number(get(params, "alpha_db_per_km"));
        require(alpha_db_per_km >= 0, "range_loss alpha_db_per_km must be finite and nonnegative");
        alpha_db_per_m_ = alpha_db_per_km / 1000;
      }

      ModelInfo info() const noexcept override { return metadata; }

      Status prepare(const RunContext& run) noexcept override {
        return run.device >= 0 ? success() : invalid("range_loss needs a CUDA device");
      }

      // Scale the amplitudes in place and mark the atmosphere applied. Only
      // per-TX f64 carriers with one projected coefficient each are accepted.
      Status apply(const PulseBlock& pulse,
                   CarrierBatch& batch,
                   ICarrierSink* extra,
                   const ExecCtx& ctx) const noexcept override {
        if (extra || !ctx.stream) return invalid("range_loss call differs");
        Status status = validate(batch);
        if (!is_ok(status)) return status;
        if (batch.header.applied & kAppliedAtmosphere) return success();
        const CarrierBatchHeader& header = batch.header;
        const TensorView& amplitude = batch.arrays.amplitude;
        if (header.layout != CarrierLayout::per_tx || header.n_tx != pulse.header.tx_count ||
            batch.arrays.entry_pos.dtype != DType::f64 || amplitude.dtype != DType::c64 ||
            amplitude.rank != 3 || amplitude.shape[2] != 1)
          return failure(StatusCode::not_supported, "range_loss needs per-TX projected carriers");

        const std::size_t carriers = static_cast<std::size_t>(header.n_carriers);
        const std::size_t count = static_cast<std::size_t>(header.n_tx) * carriers;
        if (count) {
          const std::size_t blocks = (count + 255) / 256;
          loss_kernel<<<static_cast<unsigned>(blocks), 256, 0, ctx.stream>>>(
              pulse.device,
              batch.arrays,
              carriers,
              count,
              pulse.header.window_count,
              alpha_db_per_m_);
          status = cuda_status(cudaGetLastError());
          if (!is_ok(status)) return status;
        }
        batch.header.applied |= kAppliedAtmosphere;
        return success();
      }

     private:
      double alpha_db_per_m_;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<RangeLoss>(out, params);
    }
  }  // namespace

  curf::Status register_range_loss(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace example::radar_effects
