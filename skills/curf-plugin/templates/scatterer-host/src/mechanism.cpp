// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The cuRF side of the plug-in: an IScatteringMechanism around model.hpp.
 *
 * DO NOT EDIT. Nothing in this file depends on the model beyond model.hpp.
 *
 * For every block the scatter stage calls evaluate(). It reads the block's
 * transmissions from the pulse block, calls plugin_model::generate() on the
 * host, and uploads the result into the carrier arrays the stage lends it:
 * positions relative to the block anchor (f64), velocities (f32) and scalar
 * complex amplitudes in sqrt(m^2) (c64), one row per transmission. The
 * mechanism provides no truth output and does not support re-arm.
 */
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulation/validation.hpp>
#include <curf/simulator/config/params.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <exception>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "model.hpp"

#define PLUGIN_MODEL_HAS_CAPACITY
#include "plugin_params.hpp"

namespace plugin_model {
  namespace {
    using namespace curf;

    // IScatteringMechanism 1.1, without kMechanismProvidesTruth.
    constexpr ModelInfo metadata{PLUGIN_TYPE_NAME,
                                 "IScatteringMechanism",
                                 1,
                                 1,
                                 0,
                                 ReusePolicy::block_retired};

    Status copy_to_device(void* destination,
                          const void* source,
                          std::size_t bytes,
                          const ExecCtx& ctx) noexcept {
      if (bytes == 0) return success();
      return cuda_status(
          cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, ctx.stream));
    }

    class HostMechanism final : public IScatteringMechanism {
     public:
      // Throws ParamError on invalid params and whatever make_state throws.
      explicit HostMechanism(const Params& params)
          : parameters_(read_parameters(params)),
            seed_(static_cast<std::uint64_t>(integer(params, "seed", 0))),
            capacity_(static_cast<std::size_t>(integer(get(params, "max_scatterers")))) {
        try {
          state_ = make_state(parameters_);
        } catch (const std::exception& error) {
          // The text must outlive this object, which the throw destroys.
          static std::string setup_message;
          setup_message = std::string("model setup failed: ") + error.what();
          throw failure(StatusCode::invalid_argument, setup_message.c_str());
        }
      }

      ModelInfo info() const noexcept override { return metadata; }

      Status prepare(const RunContext& run) noexcept override {
        return run.device >= 0 && run.scene
                   ? success()
                   : failure(StatusCode::invalid_argument, "the mechanism needs a CUDA device");
      }

      Status capacity(MechanismCapacity& out) const noexcept override {
        out = {static_cast<std::int64_t>(capacity_), 1};
        return success();
      }

      Status prepare_collection(const SceneSnapshot&,
                                const CollectionLookahead&,
                                const ExecCtx&) noexcept override {
        return success();
      }

      Status evaluate(const PulseBlock& pulse,
                      const SceneSnapshot& scene,
                      ICarrierSink& sink,
                      const ExecCtx& ctx) const noexcept override {
        if (!ctx.stream || pulse.header.tx_count < 0)
          return failure(StatusCode::invalid_argument, "the mechanism call is malformed");
        const std::size_t tx_count = static_cast<std::size_t>(pulse.header.tx_count);
        std::size_t count = 0;
        Status status = run_model(pulse, tx_count, count);
        if (!is_ok(status)) return status;
        status = convert(scene, tx_count, count);
        if (!is_ok(status)) return status;

        CarrierBatchHeader header{};
        header.contract = kCarrierBatchId;
        header.block_index = static_cast<std::uint64_t>(pulse.header.block_index);
        header.mechanism_id = kMechanismId;
        header.presence = kHasVelocity | kHasLabels;
        header.layout = CarrierLayout::per_tx;
        header.freq_dep = FreqDep::none;
        header.end_of_block = 1;
        header.amp_form = AmpForm::scalar_identity;
        header.n_tx = pulse.header.tx_count;
        header.n_ch = 1;
        header.n_carriers = static_cast<std::int32_t>(count);
        header.sub_batch = 0;
        header.n_pol = 1;
        header.n_terms = 1;
        CarrierReservation reservation{};
        status = sink.reserve(header, {}, &reservation, ctx);
        if (!is_ok(status)) return status;

        status = upload(pulse, reservation.arrays, tx_count, count, ctx);
        if (!is_ok(status)) {
          const Status cancel = sink.cancel(reservation.token, ctx);
          return is_ok(cancel) ? status : cancel;
        }
        return sink.submit(header, reservation.token, ctx);
      }

     private:
      static constexpr std::uint32_t kMechanismId = 4096;

      // A failure whose text stays valid until the next failure of this model.
      Status fail(StatusCode code, std::string message) const noexcept {
        message_ = std::move(message);
        return failure(code, message_.c_str());
      }

      // Call the model for the block's transmissions; `count` is its result.
      Status run_model(const PulseBlock& pulse,
                       std::size_t tx_count,
                       std::size_t& count) const noexcept {
        try {
          transmissions_.resize(tx_count);
          rows_.resize(tx_count * capacity_);
          const auto* times = static_cast<const double*>(pulse.tx.TxTime.data);
          const auto* positions = static_cast<const double*>(pulse.tx.TxPos.data);
          const auto* velocities = static_cast<const double*>(pulse.tx.TxVel.data);
          if (tx_count && (!times || !positions || !velocities))
            return failure(StatusCode::invalid_argument, "the pulse block has no transmit rows");
          for (std::size_t t = 0; t < tx_count; ++t) {
            transmissions_[t].time_s = times[t];
            for (int axis = 0; axis < 3; ++axis) {
              transmissions_[t].position_m[axis] = positions[3 * t + axis];
              transmissions_[t].velocity_m_s[axis] = velocities[3 * t + axis];
            }
          }
          const Block block{pulse.header.epoch.gps_ns, transmissions_.data(), tx_count};
          count = generate(parameters_, state_, seed_, block, Output{rows_.data(), capacity_});
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "scatterer staging allocation failed");
        } catch (const std::exception& error) {
          return fail(StatusCode::internal, std::string("the model failed: ") + error.what());
        } catch (...) {
          return failure(StatusCode::internal, "the model failed with an unknown exception");
        }
        if (count > capacity_)
          return fail(StatusCode::work_limit,
                      "the model produced " + std::to_string(count) +
                          " scatterers per transmission but max_scatterers is " +
                          std::to_string(capacity_) + "; raise max_scatterers");
        return success();
      }

      // Check the model's rows and lay them out as the carrier arrays.
      Status convert(const SceneSnapshot& scene,
                     std::size_t tx_count,
                     std::size_t count) const noexcept {
        try {
          positions_.resize(tx_count * count * 3);
          velocities_.resize(tx_count * count * 3);
          amplitudes_.resize(tx_count * count * 2);
          instance_ids_.resize(count);
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "scatterer staging allocation failed");
        }
        const double limit = static_cast<double>(std::numeric_limits<float>::max());
        for (std::size_t t = 0; t < tx_count; ++t)
          for (std::size_t i = 0; i < count; ++i) {
            const Scatterer& row = rows_[t * capacity_ + i];
            const std::size_t out = t * count + i;
            double separation = 0;
            for (int axis = 0; axis < 3; ++axis) {
              const double relative = row.position_m[axis] - scene.frame.reference_anchor[axis];
              if (!std::isfinite(relative) || !std::isfinite(row.velocity_m_s[axis]) ||
                  std::fabs(relative) > limit || std::fabs(row.velocity_m_s[axis]) > limit)
                return bad_row("a position or velocity that is not finite", t, i);
              positions_[3 * out + axis] = relative;
              velocities_[3 * out + axis] = static_cast<float>(row.velocity_m_s[axis]);
              const double leg = row.position_m[axis] - transmissions_[t].position_m[axis];
              separation += leg * leg;
            }
            if (!(separation > 0))
              return bad_row("a scatterer at the transmit antenna position", t, i);
            for (int part = 0; part < 2; ++part) {
              if (!std::isfinite(row.amplitude[part]) || std::fabs(row.amplitude[part]) > limit)
                return bad_row("an amplitude that is not finite", t, i);
              amplitudes_[2 * out + part] = static_cast<float>(row.amplitude[part]);
            }
          }
        for (std::size_t i = 0; i < count; ++i) instance_ids_[i] = static_cast<std::int64_t>(i) + 1;
        return success();
      }

      Status bad_row(const char* what, std::size_t t, std::size_t i) const noexcept {
        return fail(StatusCode::invalid_argument,
                    std::string("the model produced ") + what + " (transmission " +
                        std::to_string(t) + ", scatterer " + std::to_string(i) + ")");
      }

      // Queue the copies into the reserved carrier arrays on ctx.stream. The
      // staging vectors are pageable, so each copy has read its source when
      // cudaMemcpyAsync returns and the next block may reuse them.
      Status upload(const PulseBlock& pulse,
                    const CarrierArrays& arrays,
                    std::size_t tx_count,
                    std::size_t count,
                    const ExecCtx& ctx) const noexcept {
        if (tx_count == 0) return success();
        if (arrays.entry_pos.dtype != DType::f64 || arrays.velocity.dtype != DType::f32 ||
            arrays.amplitude.dtype != DType::c64)
          return failure(StatusCode::not_supported, "the carrier arrays have an unexpected type");
        Status status = cuda_status(cudaMemcpyAsync(arrays.anchor.data,
                                                    pulse.device.anchor.data,
                                                    3 * sizeof(double),
                                                    cudaMemcpyDeviceToDevice,
                                                    ctx.stream));
        if (!is_ok(status) || count == 0) return status;
        const std::size_t cells = tx_count * count;
        status = copy_to_device(arrays.entry_pos.data,
                                positions_.data(),
                                cells * 3 * sizeof(double),
                                ctx);
        if (is_ok(status))
          status = copy_to_device(arrays.velocity.data,
                                  velocities_.data(),
                                  cells * 3 * sizeof(float),
                                  ctx);
        if (is_ok(status))
          status = copy_to_device(arrays.amplitude.data,
                                  amplitudes_.data(),
                                  cells * 2 * sizeof(float),
                                  ctx);
        if (is_ok(status))
          status = copy_to_device(arrays.instance_id.data,
                                  instance_ids_.data(),
                                  count * sizeof(std::int64_t),
                                  ctx);
        if (is_ok(status))
          status = cuda_status(
              cudaMemsetAsync(arrays.class_id.data, 0, count * sizeof(std::uint16_t), ctx.stream));
        if (is_ok(status))
          status = cuda_status(cudaMemsetAsync(arrays.bounce_order.data,
                                               1,
                                               count * sizeof(std::uint8_t),
                                               ctx.stream));
        return status;
      }

      Parameters parameters_;
      std::uint64_t seed_;
      std::size_t capacity_;
      State state_;
      // Host staging, reused by every block.
      mutable std::vector<Transmission> transmissions_;
      mutable std::vector<Scatterer> rows_;
      mutable std::vector<double> positions_;
      mutable std::vector<float> velocities_, amplitudes_;
      mutable std::vector<std::int64_t> instance_ids_;
      mutable std::string message_;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<HostMechanism>(out, params);
    }
  }  // namespace

  curf::Status register_model(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace plugin_model
