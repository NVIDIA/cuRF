// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The cuRF side of the plug-in: an IScatteringMechanism around model.hpp.
 *
 * DO NOT EDIT. Nothing in this file depends on the model beyond model.hpp.
 *
 * For every block the scatter stage calls evaluate(). It uploads the block's
 * transmissions, calls plugin_model::generate(), which queues the model's
 * kernels to fill a device buffer of Scatterer rows, and then queues
 * copy_kernel, which checks every row and writes it into the carrier arrays
 * the stage lends: positions relative to the block anchor (f64), velocities
 * (f32) and scalar complex amplitudes in sqrt(m^2) (c64), one row per
 * transmission. The two device buffers grow on demand on the caller's stream
 * and are reused by later blocks. The mechanism provides no truth output and
 * does not support re-arm.
 */
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/core/tensor.hpp>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulation/validation.hpp>
#include <curf/simulator/runtime/executor.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <exception>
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

    // Bits copy_kernel sets in the fault word.
    constexpr unsigned kNonfinite = 1u, kAtTransmitter = 2u;

    // One thread per (transmission, scatterer): check the model's row and
    // write the carrier. Thread 0 also copies the block anchor; the threads of
    // transmission 0 write the labels. The carrier is written either way; a
    // bad row sets its bit in the mapped fault word.
    __global__ void copy_kernel(CarrierArrays carriers,
                                const double* block_anchor,
                                const Scatterer* rows,
                                const Transmission* transmissions,
                                std::size_t capacity,
                                std::size_t count,
                                std::size_t tx_count,
                                unsigned* fault_word) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index == 0)
        for (int axis = 0; axis < 3; ++axis)
          static_cast<double*>(carriers.anchor.data)[axis] = block_anchor[axis];
      if (index >= tx_count * count) return;
      const std::size_t t = index / count, i = index % count;
      const Scatterer& row = rows[t * capacity + i];
      unsigned fault = 0;
      double separation = 0;
      for (int axis = 0; axis < 3; ++axis) {
        const double relative = row.position_m[axis] - block_anchor[axis];
        if (!isfinite(relative) || !isfinite(row.velocity_m_s[axis]) || fabs(relative) > FLT_MAX ||
            fabs(row.velocity_m_s[axis]) > FLT_MAX)
          fault |= kNonfinite;
        static_cast<double*>(carriers.entry_pos.data)[3 * index + axis] = relative;
        static_cast<float*>(carriers.velocity.data)[3 * index + axis] =
            static_cast<float>(row.velocity_m_s[axis]);
        const double leg = row.position_m[axis] - transmissions[t].position_m[axis];
        separation += leg * leg;
      }
      if (!isfinite(row.amplitude[0]) || !isfinite(row.amplitude[1]) ||
          fabs(row.amplitude[0]) > FLT_MAX || fabs(row.amplitude[1]) > FLT_MAX)
        fault |= kNonfinite;
      if (!(fault & kNonfinite) && !(separation > 0)) fault |= kAtTransmitter;
      static_cast<c64*>(carriers.amplitude.data)[index] = {static_cast<float>(row.amplitude[0]),
                                                           static_cast<float>(row.amplitude[1])};
      if (t == 0) {
        static_cast<std::int64_t*>(carriers.instance_id.data)[i] = static_cast<std::int64_t>(i) + 1;
        static_cast<std::uint16_t*>(carriers.class_id.data)[i] = 0;
        static_cast<std::uint8_t*>(carriers.bounce_order.data)[i] = 1;
      }
      if (fault) atomicOr(fault_word, fault);
    }

    // A device buffer that grows on the caller's stream and is reused.
    struct DeviceBuffer {
      void* data = nullptr;
      std::size_t bytes = 0;

      Status reserve(std::size_t needed, cudaStream_t stream) noexcept {
        if (needed <= bytes) return success();
        if (data) {
          const Status status = cuda_status(cudaFreeAsync(data, stream));
          data = nullptr;
          bytes = 0;
          if (!is_ok(status)) return status;
        }
        const Status status = cuda_status(cudaMallocAsync(&data, needed, stream));
        if (!is_ok(status)) {
          data = nullptr;
          return status;
        }
        bytes = needed;
        return success();
      }
    };

    class KernelMechanism final : public IScatteringMechanism {
     public:
      // Throws ParamError on invalid params.
      explicit KernelMechanism(const Params& params)
          : parameters_(read_parameters(params)),
            seed_(static_cast<std::uint64_t>(integer(params, "seed", 0))),
            capacity_(static_cast<std::size_t>(integer(get(params, "max_scatterers")))) {}

      ~KernelMechanism() override {
        if (state_ready_) destroy_state(state_);
        if (rows_.data) cudaFree(rows_.data);
        if (device_transmissions_.data) cudaFree(device_transmissions_.data);
      }

      ModelInfo info() const noexcept override { return metadata; }

      // Build the model's State with the run's device current, and map the
      // one-word fault flag the copy kernel writes.
      Status prepare(const RunContext& run) noexcept override {
        if (run.device < 0 || !run.scene)
          return failure(StatusCode::invalid_argument, "the mechanism needs a CUDA device");
        if (!state_ready_) {
          try {
            state_ = make_state(parameters_);
            state_ready_ = true;
          } catch (const std::exception& error) {
            return fail(StatusCode::invalid_argument,
                        std::string("model setup failed: ") + error.what());
          } catch (...) {
            return failure(StatusCode::internal, "model setup failed with an unknown exception");
          }
        }
        const std::int64_t word[] = {1};
        Status status = prepare_tensor(run, DType::u32, Device::host_pinned, word, fault_);
        void* device = nullptr;
        if (is_ok(status))
          status = cuda_status(cudaHostGetDevicePointer(&device, fault_.data(), 0));
        if (!is_ok(status)) return status;
        fault_host_ = static_cast<unsigned*>(fault_.data());
        fault_device_ = static_cast<unsigned*>(device);
        __atomic_store_n(fault_host_, 0u, __ATOMIC_RELAXED);
        return success();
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
                      const SceneSnapshot&,
                      ICarrierSink& sink,
                      const ExecCtx& ctx) const noexcept override {
        if (!ctx.stream || pulse.header.tx_count < 0 || !state_ready_ || !fault_device_)
          return failure(StatusCode::invalid_argument, "the mechanism call is malformed");
        const std::size_t tx_count = static_cast<std::size_t>(pulse.header.tx_count);
        std::size_t count = 0;
        Status status = run_model(pulse, tx_count, count, ctx);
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

        const CarrierArrays& arrays = reservation.arrays;
        if (tx_count > 0) {
          if (arrays.entry_pos.dtype != DType::f64 || arrays.velocity.dtype != DType::f32 ||
              arrays.amplitude.dtype != DType::c64) {
            status =
                failure(StatusCode::not_supported, "the carrier arrays have an unexpected type");
          } else {
            // Thread 0 writes the anchor even when the block has no scatterers.
            const std::size_t threads = tx_count * count;
            copy_kernel<<<static_cast<unsigned>(threads / 256 + 1), 256, 0, ctx.stream>>>(
                arrays,
                static_cast<const double*>(pulse.device.anchor.data),
                static_cast<const Scatterer*>(rows_.data),
                static_cast<const Transmission*>(device_transmissions_.data),
                capacity_,
                count,
                tx_count,
                fault_device_);
            status = launch_status();
          }
        }
        if (!is_ok(status)) {
          const Status cancel = sink.cancel(reservation.token, ctx);
          return is_ok(cancel) ? status : cancel;
        }
        return sink.submit(header, reservation.token, ctx);
      }

      // What the copy kernel found in the model's rows, read after the
      // streams have completed.
      Status drained_status() const noexcept override {
        const unsigned fault = fault_host_ ? __atomic_load_n(fault_host_, __ATOMIC_RELAXED) : 0u;
        if (fault & kNonfinite)
          return failure(StatusCode::invalid_argument,
                         "the model produced a position, velocity or amplitude that is not "
                         "finite, or left a row unwritten");
        if (fault & kAtTransmitter)
          return failure(StatusCode::invalid_argument,
                         "the model produced a scatterer at the transmit antenna position");
        return success();
      }

     private:
      static constexpr std::uint32_t kMechanismId = 4096;

      // A failure whose text stays valid until the next failure of this model.
      Status fail(StatusCode code, std::string message) const noexcept {
        message_ = std::move(message);
        return failure(code, message_.c_str());
      }

      // Upload the block's transmissions and queue the model's kernels;
      // `count` is the model's scatterers per transmission.
      Status run_model(const PulseBlock& pulse,
                       std::size_t tx_count,
                       std::size_t& count,
                       const ExecCtx& ctx) const noexcept {
        try {
          transmissions_.resize(tx_count);
        } catch (const std::bad_alloc&) {
          return failure(StatusCode::out_of_memory, "transmission staging allocation failed");
        }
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
        // At least one element each, so the model never sees a null pointer.
        Status status =
            device_transmissions_.reserve((tx_count ? tx_count : 1) * sizeof(Transmission),
                                          ctx.stream);
        if (is_ok(status))
          status =
              rows_.reserve((tx_count ? tx_count : 1) * capacity_ * sizeof(Scatterer), ctx.stream);
        // All-ones bytes are NaN, so a row the model leaves unwritten is caught.
        if (is_ok(status) && tx_count)
          status = cuda_status(cudaMemsetAsync(rows_.data,
                                               0xff,
                                               tx_count * capacity_ * sizeof(Scatterer),
                                               ctx.stream));
        // The staging vector is pageable, so the copy has read it on return.
        if (is_ok(status) && tx_count)
          status = cuda_status(cudaMemcpyAsync(device_transmissions_.data,
                                               transmissions_.data(),
                                               tx_count * sizeof(Transmission),
                                               cudaMemcpyHostToDevice,
                                               ctx.stream));
        if (!is_ok(status)) return status;
        try {
          const Block block{pulse.header.epoch.gps_ns, transmissions_.data(), tx_count};
          count = generate(parameters_,
                           state_,
                           seed_,
                           block,
                           static_cast<const Transmission*>(device_transmissions_.data),
                           Output{static_cast<Scatterer*>(rows_.data), capacity_},
                           ctx.stream);
        } catch (const std::exception& error) {
          return fail(StatusCode::internal, std::string("the model failed: ") + error.what());
        } catch (...) {
          return failure(StatusCode::internal, "the model failed with an unknown exception");
        }
        status = launch_status();
        if (!is_ok(status)) return status;
        if (count > capacity_)
          return fail(StatusCode::work_limit,
                      "the model produced " + std::to_string(count) +
                          " scatterers per transmission but max_scatterers is " +
                          std::to_string(capacity_) + "; raise max_scatterers");
        return success();
      }

      Parameters parameters_;
      std::uint64_t seed_;
      std::size_t capacity_;
      State state_{};
      bool state_ready_ = false;
      Tensor fault_;
      unsigned *fault_host_ = nullptr, *fault_device_ = nullptr;
      // Reused by every block.
      mutable std::vector<Transmission> transmissions_;
      mutable DeviceBuffer device_transmissions_, rows_;
      mutable std::string message_;
    };

    Status create(void*, const Params& params, IModel*& out) noexcept {
      return create_model<KernelMechanism>(out, params);
    }
  }  // namespace

  curf::Status register_model(curf::Registry& registry) noexcept {
    return registry.add_model({metadata, &schema, {nullptr, create, delete_model}, {}});
  }
}  // namespace plugin_model
