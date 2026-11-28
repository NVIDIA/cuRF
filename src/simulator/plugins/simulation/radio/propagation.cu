// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Vacuum and constant-loss propagation.
 *
 * Constant loss applies the one-way power loss `one_way_power_loss` (at least
 * one) on each leg, so an echo's power is divided by its square; apply scales
 * amplitudes by 1/one_way_power_loss in one kernel. Vacuum only marks the
 * atmosphere as applied.
 */
#include "common/models.hpp"
#include "radio/device_math.cuh"
#include "radio/propagation_kernels.cuh"

namespace curf::scene::detail {

  Propagation::Propagation(const Params& params, bool is_constant) : constant_(is_constant) {
    if (constant_) one_way_power_loss_ = number(get(params, "one_way_power_loss"));
    require(one_way_power_loss_ >= 1, "propagation loss must be at least one");
  }

  ModelInfo Propagation::info() const noexcept {
    return model_info(constant_ ? "curf.simulation.propagation.constant_loss"
                                : "curf.simulation.propagation.vacuum",
                      "IPropagation");
  }

  Status Propagation::prepare(const RunContext& run) noexcept {
    const Status status = prepare_once(prepared_, run);
    if (!is_ok(status) || !constant_) return status;
    // Load the kernel now so the first block does not pay for it.
    Stream stream;
    Status warmed = prepare_stream(run, stream);
    if (is_ok(warmed)) {
      loss_kernel<<<1, 1, 0, stream.handle()>>>(nullptr, 0, 1);
      warmed = launch_status();
      const Status completion = stream.synchronize();
      if (is_ok(warmed)) warmed = completion;
    }
    if (!is_ok(warmed)) prepared_ = false;
    return warmed;
  }

  // Apply the constant one-way loss on both legs. The kAppliedAtmosphere bit
  // tells later stages it is already in the amplitudes.
  Status Propagation::apply(const PulseBlock& pulse,
                            CarrierBatch& batch,
                            ICarrierSink* extra,
                            const ExecCtx& ctx) const noexcept {
    if (!prepared_ || extra ||
        batch.header.block_index != static_cast<std::uint64_t>(pulse.header.block_index))
      return invalid("propagation call differs");
    Status status = validate(batch);
    if (!is_ok(status)) return status;
    status = gpu_context(ctx);
    if (!is_ok(status)) return status;
    if (batch.header.applied & kAppliedAtmosphere) return success();

    TensorLayout layout;
    status = dense_layout(batch.arrays.amplitude.dtype,
                          {batch.arrays.amplitude.shape, batch.arrays.amplitude.rank},
                          layout);
    if (!is_ok(status)) return status;
    if (batch.arrays.amplitude.dtype != DType::c64)
      return unsupported("propagation needs c64 carrier amplitudes");
    unsigned blocks = 0;
    status = sample_grid(layout.elements, blocks);
    if (!is_ok(status)) return status;
    if (layout.elements && one_way_power_loss_ != 1)
      loss_kernel<<<blocks, 128, 0, ctx.stream>>>(static_cast<c64*>(batch.arrays.amplitude.data),
                                                  layout.elements,
                                                  one_way_power_loss_);
    status = launch_status();
    if (is_ok(status)) batch.header.applied |= kAppliedAtmosphere;
    return status;
  }
}  // namespace curf::scene::detail
