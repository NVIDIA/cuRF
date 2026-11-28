// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulation/radio/receiver_effect.hpp>
#include <curf/simulator/runtime/executor.hpp>

namespace curf::radio {
  /**
   * Check the setup prerequisites of a prepared model: logical CUDA device
   * zero, scene, phases and allocator present, finite frame anchors,
   * round-to-nearest, and queryable runtime pools. Creates no pool or
   * allocation. Returns invalid_argument or the scene, phase or pool error.
   */
  inline Status check_run_context(const RunContext& run) noexcept {
    if (run.device != 0 || !run.scene || !run.phases || !run.alloc ||
        std::fegetround() != FE_TONEAREST)
      return failure(StatusCode::invalid_argument,
                     "point models require owned scene/phases, device zero and round-to-nearest");

    Status status = validate(*run.scene);
    if (!is_ok(status)) return status;
    for (int i = 0; i < 3; ++i)
      if (!std::isfinite(run.scene->frame.reference_anchor[i]) ||
          !std::isfinite(run.scene->frame.recenter_origin[i]))
        return failure(StatusCode::invalid_argument, "point scene frame is nonfinite");
    status = validate(*run.phases);
    if (!is_ok(status)) return status;

    // Prepared allocations are charged to the runtime's configured pools.
    for (const Device device : {Device::cuda, Device::host_pinned, Device::host}) {
      PoolStats stats{};
      status = prepare_pool_stats(run, device, stats);
      if (!is_ok(status)) return status;
    }
    return success();
  }

  /**
   * Shared lifecycle of receiver effects: prepare checks the run context,
   * runs the effect's storage setup and kernel warm-up on the runtime's setup
   * stream and waits for them; apply requires a prepared effect. The model is
   * marked prepared only after success. Derived classes implement warm and,
   * when they need setup, prepare_storage.
   */
  class ReceiverEffectBase : public IReceiverEffect {
   public:
    /**
     * Prepare once. A second call or a rounding mode other than
     * round-to-nearest returns invalid_argument; check_run_context, stream,
     * storage, warm-up and synchronization errors are returned unchanged.
     */
    Status prepare(const RunContext& run) noexcept override {
      if (prepared_)
        return failure(StatusCode::invalid_argument, "receiver effect is already prepared");
      if (std::fegetround() != FE_TONEAREST)
        return failure(StatusCode::invalid_argument, "receiver effect requires round-to-nearest");
      Status status = check_run_context(run);
      if (!is_ok(status)) return status;
      Stream stream;
      status = prepare_stream(run, stream);
      if (!is_ok(status)) return status;
      status = prepare_storage(run, stream.handle());
      if (is_ok(status)) status = warm(stream.handle());
      const Status completed = stream.synchronize();
      if (!is_ok(status)) return status;
      if (!is_ok(completed)) return completed;
      run_id_ = run.run_id;
      prepared_ = true;
      return success();
    }

   protected:
    /** Launch the effect's kernels once with no samples on `stream`. */
    virtual Status warm(cudaStream_t stream) noexcept = 0;
    /**
     * Setup before the warm-up (for example an upload or a plan), enqueued on
     * `stream`; prepare waits for it. The default does nothing.
     */
    virtual Status prepare_storage([[maybe_unused]] const RunContext& run,
                                   [[maybe_unused]] cudaStream_t stream) noexcept {
      return success();
    }

    std::uint64_t run_id_ = 0;  ///< RunContext::run_id of the successful prepare; 0 before.
    bool prepared_ = false;     ///< Set only after prepare succeeds; apply refuses until then.
  };
}  // namespace curf::radio
