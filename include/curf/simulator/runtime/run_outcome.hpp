// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Optional stage interfaces for faults found after GPU work drains.
 *
 * At the end of a run the executor completes every stream, then (1) asks every stage
 * that ran and implements IStageDrainStatus for a fault that only the completed work
 * can show, (2) tells every stage that implements IRunFaultObserver about the run's
 * first fault, if there is one, and only then (3) calls finish on the stages. So an
 * output stage never finalizes a run as complete when a stage has failed, even when
 * the failure is found only in the last block's device work.
 */
#pragma once

#include <curf/core/status.hpp>
#include <curf/simulator/runtime/plugin.hpp>

namespace curf {
  /**
   * A stage whose device work can find a fault that the host learns only after the work
   * completes (for example a device check that stores a flag in mapped pinned memory).
   * Called once, after every stream has completed and before any finish; it must not
   * launch work or wait. A failure is a run fault.
   */
  class CURF_RUNTIME_EXPORT IStageDrainStatus {
   public:
    virtual ~IStageDrainStatus();
    /** Return the fault the completed work found, or success. */
    virtual Status drained_status() const noexcept = 0;
  };

  /**
   * An output stage that marks its output incomplete after a run fault. Called once,
   * before any finish, with the run's first fault, and only when the run has one. A run
   * stopped before its last block (Composition::stop, Session::stop) without a fault
   * calls it with StatusCode::stopped.
   */
  class CURF_RUNTIME_EXPORT IRunFaultObserver {
   public:
    virtual ~IRunFaultObserver();
    /** Receive the run's first fault (or a stopped status) before finish. */
    virtual void run_faulted(Status fault) noexcept = 0;
  };
}  // namespace curf
