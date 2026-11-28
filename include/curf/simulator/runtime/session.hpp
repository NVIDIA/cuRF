// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares Session, a Composition with the queued executor.
 *
 * A Session adds external inputs, bounded admission (push), progress (step)
 * and completed blocks (pull), with optional real-time pacing. rearm starts
 * the next dwell (collection) of the prepared pipeline.
 */
#pragma once

#include <curf/simulator/runtime/composer.hpp>
#include <optional>

namespace curf {
  /**
   * New points for one point-scene model, named as under `models:`, anchored
   * at `anchor` (IPointScene::replace_targets).
   *
   * With `trajectory`, the scene must implement ITrajectoryScene and be configured with a
   * trajectory: targets[i] then follows row i of the knots
   * (ITrajectoryScene::replace_trajectories), its position and velocity fields and
   * `anchor` are ignored, and an empty target list with at least one knot leaves the scene
   * empty.
   */
  struct DwellTargets {
    ParamString scene;
    Epoch anchor{};
    std::span<const PointTarget> targets;
    // Optional, so initialized: aggregate initializers that omit it do not warn.
    std::optional<TrajectoryKnots> trajectory{};  // NOLINT(readability-redundant-member-init)
  };

  /**
   * A new phase code for one waveform model, named as under `models:`: the
   * chips of its waveform ID 0, as IWaveform::replace_chips takes them.
   */
  struct DwellChips {
    ParamString waveform;
    std::span<const c128> chips;
  };

  /**
   * New knots for one motion model, named as under `models:`, as
   * IKnotMotion::replace_knots takes them (curf.simulation.platform.sampled
   * implements it).
   */
  struct DwellMotion {
    ParamString model;
    MotionKnots knots;
  };

  /**
   * What changes at the next dwell. An absent start begins it where the
   * current dwell ends. The spans, and the arrays they reach, are read only
   * during rearm. Empty spans change nothing.
   */
  struct DwellUpdate {
    std::optional<Epoch> start;
    std::span<const DwellTargets> targets;
    std::span<const DwellChips> chips;
    // Optional, so initialized: aggregate initializers that omit it do not warn.
    std::span<const DwellMotion> motions{};  // NOLINT(readability-redundant-member-init)
  };

  /**
   * Queued pipeline facade with the Composition lifecycle: load_plugin,
   * configure_yaml or configure (once, either entry), optional
   * set_consumer_streams, then check or prepare, then push/step/pull per
   * block, optional rearm between dwells, and close.
   *
   * Threading: a concurrent or callback-reentrant fallible call returns
   * work_limit ("another Session call is active") instead of blocking.
   * Nonfallible metadata queries need external serialization with every
   * mutating call; output leases have their own thread-safe ownership.
   * Destruction needs no concurrent call. When construction fails to
   * allocate, every fallible call returns out_of_memory and close succeeds.
   */
  class CURF_RUNTIME_EXPORT Session {
   public:
    /** Creates an unconfigured session with `options`. */
    explicit Session(const ComposerOptions& options = {}) noexcept;
    /** Closes the session (see close); a close failure is not reported. */
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    /** As Composition::load_plugin. */
    Status load_plugin(const PluginRequest& request, config::Error& error) noexcept;
    /** As Composition::registry. */
    const Registry& registry() const noexcept;
    /** As Composition::failure_origin. */
    CompositionFailureOrigin failure_origin() const noexcept;
    /** As Composition::configure_yaml. */
    Status configure_yaml(ParamString text,
                          const CompositionOverride* overrides,
                          std::size_t count,
                          config::Error& error) noexcept;
    /** As Composition::configure: the same pipeline from a tree of SI values, without YAML. */
    Status configure(const Params& pipeline, config::Error& error) noexcept;
    /**
     * Consumer streams, set after configure and before the first admitted
     * prepare: up to two distinct, owning, explicit streams on logical device
     * 0, the configured device; an empty span clears the list. The span is
     * read only during this call, and a validation failure keeps the previous
     * list.
     * - The first admitted prepare freezes the list, even if it fails.
     * - Wrong lifecycle or stream values return invalid_argument.
     * - More than two streams, or more than 256 internal plus external
     *   streams, return work_limit before any stream is read.
     * - A busy facade returns work_limit and changes nothing.
     * Replacing or clearing the list can run the last owner's CUDA stream
     * cleanup. Prepared outputs keep their own stream owners; this list does
     * not replace wait_ready/record_use or lease release.
     */
    Status set_consumer_streams(std::span<const Stream> streams) noexcept;
    /** As Composition::load_antenna_table. */
    Status load_antenna_table(ParamString model, const AntennaTableGrid& grid) noexcept;
    /** As Composition::check: configure every stage on the host, then close. */
    Status check(config::Error& error) noexcept;
    /** As Composition::check_without_run_context. */
    Status check_without_run_context(config::Error& error) const noexcept;
    /** As Composition::prepare(config::Error&), with the queued executor. */
    Status prepare(config::Error& error) noexcept;
    /** As Composition::prepare, with the queued executor. */
    Status prepare(const RunContext& run,
                   const ContractOwner& owner,
                   config::Error& error) noexcept;
    /** As Composition::graph_stats. */
    Status graph_stats(GraphStats& out) const noexcept;
    /** As Composition::plan_report. */
    Status plan_report(PlanReport& out) const noexcept;
    /** As Composition::plan_contribution_count. */
    std::size_t plan_contribution_count() const noexcept;
    /** As Composition::plan_contribution. */
    Status plan_contribution(std::size_t index, PlanContribution& out) const noexcept;
    /** As Composition::block_count; after rearm, the new dwell's blocks. */
    std::size_t block_count() const noexcept;
    /** As Composition::block_at; after rearm, the new dwell's headers. */
    Status block_at(std::size_t index, BlockHeader& out) const noexcept;
    /** As Composition::authored_block_count. */
    std::size_t authored_block_count() const noexcept;
    /** As Composition::authored_block_at. */
    Status authored_block_at(std::size_t index, BlockHeader& out) const noexcept;
    /** As Composition::output_count. */
    std::size_t output_count() const noexcept;
    /** As Composition::output_at. */
    Status output_at(std::size_t index, ParamString& stage, ParamString& port) const noexcept;
    /**
     * Node and input-port indices for InputBinding. Only inputs that the
     * pipeline declares under the stage's capacity.inputs are found; an
     * unknown or undeclared endpoint, a TruthRecord port with truth disabled,
     * or a call before configure or after close returns invalid_argument.
     */
    Status input_endpoint(ParamString stage,
                          ParamString port,
                          std::size_t& node,
                          std::size_t& input) const noexcept;
    /**
     * Node and output-port indices for CompletedBlock::published and output.
     * Refusals as for input_endpoint.
     */
    Status output_endpoint(ParamString stage,
                           ParamString port,
                           std::size_t& node,
                           std::size_t& output) const noexcept;
    /**
     * Admit block `header` with its external inputs (QueuedExecutor::submit).
     * Each InputBinding and its nested host metadata must be complete and
     * CPU-readable during the call. Its owner callbacks order the borrowed
     * CUDA payloads.
     * - Before prepare or after close: failed with invalid_argument; after
     *   stop: failed with stopped.
     * - A header that fails BlockHeader validation, has another run ID or,
     *   with authored release offsets, differs from the next authored block
     *   fails with invalid_argument.
     * - With real-time pacing, a block pushed before its release time gets
     *   back_pressure with Pressure::pacing; next_deadline tells when to retry.
     */
    StepResult push(const BlockHeader& header, std::span<const InputBinding> inputs = {}) noexcept;
    /**
     * Progress admitted blocks without blocking (QueuedExecutor::poll).
     * Before prepare or after close it returns a default failed result.
     */
    StepResult step() noexcept;
    /**
     * Take the oldest completed block (QueuedExecutor::take). The block owns
     * its outputs after close and Session destruction. invalid_argument
     * before prepare or after close.
     */
    Status pull(CompletedBlock& out) noexcept;
    /**
     * Release time of the next push under real-time pacing. Never sleeps.
     * Returns work_limit and leaves `out` unchanged when there is no
     * deadline (no pacing, or pacing not yet started); invalid_argument
     * before prepare or after close.
     */
    Status next_deadline(std::chrono::steady_clock::time_point& out) const noexcept;
    /**
     * Start the next dwell with the same prepared pipeline:
     * - Allowed after prepare and before close, when every block of the
     *   current dwell was pushed exactly once (or none was) and every pushed
     *   block has been pulled; otherwise invalid_argument. Output leases on
     *   earlier blocks may still be held. A device fault that the dwell's
     *   completed work reports (IStageDrainStatus) fails the re-arm and is
     *   latched as the run fault, as is any latched fault already.
     * - Every stage and model must implement ICollectionStart; the pipeline
     *   needs one ICollectionTimeline. Targets go to the named point scenes
     *   (IPointScene::check_targets, or ITrajectoryScene::check_trajectories for an
     *   entry with a trajectory), chips to the named waveforms
     *   (IWaveform::check_chips) and knots to the named motion models
     *   (IKnotMotion::check_knots). A name that matches no model, a model
     *   without the interface, or a model named twice in one list is refused
     *   with invalid_argument.
     * - Two-phase: every check runs first, and any refusal returns its status
     *   with nothing changed. Then the knots, targets and chips are replaced,
     *   in that order, and every component applies the collection start; an
     *   apply failure (CUDA or I/O) is latched as the run fault. Models
     *   without a re-arm entry keep their current knots, targets and code.
     * - Re-arm runs CUDA work on the caller's thread (the chip and trajectory knot
     *   uploads and the matched-filter rebuild): the caller's current device must be the
     *   Session's, and no stream of the Session may be capturing. A device or
     *   capture mismatch is refused in the check phase.
     * - Afterwards block_at returns the new dwell's headers (their epochs moved
     *   with the collection epoch), and real-time pacing restarts.
     * A refusal's message stays valid until the next rearm or destruction.
     */
    Status rearm(const DwellUpdate& update) noexcept;
    /** As Composition::stop; later pushes fail with StatusCode::stopped. */
    Status stop() noexcept;
    /**
     * Close admission, drain queued work and release the consumer streams.
     * Retry if another call is active. Once this call gets the reservation,
     * admission closes even when live outputs cause work_limit. Without a
     * prepared executor it returns the preparation failure, or success.
     */
    Status close() noexcept;

   private:
    struct Impl;
    Impl* impl_ = nullptr;
  };
}  // namespace curf
