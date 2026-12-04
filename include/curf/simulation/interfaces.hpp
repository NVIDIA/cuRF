// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares the model interfaces at the scene, radio and DSP boundaries.
 *
 * Registry factories create models that the pipeline retains. Calls borrow
 * tensor views, execution contexts and the shared scene snapshot. CUDA methods
 * enqueue on ExecCtx::stream, and the caller keeps all storage live until that
 * work completes. Unsupported operations return a Status instead of guessing.
 */

#pragma once

#include <array>
#include <curf/contracts/data.hpp>
#include <curf/contracts/export.hpp>
#include <curf/coordinates/grid.hpp>
#include <curf/core/allocator.hpp>
#include <limits>
#include <span>

namespace curf {
  struct PhaseReferenceStore;

  /**
   * One call's execution resources. device is a logical CUDA ordinal; alloc,
   * limits and scratch stay owned by the runtime. workspace is leased to this
   * call alone and must not escape it or be used on another stream. rng is the
   * stable run key, not mutable RNG state.
   */
  struct ExecCtx {  // per call
    cudaStream_t stream;
    std::int32_t device;
    IAllocator* alloc;
    TensorView workspace;  ///< borrowed scratch, exclusively leased for this call
    RngKey rng;
    const WorkLimits* limits;
  };

  /**
   * Setup resources and immutable run-level scene and phase references, passed
   * to prepare(). prepare may allocate through alloc. Copying this context
   * acquires no reference; the run owner keeps these objects live.
   */
  struct RunContext {
    std::uint64_t run_id;
    std::int32_t device;
    IAllocator* alloc;
    const SceneSnapshot* scene;         ///< null for models that do not need it
    const PhaseReferenceStore* phases;  ///< immutable ideal-clock and oscillator references
  };

  /**
   * Optional setup interface for models that produce or consume derived truth
   * and labels. The pipeline sets one policy before configure/prepare;
   * repeating it is harmless, changing it afterward must fail. Physical
   * geometry and signal inputs stay required either way.
   */
  class CURF_CONTRACTS_EXPORT ITruthControl {
   public:
    virtual ~ITruthControl();
    /** Enable or disable derived truth; a failure refuses the model or stage. */
    virtual Status set_truth_enabled(bool enabled) noexcept = 0;
  };

  /**
   * When a model instance may be reused for another call. The registration
   * gives an upper bound; an instance may be more conservative.
   * - block_retired: after the block, its published storage and all downstream
   *   users are retired.
   * - gpu_complete: after every earlier call's GPU work completes; private
   *   writable storage must not escape.
   * - immutable_model: any time; only for models with no per-call mutation.
   */
  enum class ReusePolicy : std::uint8_t {
    block_retired = 0,
    gpu_complete = 1,
    immutable_model = 2
  };

  /** Immutable registration identity, interface version and reuse declaration. */
  struct ModelInfo {
    const char* type_name;     ///< registry name, e.g. "curf.antenna.gaussian"
    const char* interface_id;  ///< e.g. "IAntennaPattern"
    /// @{
    /** Version of interface_id that the model implements. */
    std::uint16_t interface_major, interface_minor;
    /// @}
    std::uint32_t capabilities;                      ///< interface-specific bits
    ReusePolicy reuse = ReusePolicy::block_retired;  ///< when an instance may serve another call
  };

  /** Per-slot scratch can overlap; shared scratch calls must be serialized. */
  enum class ScratchPolicy : std::uint8_t { per_slot, shared_serialized };

  /** One call's scratch bounds plus separate model/stage persistent bytes. */
  struct WorkspaceRequirements {
    /// @{
    /**
     * Scratch for one active call: the least the model accepts, and the size the
     * planner grows toward when the plan fits (at least minimum_bytes).
     */
    std::size_t minimum_bytes, preferred_bytes;
    /// @}
    std::size_t persistent_bytes;  ///< accumulators outside block slots
    ScratchPolicy policy;          ///< controls simultaneous scratch ownership
  };

  /**
   * Base of every registry-created model. prepare() sets up run resources
   * before the first block; later calls borrow them. ReusePolicy and the
   * workspace requirements together bound how calls may overlap. A returned
   * error does not mean already queued CUDA work has completed.
   */
  class CURF_CONTRACTS_EXPORT IModel {
   public:
    virtual ~IModel();
    /** Registration identity and reuse; the pipeline refuses invalid metadata. */
    virtual ModelInfo info() const noexcept = 0;
    /** Called once, before the first receive block is admitted. */
    virtual Status prepare(const RunContext& run) noexcept = 0;
    /** Storage needed for this receive-window count; the default needs none. */
    virtual WorkspaceRequirements workspace_requirements(
        [[maybe_unused]] std::int32_t pulses_per_block) const noexcept {
      return {0, 0, 0, ScratchPolicy::shared_serialized};
    }
  };

  /** One atomic timeline collection (a CPI, frame or burst) on the receive-window axis. */
  struct TimelineUnit {
    std::int64_t first_window;
    std::int32_t windows;
  };

  /**
   * What every receive window and transmission of a timeline shares, and what
   * consumers may assume about its schedule. Times are seconds, frequencies
   * Hz. The sample axis is seconds after each window's receive time for the
   * fast_time and dechirped domains and RF Hz for fd_stepped.
   */
  struct TimelineDescription {
    Domain domain;              ///< signal domain of every window; sets the sample axis
    std::int32_t sample_count;  ///< samples per window
    /// @{
    /** Every window's sample axis: SC0, the value at sample 0, and SCSS, the step. */
    double axis0, axis_step;
    /// @}
    std::uint64_t collection_id;   ///< slow RCS fluctuation shares one draw per collection
    Epoch collection_epoch;        ///< GPS origin of the timeline's own clock
    std::int64_t first_window;     ///< index of the first receive window
    std::int64_t planned_windows;  ///< total_windows(); -1 when unbounded
    double carrier_hz;             ///< RF carrier; dechirped: the ramp RF start frequency
    double pri_s;                  ///< the nominal window interval when uniform_pri, else 0
    double lookback_s;             ///< see transmit_history; 0: each window hears only its own
    /**
     * Transmitter loss L_tx >= 1, a linear power ratio between each
     * transmission's peak_power_w and the antenna: P_t / L_tx is radiated.
     */
    double tx_loss = 1;
    std::int32_t ddm_transmitters = 0;   ///< simultaneous TXs per FMCW ramp, zero outside DDM
    std::int32_t ddm_history_ramps = 0;  ///< exact ramp look-back for DDM
    /// @{
    /**
     * Receiver and transmitter IDs, and the IDs of the run-level transmit and
     * receive phase references (a run-context phase `id`).
     */
    std::uint32_t receiver_id, transmitter_id, tx_phase_ref_id, rx_phase_ref_id;
    /// @}
    std::array<c64, 2> nominal_rx_jones;  ///< unit receive polarization reference [H, V]
    bool nominal_rx_jones_authored;       ///< false: the default H reference
    /**
     * monostatic: one platform transmits and receives. bistatic: the
     * receive poses come from a receiver platform of their own (the schedule
     * stage's receiver_platform), and delays are range sums. Fast time only.
     */
    LinkGeometry geometry = LinkGeometry::monostatic;
    /// @{
    /**
     * Capabilities. bounded: planned_windows >= 0. uniform_pri: consecutive
     * nominal transmissions are pri_s apart (to 64 ulp). constant_carrier:
     * every transmission is modulated onto carrier_hz, although a dechirped
     * ramp's TransmitSlice::carrier_hz is its RF frequency at the middle ADC
     * sample.
     */
    bool bounded, uniform_pri, constant_carrier;
    /// @}
  };

  /** Authored FMCW DDM schedule. Spans borrow the immutable timeline. */
  struct DdmCodeDescription {
    std::int32_t num_tx = 0, ramps = 0, ramps_per_code = 1;
    std::int64_t first_ramp_id = 0;
    std::span<const double> doppler_offsets, initial_phase_rad, phase_codes_rad;
  };

  /** Optional authored codes for a timeline capable of FMCW DDM. */
  class CURF_CONTRACTS_EXPORT IDdmTimeline {
   public:
    virtual ~IDdmTimeline();
    /** Returns not_supported for an uncoded timeline. */
    virtual Status ddm_code(DdmCodeDescription& out) const noexcept = 0;
  };

  /**
   * Defines receive windows and source transmissions; owns no targets.
   * Returned descriptors borrow implementation storage, so a stage retains the
   * model or copies the rows before a later query can replace them. Explicit
   * epochs and IDs keep the results independent of how blocks are split.
   * describe, windows, transmissions and transmit_history are host calls that
   * are valid from construction (after the model's own bindings) and return
   * the same rows before and after prepare. Row queries fill caller-owned
   * host tensors: out.count (or the window count) gives the rows, and a
   * destination that is too small fails with work_limit. Pose fields are
   * left untouched; poses come from IKinematics.
   */
  class CURF_CONTRACTS_EXPORT ITimeline : public IModel {
   public:
    ~ITimeline() override;
    /**
     * Collection summary and capabilities of the current collection. It changes only at a
     * collection start (ICollectionStart, after ICollectionTimeline::next_collection or
     * ICollectionRestage::restage_collection staged it) and when replaced parameters
     * (IParamUpdate) change values it carries; otherwise it is fixed for the model's lifetime.
     */
    virtual Status describe(TimelineDescription& out) const noexcept = 0;
    /** Receive-window count, or -1 for an unbounded (real-time) timeline. */
    virtual std::int64_t total_windows() const noexcept = 0;
    /**
     * Every transmission that can echo into windows [first, first + count):
     * those from lookback_s before the first window's receive time up to the
     * end of the last window, in chronological order, each window's nominal
     * transmission included. Offsets use `epoch`. out.count is the capacity
     * on entry and the row count on success; work_limit also reports a
     * look-back that reaches before the timeline's first transmission when
     * earlier echoes could be missing.
     */
    virtual Status transmit_history(std::int64_t first,
                                    std::int32_t count,
                                    Epoch epoch,
                                    TransmitSlice& out) const noexcept = 0;
    /**
     * The row count transmit_history returns for windows [first, first + count),
     * without the rows. The memory planner sizes transmit-row storage and
     * writes each block's tx_count from it. The default answers `count` for a
     * timeline with no look-back and not_supported otherwise; a timeline with
     * a look-back must override it to be composed into a pipeline.
     */
    virtual Status transmit_count(std::int64_t first,
                                  std::int32_t count,
                                  std::int32_t& out) const noexcept;
    /** Fill at most max_units collection descriptors starting at from_window. */
    virtual Status units(std::int64_t from_window,
                         std::int32_t max_units,
                         TimelineUnit* out,
                         std::int32_t* unit_count) const noexcept = 0;
    /**
     * Times, sampling, beams and nominal transmissions for windows
     * [first, first + count), with time offsets relative to `epoch`. Poses come
     * from IKinematics.
     */
    virtual Status windows(std::int64_t first,
                           std::int32_t count,
                           Epoch epoch,
                           Windows& windows,
                           WindowSar& sar) const noexcept = 0;
    /**
     * Transmissions in [t0, t1), without positions; offsets use `epoch` and IDs
     * are explicit and stable. A pure function of time for fixed timelines.
     */
    virtual Status transmissions(Epoch t0,
                                 Epoch t1,
                                 Epoch epoch,
                                 TransmitSlice& out) const noexcept = 0;
  };

  /** CollectionStart::transmission_id_shift of a timeline that does not report it. */
  inline constexpr std::int64_t kUnknownTransmissionIdShift =
      std::numeric_limits<std::int64_t>::min();

  /**
   * The start of the next collection (dwell) of a prepared pipeline, sent by
   * Session::rearm. `timeline` is the restarted timeline's description: only
   * collection_id and collection_epoch differ from the previous dwell's, unless
   * the re-arm replaced the timeline's parameters (DwellUpdate::params,
   * IParamUpdate), which may also change the values its type documents as
   * replaceable (for curf.simulation.timeline, carrier_hz and tx_loss).
   * `dwell` counts the collections the pipeline has started (1 at the first
   * re-arm; the configured collection is dwell 0). Session::restage sends the
   * configured collection again before any of its blocks ran: dwell 0, the
   * same collection_id, and only collection_epoch (and replaced values) may
   * differ.
   */
  struct CollectionStart {
    TimelineDescription timeline;
    std::uint64_t dwell;
    /**
     * How far every transmission ID of this collection lies from the same
     * transmission's ID in the configured collection (dwell 0): the same
     * amount for every transmission, fills included, and 0 for dwell 0. For
     * curf.simulation.timeline it is the sum of max(base IDs) over the
     * earlier collections, dwell * max(base IDs) while the base IDs stay as
     * configured (see ICollectionTimeline). kUnknownTransmissionIdShift when
     * the timeline does not report it, which includes a collection whose base
     * IDs a parameter replacement changed (its transmissions have no
     * counterpart in the configured collection); a component that follows the
     * transmission IDs (the receiver phase error) then refuses the collection
     * start.
     */
    std::int64_t transmission_id_shift = kUnknownTransmissionIdShift;
  };

  /**
   * Optional interface of a stage or model that can follow a re-arm to the
   * next collection. The Session finds it by dynamic_cast and runs two phases:
   * check_collection_start on every implementer, which must not change any
   * state, and only when all of them succeed, apply_collection_start on every
   * implementer, which replaces whatever the component derived from the
   * previous collection (a cached TimelineDescription, per-collection
   * counters, output files). apply fails only on a CUDA or I/O error, which
   * the Session latches as a run fault. Both are called on a quiescent
   * pipeline: no block is in flight and every earlier block's work is
   * complete. The caller may still hold leases on earlier blocks' published
   * outputs, and their readers may still run on its own streams, so apply
   * must not change storage that a published output aliases; private host
   * state, and device storage that only this component's own (completed)
   * work reads, may change. A stage or model without this interface cannot
   * be re-armed; one that keeps nothing from the collection implements it
   * with CollectionIndependent.
   */
  class CURF_CONTRACTS_EXPORT ICollectionStart {
   public:
    virtual ~ICollectionStart();
    /** Whether apply_collection_start would accept `start`; changes no state. */
    virtual Status check_collection_start(const CollectionStart& start) const noexcept = 0;
    /** Replace the state derived from the previous collection. */
    virtual Status apply_collection_start(const CollectionStart& start) noexcept = 0;
  };

  /** ICollectionStart for a component that keeps nothing from the collection. */
  class CollectionIndependent : public ICollectionStart {
   public:
    Status check_collection_start(
        [[maybe_unused]] const CollectionStart& start) const noexcept override {
      return success();
    }
    Status apply_collection_start([[maybe_unused]] const CollectionStart& start) noexcept override {
      return success();
    }
  };

  /**
   * Optional ITimeline extension that restarts the timeline for the next
   * collection, as Session::rearm does. next_collection stages the restart
   * and fills `out` with the next collection's description and dwell, without
   * changing anything a query can see:
   * - the epoch is *start, or the end of the current collection when start is
   *   null; a start before that end is refused ("dwells may not overlap");
   * - the collection ID is the current one plus one;
   * - every transmission ID (fills included) is its base ID plus a shift,
   *   the sum of max(base IDs) over the earlier collections (dwell *
   *   max(base IDs) while the base IDs stay as configured), so the dwells'
   *   IDs are disjoint; the base IDs are the configured ones, or those of
   *   parameters the timeline took (IParamUpdate) for this collection (for
   *   curf.simulation.timeline, the authored IDs plus
   *   transmission_id_offset, with the step taken from the authored IDs
   *   alone); `out.transmission_id_shift` reports that shift while the base
   *   IDs are the configured ones, and kUnknownTransmissionIdShift otherwise
   *   or when the timeline does not report it;
   * - pulse times keep their offsets from the epoch, with any jitter redrawn
   *   from the new collection and transmission IDs, as a fresh run would.
   * A restart that would change anything else in the description is refused;
   * values the timeline took from new parameters earlier in the same re-arm
   * (IParamUpdate) are part of the description it stages, and so is a
   * receive layout they replace (curf.simulation.timeline: the window
   * count, axis0, the pulse times and the base IDs). The timeline's own
   * ICollectionStart commits the staged collection; a new call replaces an
   * uncommitted one.
   */
  class CURF_CONTRACTS_EXPORT ICollectionTimeline {
   public:
    virtual ~ICollectionTimeline();
    /** Stage the next collection; `start` may be null (see above). */
    virtual Status next_collection(const Epoch* start, CollectionStart& out) noexcept = 0;
  };

  /**
   * Optional extension of an ICollectionTimeline that stages its current collection again, as
   * Session::restage does before any block of the configured collection was pushed.
   * restage_collection fills `out` as next_collection does, without changing anything a query
   * can see, for the same collection:
   * - the epoch is *start, or the current collection epoch when start is null; any epoch in
   *   the Epoch range is accepted, since no earlier collection ran;
   * - the collection ID and the dwell count stay as they are; so does every transmission ID,
   *   unless replaced parameters (IParamUpdate) gave the timeline other base IDs, which the
   *   staged collection then uses (curf.simulation.timeline: the base IDs plus its
   *   transmission_id_offset); `out.transmission_id_shift` is 0, or kUnknownTransmissionIdShift
   *   when the IDs are not the configured ones or the timeline does not report it;
   * - pulse times keep their offsets from the epoch, with any jitter drawn as for the current
   *   collection (the same collection and transmission IDs give the same draws), unless
   *   replaced parameters gave the timeline another receive layout (window count, pulse
   *   timing, axis0), which the staged collection then has, as next_collection stages one.
   * Only the configured collection (dwell 0) can be staged again; a timeline that has started
   * a later collection refuses with invalid_argument. The timeline's own ICollectionStart
   * commits the staged collection; a new call replaces an uncommitted one, and so does a
   * next_collection call. Without this interface a pipeline refuses Session::restage with
   * not_supported.
   */
  class CURF_CONTRACTS_EXPORT ICollectionRestage {
   public:
    virtual ~ICollectionRestage();
    /** Stage the current collection again; `start` may be null (see above). */
    virtual Status restage_collection(const Epoch* start, CollectionStart& out) noexcept = 0;
  };

  /**
   * Physical motion shared by the scene and radio adapters; changing the
   * waveform does not change it. pose() fills caller tensors at explicit times;
   * each implementation documents its memory locations, interpolation and
   * attitude approximations.
   */
  class CURF_CONTRACTS_EXPORT IKinematics : public IModel {
   public:
    ~IKinematics() override;
    /** The platform or instance this track drives. */
    virtual std::uint64_t entity_id() const noexcept = 0;
    /**
     * Poses at arbitrary times in the scene frame; a pure function of time.
     * Body axes are x toward the bow (or nose), y to port and z up; the
     * attitude is the body-to-scene Hamilton quaternion [w,x,y,z]. The angular
     * velocity w is the scene-frame rate of that rotation, q' = 0.5 (0, w) q,
     * so a body point r from the body origin moves at vel + w x R(q) r. A
     * caller that does not need w passes an empty view (null data); the
     * model then writes only the first three outputs.
     */
    virtual Status pose(Epoch epoch,
                        const TensorView& t_s,       ///< f64 [N]; s since epoch
                        TensorView pos,              ///< f64 [N, 3]; m
                        TensorView vel,              ///< f64 [N, 3]; m/s
                        TensorView attitude,         ///< f64 [N, 4]; quaternion, body to scene
                        TensorView angular_velocity  // f64 [N, 3]; rad/s, scene frame; or empty
    ) const noexcept = 0;
    /** Optional node transforms, f64 [N, nodes, 4, 4]; the default refuses. */
    virtual Status articulation([[maybe_unused]] Epoch epoch,
                                [[maybe_unused]] const TensorView& t_s,
                                [[maybe_unused]] TensorView node_transforms) const noexcept {
      return {StatusCode::not_supported, "no articulation"};
    }
  };

  /**
   * Knots of a sampled motion, as IKnotMotion takes them: N knots at times_s
   * (seconds after `epoch`, strictly increasing), with positions_m [N, 3] in
   * scene meters, optional velocities_m_s [N, 3] in meters per second and
   * optional attitudes [N, 4], body-to-scene quaternions [w,x,y,z]. Rows are
   * dense and row-major; an empty span means the field is absent. The spans
   * are borrowed and read only during the call that receives them.
   */
  struct MotionKnots {
    Epoch epoch{};
    std::span<const double> times_s;
    std::span<const double> positions_m;
    // Optional, so initialized: aggregate initializers that omit them do not warn.
    std::span<const double> velocities_m_s{};  // NOLINT(readability-redundant-member-init)
    std::span<const double> attitudes{};       // NOLINT(readability-redundant-member-init)
  };

  /**
   * Optional IKinematics extension whose motion is defined by knots that can
   * be replaced in place, as Session::rearm does between dwells
   * (DwellUpdate::motions). The Session finds it by dynamic_cast and runs two
   * phases, like ICollectionStart: check_knots, which must not change any
   * state, and only when every check of the re-arm succeeds, replace_knots.
   * Both run on a quiescent pipeline, on the caller's thread.
   */
  class CURF_CONTRACTS_EXPORT IKnotMotion {
   public:
    virtual ~IKnotMotion();
    /**
     * Whether replace_knots would accept `knots`; changes no state. Refuses,
     * with invalid_argument, what the model's construction refuses, and with
     * work_limit more knots than the model reserved.
     */
    virtual Status check_knots(const MotionKnots& knots) const noexcept = 0;
    /**
     * Replace the knots: afterwards every pose() equals that of a model
     * constructed from `knots`. Does not allocate; accepts exactly what
     * check_knots accepts and changes nothing on a refusal.
     */
    virtual Status replace_knots(const MotionKnots& knots) noexcept = 0;
  };

  struct Params;

  /**
   * Optional IModel extension whose parameters can be replaced in place, as Session::rearm and
   * Session::restage do between dwells (DwellUpdate::params). The Session finds it by
   * dynamic_cast. `params` is the model's whole parameter object, as it would be configured
   * under `models:`, normalized against the type's schema as configure normalizes it (defaults
   * filled in). It is borrowed and read only during the call: the model copies what it keeps.
   * Both calls run on a quiescent pipeline, on the caller's thread.
   *
   * The Session calls check_params for every entry first. When every check of the re-arm that
   * comes before it succeeded, it calls replace_params, still in the re-arm's check phase, so
   * that the other components' checks (ICollectionStart::check_collection_start) see the new
   * values; when a later check refuses, it calls replace_params again with the parameters the
   * model had, which restores it. A model therefore accepts its current parameters in both
   * calls.
   */
  class CURF_CONTRACTS_EXPORT IParamUpdate {
   public:
    virtual ~IParamUpdate();
    /**
     * Whether replace_params would accept `params`; changes no state. Refuses, with
     * invalid_argument, what the model's construction refuses, and with not_supported a change
     * the model cannot make in place (a change of anything other than the values it documents
     * as replaceable). May allocate host memory.
     */
    virtual Status check_params(const Params& params) const noexcept = 0;
    /**
     * Replace the parameters: afterwards the model equals one constructed from `params` (and,
     * for state the model takes after construction, such as a loaded table, given the same).
     * A model may hold part of the replacement for the next collection start instead, when
     * it describes the collection rather than the model: a timeline's receive layout (window
     * count, pulse times, base IDs, axis0) keeps answering for the current collection until
     * the start commits the staged one. Does not allocate device memory or run device work;
     * accepts exactly what check_params accepts and changes nothing on a refusal.
     */
    virtual Status replace_params(const Params& params) noexcept = 0;
    /**
     * A value that identifies the parameters the model holds: it differs from an earlier
     * value whenever replace_params has since given the model other parameters than it held
     * then, and may equal it again once they are restored (a count of the replace_params
     * calls that succeeded qualifies, and so does the replaced value itself). A stage that
     * derived something from the model (the receive stage: the descriptions of its effects)
     * compares it with the value it derived at, and derives again only when it differs.
     */
    virtual std::uint64_t params_revision() const noexcept = 0;
  };

  /**
   * Optional marker of a model that follows parameter replacement in another model: a re-arm
   * or restage whose update carries parameter entries (DwellUpdate::params, IParamUpdate) is
   * accepted only when every model of the pipeline implements it; otherwise the Session
   * refuses it with not_supported, naming the first model without it, before any model takes
   * the new parameters. A re-arm without parameter entries does not consult it. It is the
   * models' counterpart of IParamUpdateStage (<curf/simulator/runtime/capacity.hpp>).
   *
   * By implementing it, a model promises that it keeps no value derived from another model's
   * parameters or from the timeline description (a carrier, a range gate, a pulse interval, a
   * waveform's support or bandwidth) across a collection start: it reads such values per
   * block or per query, derives them again in its apply_collection_start, or refuses the
   * changes it cannot follow in its check_collection_start (as land clutter refuses a new
   * carrier, range gate or waveform support). A model declares it by name: nothing inherits
   * it by default, CollectionIndependent included, so a model whose author has not
   * considered parameter replacement refuses it instead of running on stale values. Every
   * shipped model that implements ICollectionStart implements it.
   */
  class CURF_CONTRACTS_EXPORT IParamUpdateModel {
   public:
    virtual ~IParamUpdateModel();
  };

  /** IAntennaPattern::capabilities() bits. */
  enum AntennaCaps : std::uint32_t {
    kAntennaPolarized = 1u << 0,           ///< V may be nonzero
    kAntennaFrequencyDependent = 1u << 1,  ///< the field depends on frequency_hz
    kAntennaSteerable = 1u << 2,           ///< the field depends on beam_cmd_id
  };

  /**
   * Complex far-field voltage pattern of one antenna. The antenna applies its
   * own mounting: directions arrive in the platform body frame.
   */
  class CURF_CONTRACTS_EXPORT IAntennaPattern : public IModel {
   public:
    ~IAntennaPattern() override;
    /** AntennaCaps bits; the pipeline checks them when it is composed. */
    virtual std::uint32_t capabilities() const noexcept = 0;
    /**
     * Field toward each outward unit direction (antenna to scatterer, platform
     * body frame), as components on the body-frame H and V unit vectors of
     * that direction: H = normalize(z x d) (H = +y when d is +-z) and V = d x H.
     * Amplitude sqrt(power gain), phase referenced to the phase center; a
     * scalar pattern writes V = 0. Narrowband: evaluated at each row's carrier
     * frequency. Steering from the beam command is applied inside. Inputs are
     * CUDA tensors on ctx.device; out must not overlap them.
     */
    virtual Status field(const TensorView& directions,    ///< f64 [T, C, 3]; unit, body frame
                         const TensorView& frequency_hz,  ///< f64 [T]; carrier per row
                         const TensorView& beam_cmd_id,   ///< u32 [T]
                         TensorView out,                  ///< c64 [T, C, 2]; H, V
                         const ExecCtx& ctx) const noexcept = 0;
  };

  /**
   * The grid of a table antenna, as IAntennaTable takes it: azimuth_rad (N
   * strictly increasing nodes in [-pi, pi]) and elevation_rad (M strictly
   * increasing nodes in [-pi/2, pi/2]), and the H and V field as M * N
   * [re, im] pairs, row-major [elevation][azimuth], each component in
   * [-1e6, 1e6]. The spans are borrowed and read only during the call that
   * receives them.
   */
  struct AntennaTableGrid {
    std::span<const double> azimuth_rad;
    std::span<const double> elevation_rad;
    std::span<const std::array<double, 2>> field_h;
    std::span<const std::array<double, 2>> field_v;
  };

  /**
   * Optional IAntennaPattern extension of a table antenna that is configured
   * with its node counts only (curf.simulation.antenna.table with
   * azimuth_count and elevation_count) and takes its grid as arrays, so a large
   * measured pattern does not pass through the parameter tree. The Composition
   * and the Session find it by dynamic_cast (load_antenna_table).
   */
  class CURF_CONTRACTS_EXPORT IAntennaTable {
   public:
    virtual ~IAntennaTable();
    /**
     * Take the grid: afterwards the model equals one constructed with the same
     * grid inline. Allowed once or more before prepare, on the caller's
     * thread; each call replaces the grid. Refuses, with invalid_argument, a
     * model that was not configured with node counts, a prepared model, node
     * counts that differ from the configured ones and every value an inline
     * grid refuses; a refusal changes nothing.
     */
    virtual Status load_table(const AntennaTableGrid& grid) noexcept = 0;
  };

  /**
   * Receive-array layout, transmit antenna positions and channel weights in
   * the platform body frame; radio adapters combine it with the shared
   * platform pose. Methods fill caller storage.
   */
  class CURF_CONTRACTS_EXPORT IArrayGeometry : public IModel {
   public:
    ~IArrayGeometry() override;
    /** Number of array elements E. */
    virtual std::int32_t elements() const noexcept = 0;
    /** Fill body-frame element positions and receive-pattern IDs. */
    virtual Status element_layout(TensorView pos_body,   ///< f64 [E, 3]; m, body frame
                                  TensorView pattern_id  // u32 [E]
    ) const noexcept = 0;
    /** Number of transmit antennas A, at least 1. */
    virtual std::int32_t transmit_antennas() const noexcept = 0;
    /**
     * Fill the body-frame transmit antenna positions. One antenna transmits
     * at a time; TransmitSlice::tx_config_id of a transmission is its row.
     */
    virtual Status transmit_layout(TensorView pos_body  // f64 [A, 3]; m, body frame
    ) const noexcept = 0;
    /** Fill complex voltage weights that form channels and subarrays for one beam. */
    virtual Status channel_weights(std::uint32_t beam_cmd_id,
                                   TensorView weights  // c64 [Ch, E]
    ) const noexcept = 0;
  };

  /** Coarse waveform category reported by IWaveform::describe(). */
  enum class WaveformKind : std::uint8_t { pulsed, fmcw_chirp, continuous };
  /** Baseband phase continuity between pulses, separate from the oscillator. */
  enum class WaveformPhasePolicy : std::uint8_t { reset, continuous };

  /** Baseband duration, bandwidth and phase convention; carrier phase is separate. */
  struct WaveformInfo {
    WaveformKind kind;                 ///< coarse category: pulsed, FMCW chirp or continuous
    WaveformPhasePolicy phase_policy;  ///< whether baseband phase resets at each pulse
    double duration_s;
    double bandwidth_hz;
    double chirp_slope_hz_per_s;  ///< LFM and FMCW; 0 otherwise
  };

  /** The law of a WaveformForm. Synthesis evaluates every family except
   * `sampled` exactly; `sampled` is interpolated from its table. */
  enum class WaveformFamily : std::uint8_t {
    lfm,
    gaussian,
    rectangular,
    ideal_fd,
    phase_code,
    stepped_fm,
    sampled,
    fmcw
  };

  /**
   * How synthesis evaluates one waveform ID: a common header plus the one
   * variant that `family` names (the others are ignored).
   *
   * Times are seconds on the transmit-local baseband clock. The pulse is zero
   * outside [sample_origin_s, support_end_s); a gaussian also includes
   * support_end_s. energy_s is the integral of |s(t)|^2 in seconds and
   * bandwidth_hz the nominal bandwidth. Every scalar is valid before prepare.
   * Device pointers are CUDA memory owned by the model: null before prepare,
   * then fixed until the model is destroyed.
   */
  struct WaveformForm {
    WaveformFamily family;
    double sample_origin_s, support_end_s, energy_s, bandwidth_hz;

    /**
     * exp(i 2 pi (0.5 slope t^2 - 0.5 bandwidth t)) on [0, duration); the
     * signed bandwidth keeps the sweep direction.
     */
    struct Lfm {
      double duration_s, bandwidth_hz, slope_hz_per_s;
    } lfm;
    /** exp(-0.5 (t / sigma)^2) for |t| <= support_sigma * sigma. */
    struct Gaussian {
      double sigma_s, support_sigma;
    } gaussian;
    /** 1 on [sample_origin_s, sample_origin_s + duration_s). */
    struct Rectangular {
      double duration_s;
    } rectangular;
    /**
     * Chip j is chips[j] on [edges_s[j], edges_s[j+1]); count + 1 edges,
     * strictly increasing.
     */
    struct PhaseCode {
      std::int32_t count;
      double chip_duration_s;  ///< length of every chip
      const c128* chips;       ///< device, [count]
      const double* edges_s;   ///< device, [count + 1]
    } phase_code;
    /**
     * Step j is exp(i 2 pi f_j (t - edges_s[j])) on [edges_s[j], edges_s[j+1]).
     * On the authoring grid (sample_rate_hz) step j covers samples
     * [j, j + 1) * samples_per_step of total_samples.
     */
    struct SteppedFm {
      /// @{
      /** Steps, authoring samples per step, and total_samples = step_count * samples_per_step. */
      std::int64_t step_count, samples_per_step, total_samples;
      /// @}
      double sample_rate_hz;
      const double* frequencies_hz;  ///< device, [step_count]; f_j
      const double* edges_s;         ///< device, [step_count + 1]
    } stepped_fm;
    /**
     * Sample m is s(origin_s + m / rate_hz), m in [0, count). Synthesis
     * interpolates it (cubic); choose rate_hz well above the bandwidth.
     */
    struct Sampled {
      double rate_hz, origin_s;
      std::int64_t count;
      const c64* samples;  ///< device, [count]
    } sampled;
    /**
     * One FMCW ramp on [0, support_end_s): the local baseband phase in cycles,
     * anchor_fraction + initial_frequency_hz t + slope_hz_per_s t^2 / 2,
     * excluding the RF carrier. With final_up_bridge the frequency instead
     * runs linearly from its value at bridge_start_s with
     * bridge_slope_hz_per_s, keeping phase and frequency continuous (the up
     * ramp of a sampled triangle). author_sample_rate_hz is the triangle's
     * authoring grid, 0 for an analytic sweep. Dechirped synthesis evaluates
     * it exactly (fmcw_phase.cuh) and gates each ramp to its support.
     */
    struct Fmcw {
      double initial_frequency_hz, slope_hz_per_s, anchor_fraction;
      bool final_up_bridge;
      double bridge_start_s, bridge_slope_hz_per_s;
      double author_sample_rate_hz;
    } fmcw;
  };

  /**
   * Baseband waveforms evaluated into caller-owned tensors. Samples, spectra
   * and phase are separate optional operations; a pulsed waveform need not
   * support the FMCW phase API. Time origin, support and normalization follow
   * the selected model.
   */
  class CURF_CONTRACTS_EXPORT IWaveform : public IModel {
   public:
    ~IWaveform() override;
    /** Number of waveform IDs this instance exposes. */
    virtual std::int32_t count() const noexcept = 0;
    /** Kind, phase policy, duration and bandwidth of one waveform ID. */
    virtual WaveformInfo describe(std::uint32_t id) const noexcept = 0;
    /** The form synthesis evaluates for one ID; a host call, valid from construction. */
    virtual Status form(std::uint32_t id, WaveformForm& out) const noexcept = 0;
    /**
     * Complex baseband samples at rate fs_hz. This interface imposes no
     * unit-power normalization.
     */
    virtual Status samples(std::uint32_t id,
                           double fs_hz,
                           TensorView out,  ///< c64 [N]
                           const ExecCtx& ctx) const noexcept = 0;
    /** Spectrum W(f) at baseband frequencies, for frequency-domain synthesis and FdToFastTime. */
    virtual Status spectrum(std::uint32_t id,
                            const TensorView& frequency_hz,  ///< f64 [K]
                            TensorView out,                  ///< c64 [K]
                            const ExecCtx& ctx) const noexcept = 0;
    /** Instantaneous phase φ(t) in cycles, for FMCW dechirp with chirp nonlinearity. */
    virtual Status phase(std::uint32_t id,
                         const TensorView& t_s,  ///< f64 [N]
                         TensorView out_cycles,  ///< f64 [N]
                         const ExecCtx& ctx) const noexcept = 0;

    /**
     * Whether replace_chips would accept these chips for this ID, with no
     * state change (a re-arm's check phase). The default refuses.
     */
    virtual Status check_chips([[maybe_unused]] std::uint32_t id,
                               [[maybe_unused]] std::span<const c128> chips) const noexcept {
      return {StatusCode::not_supported, "waveform does not support chip replacement"};
    }

    /**
     * Replace the chip values of a phase-coded ID with these host chips,
     * borrowed for this call only. Only the values change: the form's family,
     * count, timing, support and energy_s stay as they are (as configured, or
     * as replaced parameters set them, IParamUpdate), and its device pointers
     * stay fixed. Session::rearm calls it in its apply phase on a
     * quiescent pipeline, before every component's collection-start apply;
     * the new chips are on the device when it returns. The default refuses.
     */
    virtual Status replace_chips([[maybe_unused]] std::uint32_t id,
                                 [[maybe_unused]] std::span<const c128> chips) noexcept {
      return {StatusCode::not_supported, "waveform does not support chip replacement"};
    }
  };

  /**
   * Environment field bits for IEnvironmentModel::fields() and sample(); each
   * field contributes k output columns.
   */
  enum EnvField : std::uint32_t {
    kEnvElevation = 1u << 0,  ///< k = 1: surface height, m
    kEnvSlope = 1u << 1,      ///< k = 2: dz/dx, dz/dy
    kEnvOrbitalVelocity = 1u << 2,
    kEnvWetness = 1u << 3,       ///< k = 1; land models: volumetric soil moisture, m^3/m^3
    kEnvWindVelocity = 1u << 4,  ///< k = 2: U10 vector, m/s
    kEnvRainRate = 1u << 5,
    kEnvDisplacement = 1u << 6,        ///< k = 2: horizontal Lagrangian displacement, m
    kEnvJacobian = 1u << 7,            ///< k = 1: area stretching of the surface map
    kEnvVelocityDivergence = 1u << 8,  ///< k = 1: label-space tr(du/da), 1/s
    /** k = 1: land-cover class id as a float holding an exact integer. */
    kEnvLandCover = 1u << 9,
    /**
     * k = 4: canopy top and canopy base, m above ground (0 where there is no canopy);
     * crown density, 0..1, the fraction of the cell under crown; vegetation template id
     * as a float holding an exact integer, -1 where there is none.
     */
    kEnvCanopy = 1u << 10,
    /** k = 2: soil rms height, m; soil correlation length, m. */
    kEnvSoilRoughness = 1u << 11,
    /** k = 1: crop row direction, rad from +x toward +y; NaN where there are no rows. */
    kEnvRowDirection = 1u << 12,
    kEnvFilmElasticity = 1u << 13,  ///< k = 1: surface film dilational modulus |E|, N/m
    kEnvBubbleFraction = 1u << 14,  ///< k = 1: near-surface bubble void fraction, [0, beta_max]
    kEnvFoamCoverage = 1u << 15,    ///< k = 1: foam coverage fraction, [0, 1]
    /**
     * k = 2: dz/dx, dz/dy of the ambient wind sea alone, without waves a layer adds (vessel
     * Kelvin waves). A plain sea does not provide it, since its kEnvSlope is already ambient.
     */
    kEnvAmbientSlope = 1u << 16,
  };

  /** Largest sample() call a consumer will make, declared once before sampling. */
  struct EnvSampleCapacity {
    std::int64_t max_points = 0;
    std::int32_t max_times = 0;
    std::uint32_t fields = 0;  ///< EnvField bits
    /// @{
    /**
     * Scene-frame horizontal box (x, y) holding every point the caller will sample, m. The
     * default, the whole plane, means unknown.
     */
    double region_min_m[2] = {-std::numeric_limits<double>::infinity(),
                              -std::numeric_limits<double>::infinity()};
    double region_max_m[2] = {std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::infinity()};
    /// @}
    /// @{
    /**
     * How far before and after the times it simulates the caller will sample, s: the reach of
     * a time stencil, or of a time the caller reads that is not a pulse time (a breaker slot's
     * start, say). Finite and >= 0; the default, 0, samples only at the simulated times. A
     * model that answers at any time ignores it; one that answers in a bounded window (a
     * vessel wake, over its run span) widens that window by it.
     */
    double time_before_s = 0.0;
    double time_after_s = 0.0;
    /// @}
  };

  /** Per-call options of IEnvironmentModel::sample(). */
  struct EnvSampleOptions {
    /** Band limit: only wave components with |k| < k_max contribute. */
    double k_max_rad_m = std::numeric_limits<double>::infinity();
  };

  /**
   * Wavenumber band k_lo <= |k| < k_hi of an environment's wave spectrum. Both
   * edges must be finite: slope moments diverge over an unbounded band.
   */
  struct SpectralBand {
    double k_lo_rad_m = 0.0;
    double k_hi_rad_m = 0.0;
  };

  /**
   * An environment sampled at scene points: a sea surface, or a land surface
   * whose layers give elevation, slope, soil moisture (kEnvWetness), land
   * cover, canopy, soil roughness and crop rows. A layer that adds waves to a
   * sea also gives its base sea's slope as kEnvAmbientSlope. A static land
   * model validates the epoch and times but returns the same values at every
   * time, and a model without a wave spectrum returns not_supported from
   * spectral_moments(). sample() runs on the device only: after
   * reserve_samples() it never allocates, copies to or from the host, or
   * synchronizes, so it can be captured in a CUDA graph. Inputs the host
   * cannot see (a NaN time, a time_index >= M, a nonfinite anchor, or a point
   * outside the area a model covers) give an all-NaN row for that point and
   * leave the other rows unchanged.
   */
  class CURF_CONTRACTS_EXPORT IEnvironmentModel : public IModel {
   public:
    ~IEnvironmentModel() override;
    /** EnvField bits this model provides. */
    virtual std::uint32_t fields() const noexcept = 0;
    /** Called after prepare and before any sample(); allocates what sample needs. */
    virtual Status reserve_samples(const EnvSampleCapacity& capacity,
                                   const ExecCtx& ctx) noexcept = 0;
    /**
     * Columns of out hold the requested fields in ascending bit order, each
     * with its own k.
     */
    virtual Status sample(std::uint32_t fields,  ///< EnvField bits
                          Epoch epoch,
                          const TensorView& points,      ///< f32 [N, 3], device; relative to anchor
                          const TensorView& anchor,      ///< f64 [3], device
                          const TensorView& times,       ///< f64 [M], device; s since epoch
                          const TensorView& time_index,  ///< u32 [N], device; each < M
                          const EnvSampleOptions& options,
                          TensorView out,  ///< f32 [N, K], device
                          const ExecCtx& ctx) const noexcept = 0;
    /**
     * One field (a single EnvField bit) on a GridSpec lattice at epoch + t_s,
     * into CUDA f32 [ny, nx, k] on ctx.device. Implementations return
     * invalid_argument for a multi-bit or unprovided field, an empty or
     * nonfinite grid, a mismatched `out` or a nonfinite time.
     */
    virtual Status grid(EnvField field,
                        const GridSpec& grid_spec,
                        Epoch epoch,
                        double t_s,
                        TensorView out,  ///< f32 [ny, nx, k]
                        const ExecCtx& ctx) const noexcept = 0;
    /**
     * Moments of the expected (not realized) directional spectrum within the
     * band, computed on the device into out, f64 [6]: slope variance along and
     * across the wind; horizontal orbital velocity variance along and across
     * the wind; vertical orbital velocity variance; elevation variance.
     */
    virtual Status spectral_moments(const SpectralBand& band,
                                    TensorView out,  ///< f64 [6], device
                                    const ExecCtx& ctx) const noexcept = 0;
  };

  /**
   * One linear deep-water wave of a sea: its elevation is Re(c exp(i(k.x - omega t)))
   * at scene point x and t seconds after the sea's wave epoch.
   */
  struct WaveComponent {
    double k_rad_m[2];   ///< wave vector in the scene frame; the wave travels along it
    double omega_rad_s;  ///< angular frequency in the scene frame, > 0
    c128 amplitude_m;    ///< complex amplitude c at the wave epoch
  };

  /**
   * Optional interface of an IEnvironmentModel that can list the linear waves it is
   * made of, for models that need the sea's phases rather than samples (seakeeping
   * RAOs and Smith factors). Consumers find it with dynamic_cast on the bound model.
   * Host calls, valid from construction; the list and its order are fixed for the
   * model's lifetime, so a consumer may call once at its own prepare.
   */
  class CURF_CONTRACTS_EXPORT IWaveComponents {
   public:
    virtual ~IWaveComponents();
    /** The GPS time t = 0 of the phases. */
    virtual Epoch wave_epoch() const noexcept = 0;
    /**
     * The components with band.k_lo_rad_m <= |k| < band.k_hi_rad_m (k_hi may be
     * +infinity) into out[0, count), and their number into count. A null out with
     * capacity 0 only sets count; a capacity below count otherwise returns work_limit
     * with out unchanged. invalid_argument for a NaN or infinite k_lo, k_lo < 0,
     * k_hi < k_lo, a negative capacity, or a null out with a nonzero capacity.
     */
    virtual Status wave_components(const SpectralBand& band,
                                   WaveComponent* out,
                                   std::int64_t capacity,
                                   std::int64_t& count) const noexcept = 0;
  };

  /**
   * Optional interface of an IKinematics whose pose is that of one body point, such
   * as a seakeeping model that rotates the hull about its center of gravity. A model
   * that places geometry on such kinematics must use this point as its rotation
   * center and refuses a different one.
   */
  class CURF_CONTRACTS_EXPORT IRotationCenter {
   public:
    virtual ~IRotationCenter();
    /**
     * The body point the pose describes, m, in mesh coordinates: the coordinates of a
     * mesh's body.rotation_center_m, which must equal it.
     */
    virtual std::array<double, 3> rotation_center_m() const noexcept = 0;
  };

  /**
   * Optional interface of an IKinematics that adds motion to a bound base track, such as
   * curf.simulation.platform.seakeeping. Consumers find it with dynamic_cast.
   */
  class CURF_CONTRACTS_EXPORT IBaseKinematics {
   public:
    virtual ~IBaseKinematics();
    /** The bound base kinematics; null before bind. */
    virtual const IKinematics* base_kinematics() const noexcept = 0;
  };

  /**
   * Optional interface of a model driven by an environment, such as a seakeeping model
   * that moves a hull on its sea. A consumer that binds an environment too finds it with
   * dynamic_cast and refuses a different one.
   */
  class CURF_CONTRACTS_EXPORT IEnvironmentSource {
   public:
    virtual ~IEnvironmentSource();
    /** The bound environment model; null before bind. */
    virtual const IEnvironmentModel* environment() const noexcept = 0;
  };

  /**
   * Optional interface of an IEnvironmentModel whose water moves with a uniform, constant
   * surface current, such as curf.ocean_surface.sea. Consumers find it with dynamic_cast.
   * Host call, valid from construction.
   */
  class CURF_CONTRACTS_EXPORT ISeaCurrent {
   public:
    virtual ~ISeaCurrent();  ///< defined in the contracts library
    /** The current (x, y) in the scene frame, m/s, into out_mps[0] and out_mps[1]. */
    virtual void surface_current_mps(double* out_mps) const noexcept = 0;
  };

  /**
   * Optional interface of an IEnvironmentModel that wraps a base environment and adds to it,
   * such as curf.wake.vessels. Consumers find it with dynamic_cast.
   */
  class CURF_CONTRACTS_EXPORT IEnvironmentLayer {
   public:
    virtual ~IEnvironmentLayer();
    /** The bound base environment; null before bind. */
    virtual const IEnvironmentModel* base_environment() const noexcept = 0;
  };

  /** The most layers root_environment() follows; a longer chain (or a cycle) has no root. */
  inline constexpr int kMaxEnvironmentLayers = 64;

  /**
   * The root of a chain of layers: follows base_environment() until a model that is not an
   * IEnvironmentLayer or whose base is null. Null for null, and null when the chain holds more
   * than kMaxEnvironmentLayers layers with a base, so a cyclic chain cannot hang the call. Two
   * models describe one sea when their roots are the same nonnull model.
   */
  inline const IEnvironmentModel* root_environment(const IEnvironmentModel* model) noexcept {
    for (int layers = 0; layers <= kMaxEnvironmentLayers; ++layers) {
      const auto* layer = dynamic_cast<const IEnvironmentLayer*>(model);
      if (layer == nullptr || layer->base_environment() == nullptr) return model;
      if (layers == kMaxEnvironmentLayers) break;
      model = layer->base_environment();
    }
    return nullptr;
  }

  /** A rigid placement in the scene: x_scene = rotation x_mesh + origin_m. */
  struct RigidPose {
    double rotation[3][3];
    double origin_m[3];
  };

  /**
   * Optional interface of a model that places one rigid triangle mesh in the scene, such as
   * curf.complex_scene.mesh with a mesh source, for consumers in other plug-ins that trace
   * it (sea clutter's hulls). Consumers find it with dynamic_cast on the bound model. The
   * geometry is host memory, fixed from construction for the model's lifetime.
   */
  class CURF_CONTRACTS_EXPORT IRigidMesh {
   public:
    virtual ~IRigidMesh();
    /** Vertices in the mesh frame, m: mesh_vertex_count() rows of x, y, z. */
    virtual std::int64_t mesh_vertex_count() const noexcept = 0;
    /** Vertex rows x, y, z, m; owned by the model. */
    virtual const double* mesh_vertices_m() const noexcept = 0;
    /** Triangles: mesh_triangle_count() rows of three vertex indices. */
    virtual std::int64_t mesh_triangle_count() const noexcept = 0;
    /** Triangle rows of three vertex indices; owned by the model. */
    virtual const std::uint32_t* mesh_triangles() const noexcept = 0;
    /** Edges used by exactly one triangle; 0 for a closed mesh (non-manifold edges allowed). */
    virtual std::int64_t mesh_open_edge_count() const noexcept = 0;
    /** The model's user-facing mesh id, for messages. */
    virtual std::int64_t mesh_label() const noexcept = 0;
    /** The kinematics the mesh moves with; null before bind. */
    virtual const IKinematics* mesh_kinematics() const noexcept = 0;
    /**
     * The mesh's placement at `count` times (seconds after epoch), host, after prepare:
     * the kinematics pose composed with the model's body transform.
     */
    virtual Status mesh_poses(Epoch epoch,
                              const double* times_s,
                              std::int64_t count,
                              RigidPose* out) const noexcept = 0;
  };

  /**
   * Optional interface of an IEnvironmentModel whose surface reflects as a material that varies
   * over the surface (a land surface: soil, asphalt, fresh water). A consumer that traces the
   * surface (curf.complex_scene.scene_sbr) finds it with dynamic_cast on the bound model;
   * without it, the consumer uses its own default material. Device only, after prepare: after
   * reserve_reflectivity(), reflectivity() never allocates, copies to or from the host, or
   * synchronizes.
   */
  class CURF_CONTRACTS_EXPORT ISurfaceReflectivity {
   public:
    virtual ~ISurfaceReflectivity();

    /** The largest reflectivity() call. After prepare, before the first call; may grow. */
    virtual Status reserve_reflectivity(std::int64_t max_points, const ExecCtx& ctx) noexcept = 0;

    /**
     * The surface material at N scene points for a wave of frequency_hz:
     *   out f64 [N, 3] = (Re eps, Im eps, sigma_h_m) per point.
     * eps = eps' - j eps'' is the relative permittivity in the exp(+j omega t) convention, so a
     * passive medium has Im eps = -eps'' <= 0 (the convention of PoSurface and of
     * sea_water_permittivity). sigma_h_m >= 0 is the rms height of the roughness the consumer's
     * mesh does not resolve (m); the consumer applies its own coherent-reduction law to it.
     * points f32 [N, 3] are relative to anchor f64 [3], as in IEnvironmentModel::sample (a land
     * model ignores z). A point outside the model's area, or a nonfinite point or anchor, gives
     * an all-NaN row and leaves the other rows unchanged. invalid_argument for a nonfinite or
     * nonpositive frequency_hz, a bad tensor (dtype, rank, shape, device) or a call before
     * reserve_reflectivity; work_limit for N above the reserved capacity. A rejected call writes
     * nothing. N = 0 does nothing.
     */
    virtual Status reflectivity(double frequency_hz,
                                const TensorView& points,  ///< f32 [N, 3], device
                                const TensorView& anchor,  ///< f64 [3], device
                                TensorView out,            ///< f64 [N, 3], device
                                const ExecCtx& ctx) const noexcept = 0;

    /**
     * The lattice spacing (m) the model suggests for a consumer's surface patches, such as a
     * land model's layer cell; 0 for none. A consumer's own setting overrides it.
     */
    virtual double preferred_spacing_m() const noexcept { return 0.0; }
  };

  /**
   * Physical state of one point at the query time, in scene Cartesian axes:
   * position m, velocity m/s. effective_rcs_sqm is the nominal RCS in a scene
   * snapshot. The dimensionless complex coefficient [real, imaginary]
   * multiplies the return amplitude in addition to sqrt(RCS).
   */
  struct PointState {
    std::array<double, 3> position_m{}, velocity_m_per_s{};
    double effective_rcs_sqm = 0;
    std::array<double, 2> coefficient{1, 0};
  };

  /**
   * A point state with its physical identity and RCS fluctuation model.
   * target_id is stable across queries and selects the random draws.
   * fluctuation_model 0 is fixed RCS and 1 through 4 are Swerling models.
   */
  struct PointTarget {
    PointState state{};
    std::uint64_t target_id = 0;
    std::uint32_t fluctuation_model = 0;
  };

  /**
   * A target list for point scattering: point states at any time, independent
   * of waveform and processing mode. Prepare it before querying it. A point
   * mechanism binds it, takes a host snapshot once per block for the target
   * identities and static fields, and evaluates the states at every source
   * time on the device with evaluate(). Replacement must be serialized with all
   * readers, after blocks that use the old state retire; this interface
   * provides no locking. Snapshot and evaluate calls must be serialized too: a
   * scene may evaluate bound kinematics into scratch it owns.
   */
  class CURF_CONTRACTS_EXPORT IPointScene : public IModel {
   public:
    ~IPointScene() override;

    /** Maximum snapshot count, used to size caller storage. */
    virtual std::int64_t target_capacity() const noexcept = 0;

    /**
     * Copy targets at epoch (GPS ns) plus the finite time_offset_s into
     * `output`. On success, count is the number of valid records; later
     * entries are unchanged and an empty scene gives count zero. Membership
     * and order stay fixed while the time changes within a block. Returns
     * work_limit when `output` is too small and invalid_argument for an
     * invalid time.
     */
    virtual Status snapshot(Epoch epoch,
                            double time_offset_s,
                            std::span<PointTarget> output,
                            std::size_t& count) const noexcept = 0;

    /** Copy the scene at epoch with no additional time offset. */
    Status snapshot(Epoch epoch, std::span<PointTarget> output, std::size_t& count) const noexcept {
      return snapshot(epoch, 0, output, count);
    }

    /**
     * Device bytes evaluate() needs in ctx.workspace for `times` query times and
     * `count` targets.
     */
    virtual std::size_t evaluate_workspace_bytes(std::size_t times,
                                                 std::size_t count) const noexcept = 0;

    /**
     * The first `count` targets of snapshot(epoch, ...), in its order, at each
     * of the host times t_s (s after epoch, finite), on the device: `state` is
     * f64 [t_s.size(), count, 6] in CUDA memory, row t * count + i holding the
     * position m and then the velocity m/s, each equal to the matching
     * snapshot(epoch, t_s[t]) state. ctx.workspace (CUDA, at least
     * evaluate_workspace_bytes) is scratch for this call. The work is queued on
     * ctx.stream with no host wait; the host inputs may be reused on return. A
     * state that is not finite is written as computed, so the caller checks.
     */
    virtual Status evaluate(Epoch epoch,
                            std::span<const double> t_s,
                            std::size_t count,
                            TensorView state,
                            const ExecCtx& ctx) const noexcept = 0;

    /**
     * Replace the dynamic points with copies anchored at `epoch`. The input
     * is borrowed for this call only; the default refuses mutation.
     */
    virtual Status replace_targets([[maybe_unused]] Epoch epoch,
                                   [[maybe_unused]] std::span<const PointTarget> targets) noexcept {
      return {StatusCode::not_supported, "point scene is not mutable"};
    }

    /**
     * Whether replace_targets would accept these points, with no state change
     * (a re-arm's check phase). The default refuses mutation.
     */
    virtual Status check_targets(
        [[maybe_unused]] Epoch epoch,
        [[maybe_unused]] std::span<const PointTarget> targets) const noexcept {
      return {StatusCode::not_supported, "point scene is not mutable"};
    }
  };

  /**
   * Knots of a trajectory point scene, as ITrajectoryScene takes them: one grid of N knots
   * shared by every target, at times_s (seconds after `epoch`, strictly increasing), and
   * for M targets positions_m [M, N, 3] in scene meters with optional velocities_m_s
   * [M, N, 3] in meters per second (target-major, then knot, then axis; row-major and
   * dense). Empty velocities derive each knot's velocity from its neighbors' positions, as
   * curf.simulation.platform.sampled does. The spans are borrowed and read only during
   * the call that receives them.
   */
  struct TrajectoryKnots {
    Epoch epoch{};
    std::span<const double> times_s;
    std::span<const double> positions_m;
    // Optional, so initialized: aggregate initializers that omit it do not warn.
    std::span<const double> velocities_m_s{};  // NOLINT(readability-redundant-member-init)
  };

  /**
   * Optional IPointScene extension whose targets follow knot trajectories that can be
   * replaced in place, as Session::rearm does between dwells (DwellTargets::trajectory).
   * The Session finds it by dynamic_cast and runs two phases: check_trajectories, which
   * must not change any state, and only when every check of the re-arm succeeds,
   * replace_trajectories. Both run on a quiescent pipeline, on the caller's thread, with
   * the Session's device current.
   */
  class CURF_CONTRACTS_EXPORT ITrajectoryScene {
   public:
    virtual ~ITrajectoryScene();
    /**
     * Whether replace_trajectories would accept `targets` (their identity, RCS,
     * coefficient and fluctuation; the position and velocity fields are ignored) moving on
     * `knots`, with targets[i] on the knots of row i; changes no state. Refuses, with
     * invalid_argument, what the model's construction refuses and a scene configured
     * without trajectories, and with work_limit more targets or knots than it reserved.
     */
    virtual Status check_trajectories(std::span<const PointTarget> targets,
                                      const TrajectoryKnots& knots) const noexcept = 0;
    /**
     * Replace the targets and their knots: afterwards every snapshot and evaluate equals
     * that of a scene constructed with them. Does not allocate; device tables are updated
     * before the call returns. Accepts exactly what check_trajectories accepts and changes
     * nothing on a refusal.
     */
    virtual Status replace_trajectories(std::span<const PointTarget> targets,
                                        const TrajectoryKnots& knots) noexcept = 0;
  };

  /**
   * Values that select one target's RCS realization and the geometry it is
   * seen in. target_id is a stable physical ID, never a block-local index.
   * coherence_id is the collection that shares one draw for slow (Swerling
   * 1/3) fluctuation and is nonzero for those models. transmission_id is
   * nonnegative and selects the draw for fast (Swerling 2/4) fluctuation,
   * including old echoes. fluctuation_model is 0..4. nominal_rcs_sqm is finite
   * and nonnegative, in square meters (the monostatic RCS).
   *
   * Geometry: tx_look and rx_look are unit vectors in scene axes from the
   * target toward the transmit and the receive phase reference at the echo's
   * source transmission, and wavelength_m is that transmission's carrier
   * wavelength. A monostatic echo has tx_look == rx_look. The bistatic angle
   * is the angle between the two looks. A model may ignore the geometry.
   */
  struct RcsQuery {
    std::uint64_t target_id = 0;
    std::uint64_t coherence_id = 0;
    std::int64_t transmission_id = 0;
    std::uint32_t fluctuation_model = 0;
    double nominal_rcs_sqm = 0;
    std::array<double, 3> tx_look{}, rx_look{};
    double wavelength_m = 0;
  };

  /**
   * The geometry of sample_device's (transmission, target) grid, in CUDA
   * memory: tx_look and rx_look f64 [T, N, 3] (row t * N + i for
   * transmissions[t] and targets[i], RcsQuery's look semantics) and
   * wavelength_m f64 [T].
   */
  struct RcsGeometry {
    TensorView tx_look, rx_look, wavelength_m;
  };

  /**
   * RCS model: realized RCS for point-target queries, including fluctuation
   * and any dependence on the transmit and receive looks. Draws depend only
   * on each query, not on radar mode or block splits, so a mechanism may
   * batch queries freely. The host sample is the reference for
   * sample_device; calls after prepare do not allocate.
   *
   * Version 1.2 gives every query its geometry (RcsQuery tx_look, rx_look and
   * wavelength_m; RcsGeometry on the device).
   */
  class CURF_CONTRACTS_EXPORT IRcsModel : public IModel {
   public:
    ~IRcsModel() override;
    /**
     * Fill rcs_sqm[i] (m^2) for queries[i]; the spans have equal length. On
     * failure the contents of rcs_sqm are unspecified.
     */
    virtual Status sample(std::span<const RcsQuery> queries,
                          std::span<double> rcs_sqm) const noexcept = 0;

    /**
     * Device bytes sample_device() needs in ctx.workspace for `targets`
     * targets and `times` transmissions.
     */
    virtual std::size_t sample_workspace_bytes(std::size_t targets,
                                               std::size_t times) const noexcept = 0;

    /**
     * Device draws: rcs_sqm is f64 [transmissions.size(), targets.size()] in
     * CUDA memory, row t * targets.size() + i holding the host sample() of
     * targets[i] with transmission_id transmissions[t] and the looks and
     * wavelength of `geometry` at that row (each query's own transmission_id,
     * looks and wavelength are ignored). The queries and transmission IDs are
     * validated on the host before any work is queued; the device geometry is
     * not read back. Device math may round differently from the host's (for
     * example a logarithm by one ulp). A realized RCS that is not finite is
     * written as computed, so the caller checks. ctx.workspace (CUDA, at least
     * sample_workspace_bytes) is scratch; the work is queued on ctx.stream with
     * no host wait.
     */
    virtual Status sample_device(std::span<const RcsQuery> targets,
                                 std::span<const std::int64_t> transmissions,
                                 const RcsGeometry& geometry,
                                 TensorView rcs_sqm,
                                 const ExecCtx& ctx) const noexcept = 0;
  };

  /**
   * Window for collection-wide work (e.g. SBR discovery). collection_id is the
   * timeline's collection identity; slow RCS fluctuation shares one draw per
   * collection. collection_start is the GPS time of the collection's first
   * receive window; zero when not given.
   */
  struct CollectionLookahead {
    Epoch t0, t1;
    const TransmitSlice* transmissions;  ///< transmissions in the window; null when not given
    std::uint64_t collection_id;
    Epoch collection_start{};  ///< GPS time of the first receive window; zero when not given
  };

  /**
   * Carrier storage a mechanism fills per block: up to `sub_batches`
   * reservations (sub_batch 0 .. sub_batches - 1), each with at most
   * `carriers` carriers per source transmission.
   */
  struct MechanismCapacity {
    std::int64_t carriers = 0;
    std::int32_t sub_batches = 1;
    /**
     * Bits (1u << AmpForm) of the source forms the mechanism may submit:
     * scalar_identity and/or diagonal.
     */
    std::uint32_t amp_forms = 1u << static_cast<std::uint32_t>(AmpForm::scalar_identity);
  };

  /** Writable carrier arrays borrowed under exactly one sink lease token. */
  struct CarrierReservation {
    std::uint64_t token;
    CarrierArrays arrays;
  };

  /**
   * Exchanges prepared carrier tiles without transferring raw allocations.
   * For each sub-batch: reserve, fill on ctx.stream, then submit or cancel the
   * token exactly once (in any order across tokens). The ScatteringStage's sink
   * projects each submitted sub-batch onto the polarization channels before
   * SignalSynthesis sees it, so mechanisms never handle channels.
   */
  class CURF_CONTRACTS_EXPORT ICarrierSink {
   public:
    virtual ~ICarrierSink();
    /**
     * reserve acquires an owner reference for `spectra` and enqueues any waits
     * for storage reuse and cache readiness on ctx.stream; no host wait is
     * needed. The reserved store is the only source of CarrierBatch::spectra
     * for that token. A failed reserve transfers no token or reference. If a
     * later callback fails after work may be queued, the sink keeps an internal
     * reference until it can drain safely, or quarantines the storage.
     */
    virtual Status reserve(const CarrierBatchHeader& header,
                           const SpectralCurveBinding& spectra,
                           CarrierReservation* out,
                           const ExecCtx& ctx) noexcept = 0;
    /**
     * Record readiness on ctx.stream and hand the lease to the sink, which
     * keeps the arrays and spectral binding until all downstream leases and GPU
     * uses complete.
     */
    virtual Status submit(const CarrierBatchHeader& header,
                          std::uint64_t token,
                          const ExecCtx& ctx) noexcept = 0;
    /** Return an unused token; queued uses are covered by ctx.stream. */
    virtual Status cancel(std::uint64_t token, const ExecCtx& ctx) noexcept = 0;
  };

  /**
   * IScatteringMechanism capabilities (ModelInfo::capabilities). A mechanism
   * with kMechanismProvidesTruth implements truth() and provides it for every
   * block; the scatter stage sizes truth storage only for such mechanisms and
   * calls truth() only on them. Interface version 1.1 introduced the bit and
   * MechanismCapacity::amp_forms; the scatter stage requires 1.1, so a 1.0
   * mechanism, which could implement truth() without declaring it, is refused
   * at composition.
   */
  enum ScatteringMechanismCaps : std::uint32_t {
    kMechanismProvidesTruth = 1u << 0,
    kMechanismProvidesPathCorrection = 1u << 1,  ///< stepped-FD carrier path correction
  };

  /**
   * A scene generator: turns one block's pulse geometry into source-form
   * carriers (position, velocity, complex scattering amplitude in sqrt(m^2))
   * submitted through a sink. The scatter stage binds an ordered list of
   * mechanisms (for example point targets, land clutter, a ship and the sea),
   * evaluates each in that order into its own sub-batches of one sink and
   * publishes all their carriers as one batch, in binding order; it applies
   * the antennas and propagation to each sub-batch. Its sink accepts per-TX
   * carriers (n_pol = n_ch = n_terms = 1) with velocity and labels and no
   * applied factors. Each sub-batch carries its own form, scalar_identity or
   * diagonal ([S_hh, S_vv]), which must be one of the capacity's amp_forms.
   * Diagonal carriers need a polarized antenna; the scatter stage refuses
   * them otherwise. Every mechanism bound to one scatter stage must set each
   * sub-batch's anchor to the pulse block's anchor and write positions
   * relative to it: the stage publishes the first sub-batch's anchor for all
   * gathered carriers. A mechanism numbers its own sub-batches from 0; the
   * stage maps them to its range of the sink and sets end_of_block once,
   * after the last mechanism.
   */
  class CURF_CONTRACTS_EXPORT IScatteringMechanism : public IModel {
   public:
    ~IScatteringMechanism() override;
    /**
     * The largest carrier storage one block needs. Called at composition,
     * after the mechanism's model bindings and before prepare; the answer
     * must not change afterward. The scatter stage's carrier capacity is the
     * sum of carriers x sub_batches over its bound mechanisms and must fit
     * int32.
     */
    virtual Status capacity(MechanismCapacity& out) const noexcept = 0;
    /**
     * Prepare collection-wide state before block-local evaluation. The scatter
     * stage calls it before every block, with the block epoch as t0 and t1,
     * no transmissions and the timeline's collection_id.
     */
    virtual Status prepare_collection(const SceneSnapshot& scene,
                                      const CollectionLookahead& lookahead,
                                      const ExecCtx& ctx) noexcept = 0;
    /** Evaluate one block's source geometry against the scene snapshot. */
    virtual Status evaluate(const PulseBlock& pulse,
                            const SceneSnapshot& scene,
                            ICarrierSink& sink,
                            const ExecCtx& ctx) const noexcept = 0;
    /**
     * Point-target truth for the block just evaluated, called only on a
     * mechanism whose ModelInfo sets kMechanismProvidesTruth: fill the
     * point_targets fields of `out`, CUDA tensors of [window, carrier] rows
     * (window_count * carriers.n_carriers), on ctx.stream. `carriers` holds
     * only this mechanism's carriers of that block, after the antennas and
     * propagation, as a dense per_tx batch; tx_loss is the timeline's linear
     * transmit loss (TimelineDescription::tx_loss), used for signal power.
     * The default returns not_supported, which the stage treats as an error
     * from a mechanism that declares truth. The scatter stage publishes
     * [window, carrier] rows over the carriers of the declaring mechanisms,
     * in binding order, and no truth when none declares it.
     */
    virtual Status truth([[maybe_unused]] const PulseBlock& pulse,
                         [[maybe_unused]] const CarrierBatch& carriers,
                         [[maybe_unused]] double tx_loss,
                         [[maybe_unused]] TruthRecord& out,
                         [[maybe_unused]] const ExecCtx& ctx) const noexcept {
      return {StatusCode::not_supported, "mechanism provides no truth"};
    }
    /**
     * A fault that the mechanism's queued device checks found, which the host
     * learns only after that work completes. The scatter stage calls it once,
     * after every stream has completed and before any finish; it must not
     * launch work or wait. The default reports none.
     */
    virtual Status drained_status() const noexcept { return {StatusCode::ok, nullptr}; }
  };

  /** IPropagation capabilities (ModelInfo::capabilities). */
  enum PropagationCaps : std::uint32_t { kAddsCarriers = 1u << 0 };

  /** Propagation effects on existing paths; owns no target scene. */
  class CURF_CONTRACTS_EXPORT IPropagation : public IModel {
   public:
    ~IPropagation() override;
    /**
     * Apply per-leg loss and phase to a batch in place and set kAppliedAtmosphere.
     * A leg's range comes from the carrier positions (relative to the batch
     * anchor) and the pulse block's TX and receive poses. Multipath image
     * carriers go to `extra`, only with kAddsCarriers (ModelInfo::capabilities).
     */
    virtual Status apply(const PulseBlock& pulse,
                         CarrierBatch& batch,
                         ICarrierSink* extra,
                         const ExecCtx& ctx) const noexcept = 0;
  };

  /**
   * One step of the receive chain (noise, IQ error, ADC, ...), applied after
   * coherent source contributions are summed. The receive stage applies a
   * list of effects in order. describe() is called at composition, once per
   * stream the effect is applied to and before prepare; an effect may keep
   * what apply needs from that description (for example a noise bandwidth).
   *
   * describe() is called again only after a re-arm or restage replaced the
   * parameters of an effect of the same chain (IParamUpdate, seen through a
   * changed params_revision()): at that collection start, on the caller's
   * thread with the pipeline quiescent, the receive stage describes that
   * effect and every later effect of its chain again, from the description
   * the earlier effects already had; the earlier effects are not described
   * again. A later check of the same re-arm may still refuse it; the effect's
   * parameters are then restored. If its params_revision() does not return to
   * the value it had before (a count of replacements, say), the next collection
   * start describes the chain again from that effect with the restored
   * parameters; if it does (the gain reports the bits of its value), nothing is
   * described again and the descriptions installed before stay. A re-arm that
   * replaces no parameter of the chain calls no describe(). An effect that
   * may follow (or be) an effect with replaceable parameters therefore
   * accepts a describe() of an input that differs from the one it was
   * composed with, or refuses it (the re-arm is then refused with
   * not_supported and nothing changes), and keeps nothing from a describe()
   * whose re-arm is refused that a later apply() would read.
   */
  class CURF_CONTRACTS_EXPORT IReceiverEffect : public IModel {
   public:
    ~IReceiverEffect() override;
    /** Bitmask of accepted Domain values (1u << Domain). */
    virtual std::uint32_t domains() const noexcept = 0;
    /**
     * How this effect transforms the description of its input; no GPU work.
     * Fails when the effect cannot act on that input.
     */
    virtual Status describe(const SignalDescription& in, SignalDescription& out) const noexcept = 0;
    /**
     * Transform one block on ctx.stream. `out` may alias `in` exactly; dtype
     * and unit may change exactly as describe() says. The receive stage sets
     * the output header's noise_power from the description.
     */
    virtual Status apply(const PulseBlock& pulse,
                         const SignalBlock& in,
                         SignalBlock& out,
                         const ExecCtx& ctx) const noexcept = 0;
  };

}  // namespace curf
