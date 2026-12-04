// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Declares the timeline, platform, waveform and propagation models.
 *
 * Timeline owns collection timing and transmit history, Kinematics the
 * platform poses, Waveform the pulse law and Propagation the path loss. The
 * antenna model has its own header (src/simulation/radio/antenna.hpp). Stages use these
 * models through Pipeline bindings.
 */
#pragma once

#include <curf/simulation/radio/definitions.hpp>
#include <curf/simulation/radio/stepped_fm.hpp>
#include <optional>

#include "common/model_support.hpp"
#include "radio/knot_rules.hpp"
#include "radio/motion_laws.hpp"

namespace curf::scene::detail {
  // ---------------------------------------------------------------------------
  // Exact physical time
  // ---------------------------------------------------------------------------

  // MotionInstant, motion_instant and compare: radio/knot_rules.hpp.

  // Fixed-PRF times (seconds from `epoch`) for `pulse_count` pulses, plus the
  // time one PRI after the last pulse in `terminal_s`. Returns the count.
  std::size_t fixed_times(Epoch epoch,
                          const Params& timing,
                          std::vector<double>& times,
                          double& terminal_s);

  // ---------------------------------------------------------------------------
  // Timeline
  // ---------------------------------------------------------------------------

  // Nominal receive windows for the whole configured collection. Times are
  // seconds from `epoch`. axis0/axis_step are seconds in the time domains and
  // Hz in stepped FD. The SAR rows are used only in stepped FD.
  struct Sampling {
    Domain domain = Domain::fast_time;
    std::int32_t sample_count = 0, window_count = 0;
    std::int64_t first_window = 0;
    std::uint64_t collection_id = 0;
    Epoch epoch{};
    double carrier_hz = 0, peak_power_w = 0, axis0 = 0, axis_step = 0;
    double tx_loss = 1;  // Linear transmitter loss L_tx >= 1.
    std::uint32_t receiver_id = 0, transmitter_id = 0, tx_phase_ref_id = 0, rx_phase_ref_id = 0;
    std::vector<double> window_times_s;
    std::vector<std::int64_t> transmission_ids;
    std::vector<std::array<double, 3>> srp_scene_m;
    std::vector<double> sar_afdop, sar_toa1_s, sar_toa2_s;
  };

  // Dechirped FMCW ramp schedule as authored, completed by the bound
  // waveform: history_ramps earlier declared ramps echo into each window.
  struct FmcwRamps {
    radio::FmcwScheduleSpec spec{};
    std::int64_t history_ramps = 0;
    radio::FmcwSchedule schedule{};
    // The waveform's ramp laws; ramp k uses law (k - first_ramp_id) % count.
    std::array<WaveformForm::Fmcw, 2> laws{};
    std::int32_t law_count = 0;
    // Transmit antenna of each ramp (TransmitSlice::tx_config_id): ramp k
    // uses tx_sequence[(k - first_ramp_id) % size]. One antenna by default.
    std::vector<std::uint32_t> tx_sequence{0};
    std::int32_t ddm_transmitters = 0;
    std::vector<double> ddm_offsets, ddm_initial_phase_rad, ddm_phase_codes_rad;
  };

  // Collection timing: the receive windows plus, for generated timing, the
  // chronological transmit history that feeds echoes into them (fill
  // transmissions before the first window, then one per window). Tables are
  // fixed once the timeline is complete: after construction, or for a
  // dechirped timeline after its waveform binding, which supplies each
  // ramp's support and law. Only ITimeline reads them outside this class.
  //
  // A prepared fast-time timeline can restart for the next collection
  // (ICollectionTimeline, Session::rearm): next_collection stages the new
  // epoch, collection ID, transmission IDs and (generated PD) jittered times,
  // and apply_collection_start commits them. Everything else stays fixed. Before
  // the first re-arm, restage_collection (ICollectionRestage, Session::restage)
  // stages the configured collection again at a new epoch, with its collection
  // ID and transmission IDs unchanged. Collection j's transmission IDs are its
  // base IDs plus transmission_id_offset plus a shift, the sum of the largest
  // base ID of every earlier collection (j max(base IDs) while the base IDs stay
  // as configured), which the staged collection reports
  // (CollectionStart::transmission_id_shift) while its base IDs are the
  // configured ones, and kUnknownTransmissionIdShift otherwise.
  //
  // A re-arm or restage can also replace the parameters of a prepared
  // fast-time timeline (IParamUpdate) with ones that differ only in
  // carrier_hz, peak_power_w and tx_loss, which the transmit rows and the
  // description then carry, and, for generated pulse timing without fill
  // pulses or look-back, in the receive layout: the pulse count, the PRF or
  // PRI pattern, the jitter bound and seed, the transmission IDs and axis0
  // (the range gate start). The layout is held pending: the queries keep
  // answering for the current collection, the next staged collection is laid
  // out with it, and its collection start commits it. epoch_gps_ns,
  // collection_id and transmission_id_offset are the collection's identity:
  // the check ignores them and the replacement keeps the identity the timeline
  // has, which only next_collection and restage_collection change.
  class Timeline final : public ITimeline,
                         public IDdmTimeline,
                         public ITruthControl,
                         public IModelBinder,
                         public ICollectionTimeline,
                         public ICollectionRestage,
                         public ICollectionStart,
                         public IParamUpdate,
                         public IParamUpdateModel {
   public:
    // Slot: waveform (IWaveform, FMCW form), bound exactly when dechirped.
    static constexpr ModelSlotInfo kSlots[] = {{"waveform", "IWaveform", 1, 0, 0, true}};

    explicit Timeline(const Params& params) : Timeline(params, nullptr) {}
    ModelInfo info() const noexcept override;
    Status bind(const ModelBindings&) noexcept override;
    Status set_truth_enabled(bool) noexcept override;
    Status prepare(const RunContext&) noexcept override;

    Status next_collection(const Epoch* start, CollectionStart& out) noexcept override;
    Status restage_collection(const Epoch* start, CollectionStart& out) noexcept override;
    Status check_collection_start(const CollectionStart&) const noexcept override;
    Status apply_collection_start(const CollectionStart&) noexcept override;

    // Parameters a fast-time timeline constructed from them would have, differing from this
    // one's only in carrier_hz, peak_power_w and tx_loss, in the receive layout when both
    // generate their pulse timing without fill pulses or look-back (see above), and in the
    // ignored identity; anything else is refused with not_supported, as is a timeline of
    // another domain. replace_params takes the transmit values at once and holds a changed
    // layout for the next collection start; it reserves host table capacity for it, so the
    // start does not allocate.
    Status check_params(const Params& params) const noexcept override;
    Status replace_params(const Params& params) noexcept override;
    std::uint64_t params_revision() const noexcept override { return revision_; }

    Status describe(TimelineDescription&) const noexcept override;
    Status ddm_code(DdmCodeDescription&) const noexcept override;
    // Receive windows only; fill transmissions are not counted.
    std::int64_t total_windows() const noexcept override { return sampling.window_count; }
    Status transmit_history(std::int64_t,
                            std::int32_t,
                            Epoch,
                            TransmitSlice&) const noexcept override;
    Status transmit_count(std::int64_t, std::int32_t, std::int32_t&) const noexcept override;
    Status units(std::int64_t, std::int32_t, TimelineUnit*, std::int32_t*) const noexcept override;
    Status windows(std::int64_t, std::int32_t, Epoch, Windows&, WindowSar&) const noexcept override;
    Status transmissions(Epoch, Epoch, Epoch, TransmitSlice&) const noexcept override;

   private:
    // History rows [row, row + rows) that windows [first, first + count) hear.
    Status history_span(std::int64_t first,
                        std::int32_t count,
                        std::int32_t& row,
                        std::int32_t& rows) const noexcept;
    // The timeline of `params`; with `identity`, one that takes its collection identity
    // (epoch, collection ID and transmission_id_offset) from that timeline and ignores the
    // identity `params` carry, as a parameter replacement does (candidate_values).
    Timeline(const Params& params, const Timeline* identity);
    // Transmissions with times in [begin_s, end_s), seconds from sampling.epoch.
    Status transmission_span(double begin_s,
                             double end_s,
                             Epoch epoch,
                             TransmitSlice&) const noexcept;
    // Copy `count` transmission rows starting at history row `first`.
    Status transmission_rows(std::int32_t first,
                             std::int32_t count,
                             Epoch epoch,
                             TransmitSlice&) const noexcept;
    // Echoes from earlier transmissions are simulated for generated
    // fast-time or dechirped timing with a positive look-back.
    bool receive_history() const noexcept {
      return generated_timing && sampling.domain != Domain::fd_stepped && lookback_s > 0;
    }
    // RF carrier of one transmission in Hz. For a dechirped ramp, the
    // instantaneous frequency at the middle ADC sample.
    double carrier(std::int64_t id) const noexcept;
    // Waveform ID of one transmission: a dechirped ramp's law index, else 0.
    std::uint32_t waveform_id(std::int64_t id) const noexcept;
    // Transmit antenna of one transmission: a dechirped ramp's entry of
    // fmcw.tx_sequence, else 0.
    std::uint32_t tx_config_id(std::int64_t id) const noexcept;
    // Place the dechirped ramps once the waveform gives their laws.
    void generated_fmcw_times();
    // Check the finished tables and derive the description's capabilities.
    void finish();
    // Seconds from the epoch at which the current collection ends: the end of
    // the last window (generated timing), else the last pulse plus one PRI
    // (uniform) or plus its receive gate.
    double collection_end_s() const noexcept;
    // The checks every restart begins with: a prepared fast-time timeline.
    Status restart_ready() const noexcept;
    // Stage collection `collection_id`, the pipeline's `dwell`-th, at `epoch`, laid out with
    // the pending layout when a replacement left one (else the current one): its base
    // transmission IDs offset by transmission_id_offset plus `shift`, generated PD jitter
    // drawn from those IDs, and a refusal of anything that would change the window sampling
    // or the description beyond its epoch and collection ID (and what a replacement
    // changed). `out` reports `shift` while the base IDs are the configured ones.
    Status stage(Epoch epoch,
                 std::uint64_t collection_id,
                 std::uint64_t dwell,
                 std::int64_t shift,
                 CollectionStart& out) noexcept;

    // The transmit values a parameter replacement may change.
    struct TransmitValues {
      double carrier_hz = 0, peak_power_w = 0, tx_loss = 1;
    };
    // The receive layout of generated pulse timing without fill pulses or look-back, which a
    // parameter replacement may also change: the window count, axis0, each window's
    // unjittered time and the end of the last window (seconds from the epoch), the jitter
    // law, and the base transmission IDs (without transmission_id_offset), their maximum (the
    // step of the next collection's shift) and whether they are the configured ones.
    struct Layout {
      std::int32_t windows = 0;
      double axis0 = 0, end_s = 0;
      std::vector<double> nominal_s;
      std::uint64_t jitter_seed = 0;
      double jitter_bound_s = 0;
      std::vector<std::int64_t> base_ids;
      std::int64_t step = 0;
      bool configured_ids = true;
    };
    // Whether the receive layout is replaceable: generated fast-time pulse timing without
    // fill pulses or look-back.
    bool replaceable_layout() const noexcept {
      return generated_timing && sampling.domain == Domain::fast_time && fill_count == 0 &&
             lookback_s == 0 && !pd_nominal_s.empty();
    }
    // The transmit values of `params` and, into `layout`, its receive layout when it differs
    // from the current one (`changed`), when check_params accepts them.
    Status candidate_values(const Params& params,
                            TransmitValues& out,
                            Layout* layout,
                            bool& changed) const noexcept;
    // Whether `other` (constructed from new parameters) equals this timeline as configured,
    // apart from its transmit values, its receive layout when both have a replaceable one,
    // and its collection identity (epoch, collection ID and transmission_id_offset, and what
    // they derive: offset IDs and jittered times).
    bool same_but_replaceable(const Timeline& other) const noexcept;

    // A restart staged by next_collection: rows in history order (generated
    // timing) or window order (explicit times), the shift of its IDs, and whether it was laid
    // out with the pending layout.
    struct StagedCollection {
      bool valid = false, replaced = false, configured_ids = true;
      Epoch epoch{};
      std::uint64_t collection_id = 0, dwell = 0;
      std::int64_t shift = 0;
      std::vector<double> times;
      std::vector<std::int64_t> ids;
      TimelineDescription description{};
    };

   public:
    // Construction details, written only by timeline.cpp setup helpers.
    Sampling sampling{};
    // transmission_id_offset O: the authored IDs T run as T + O, and re-arm j
    // uses T + O + the shift of collection j (j max(T) while T stays as configured).
    std::int64_t id_offset = 0;
    std::array<c64, 2> nominal_rx_jones{{{1, 0}, {0, 0}}};  // Receive polarization reference.
    bool nominal_rx_jones_authored = false;
    LinkGeometry geometry = LinkGeometry::monostatic;  // Transmit and receive platforms.

    // Generated transmit history: fill rows first, then one row per window.
    bool generated_timing = false;
    std::int32_t history_count = 0, fill_count = 0;
    double lookback_s = 0;
    std::vector<double> history_times;      // Seconds from sampling.epoch.
    std::vector<std::int64_t> history_ids;  // Transmission IDs.
    std::vector<double> window_edges;       // Window boundaries, window_count + 1.
    // Generated PD: each history row's unjittered time and the jitter law,
    // which a restart redraws from the new collection and transmission IDs.
    std::vector<double> pd_nominal_s;
    std::uint64_t pd_jitter_seed = 0;
    double pd_jitter_bound_s = 0;

    // Dechirped FMCW: each ramp is one window and its ID is the transmission
    // ID; sampling.carrier_hz is the RF start frequency.
    FmcwRamps fmcw{};

   private:
    TimelineDescription description_{};
    bool complete_ = false, bound_ = false, prepared_ = false, truth_enabled_ = true;
    // The current collection's base transmission IDs (history rows with generated timing,
    // else windows; without transmission_id_offset) and their maximum, the step its
    // successor's shift adds; the IDs as constructed (the configured ones), and whether the
    // current base IDs are those.
    std::vector<std::int64_t> configured_ids_, original_ids_;
    std::int64_t id_step_ = 0;
    bool configured_ids_kept_ = true;
    // The current collection's dwell count and transmission-ID shift.
    std::uint64_t dwell_ = 0;
    std::int64_t shift_ = 0;
    StagedCollection staged_;
    // A receive layout taken by replace_params for the next collection start (`replaced_`).
    Layout pending_;
    bool replaced_ = false;
    std::uint64_t revision_ = 0;  // replace_params calls that succeeded
  };

  // ---------------------------------------------------------------------------
  // Platform motion
  // ---------------------------------------------------------------------------

  // Constant-velocity state at a GPS epoch: scene meters, meters per second
  // and a body-to-scene quaternion [w,x,y,z].
  struct Track {
    std::int64_t id = 0;
    Epoch epoch{};
    std::array<double, 3> position{}, velocity{};
    std::array<double, 4> attitude{1, 0, 0, 0};
  };

  // The knot rules shared by construction and knot replacement (check_knot_time,
  // derive_knot_velocities, knot_attitude) and the knot location of a query (KnotLocation,
  // locate_knot) are in radio/knot_rules.hpp.
  //
  // The constant slerp angular velocity of each interval between unit
  // attitudes; `out` (count - 1 rows) may be null to check only.
  Status knot_rates(const double* times_s,
                    const std::array<double, 4>* attitudes,
                    std::size_t count,
                    std::array<double, 3>* out) noexcept;

  // Cubic-Hermite knots (seconds from `epoch`, meters, meters per second).
  // Evaluation never extrapolates past the first or last knot. Without
  // authored velocities each knot takes the centered difference of its
  // neighbors' positions (one-sided at the ends, zero for a single knot).
  // Kinematics::prepare reserves `capacity` knots in the vectors (knot_capacity,
  // default the authored count), so knot replacement within it does not allocate.
  struct SampledMotion {
    explicit SampledMotion(const Params&);

    // Position and velocity at epoch + offset_s. `left` and `fraction`
    // identify the bracketing knots; fraction is -1 at an exact knot.
    Status evaluate(Epoch epoch,
                    double offset_s,
                    std::array<double, 3>& position,
                    std::array<double, 3>& velocity,
                    std::size_t* left = nullptr,
                    double* fraction = nullptr) const noexcept;

    Epoch epoch{};
    std::size_t count = 0, capacity = 0;
    std::vector<double> times;
    std::vector<std::array<double, 3>> positions, velocities;
  };

  // Platform motion law: constant velocity or authored knots.
  enum class KinematicsLaw { linear, sampled };

  // Validate the host f64 pose outputs for `count` queries: time [N],
  // position and velocity [N,3], attitude [N,4] and, unless empty, angular
  // velocity [N,3], pairwise disjoint and disjoint from the times.
  Status pose_views(const TensorView& time,
                    const TensorView& position,
                    const TensorView& velocity,
                    const TensorView& attitude,
                    const TensorView& angular_velocity) noexcept;

  // Platform motion: linear or sampled knots. SampledKinematics adds knot
  // replacement to the sampled law.
  class Kinematics : public IKinematics, public CollectionIndependent, public IParamUpdateModel {
   public:
    Kinematics(const Params&, KinematicsLaw);
    ModelInfo info() const noexcept override;
    Status prepare(const RunContext&) noexcept override;
    std::uint64_t entity_id() const noexcept override {
      return static_cast<std::uint64_t>(track.id);
    }
    Status pose(Epoch epoch,
                const TensorView& time,
                TensorView position,
                TensorView velocity,
                TensorView attitude,
                TensorView angular_velocity) const noexcept override;

    Track track{};
    KinematicsLaw law = KinematicsLaw::linear;
    bool prepared = false;

    // Authored attitude per sampled knot. Empty means the constant
    // track.attitude (identity unless authored).
    std::vector<std::array<double, 4>> attitudes;
    // Scene-frame angular velocity on each slerp interval [knot i, knot i+1].
    std::vector<std::array<double, 3>> interval_rates;

    // Knots for the sampled law; null for linear.
    std::unique_ptr<SampledMotion> sampled_motion;

   private:
    // Reserve the sampled law's knot_capacity in every knot vector (prepare).
    Status reserve_knots(const RunContext& run) noexcept;
  };

  // curf.simulation.platform.sampled: the sampled law, whose knots
  // Session::rearm can replace (IKnotMotion) up to knot_capacity knots.
  // Replacement runs the construction's checks and derivations on the new
  // knots, so the model then poses exactly as one constructed from them.
  class SampledKinematics final : public Kinematics, public IKnotMotion {
   public:
    explicit SampledKinematics(const Params& params) : Kinematics(params, KinematicsLaw::sampled) {}
    Status check_knots(const MotionKnots& knots) const noexcept override;
    Status replace_knots(const MotionKnots& knots) noexcept override;
  };

  // Analytic horizontal track (curf.simulation.platform.track): stationary, constant
  // velocity, constant turn rate or serpentine, at any time before or after
  // its reference epoch. The body yaw follows the heading; z stays fixed.
  class TrackMotion final : public IKinematics,
                            public CollectionIndependent,
                            public IParamUpdateModel {
   public:
    explicit TrackMotion(const Params&);
    ModelInfo info() const noexcept override;
    Status prepare(const RunContext&) noexcept override;
    std::uint64_t entity_id() const noexcept override { return id_; }
    Status pose(Epoch epoch,
                const TensorView& time,
                TensorView position,
                TensorView velocity,
                TensorView attitude,
                TensorView angular_velocity) const noexcept override;

   private:
    std::uint64_t id_ = 1;
    Epoch reference_{};
    TrackLaw law_{};
    bool prepared_ = false;
  };

  // Sums of sinusoids in six degrees of freedom added to a bound base
  // IKinematics (curf.simulation.platform.oscillation): surge, sway and heave in the
  // base body axes, then yaw, pitch and roll applied after the base attitude.
  class OscillationMotion final : public IKinematics,
                                  public IModelBinder,
                                  public CollectionIndependent,
                                  public IParamUpdateModel {
   public:
    static constexpr ModelSlotInfo kSlots[] = {{"base", "IKinematics", 1, 0, 0}};
    explicit OscillationMotion(const Params&);
    ModelInfo info() const noexcept override;
    Status bind(const ModelBindings&) noexcept override;
    Status prepare(const RunContext&) noexcept override;
    std::uint64_t entity_id() const noexcept override { return id_; }
    Status pose(Epoch epoch,
                const TensorView& time,
                TensorView position,
                TensorView velocity,
                TensorView attitude,
                TensorView angular_velocity) const noexcept override;

   private:
    OscillationLaw law_{};
    std::uint64_t id_ = 1;
    Epoch reference_{};
    const IKinematics* base_ = nullptr;
    bool prepared_ = false;
  };

  // ---------------------------------------------------------------------------
  // Waveform
  // ---------------------------------------------------------------------------

  // The pulsed waveform model (single waveform, ID zero) for the six exact
  // families. Host tables stay here as the upload source; prepare uploads
  // them and sets the device pointers in `form`, and a collection start after
  // a replacement uploads them again into the same storage. A phase code's device
  // table holds chip_capacity chips (the chip_capacity parameter, or the
  // configured count), so a code of another length within it is rewritten in
  // place.
  //
  // Replaceable parameters (IParamUpdate, waveform_params.cpp): any parameter
  // of the configured family whose tables keep their size: a phase code of
  // up to chip_capacity chips, a stepped-FM pulse of the configured step
  // count. replace_params replaces the host state at once (the synthesize
  // stage and the other components read the new form in their collection
  // start checks); the device tables are rewritten by the next
  // apply_collection_start. The state before the first replacement of a
  // re-arm is kept until that collection start, so that the restore with the
  // parameters before it (which the Session sends after a refusal) returns
  // exactly that state, chips replaced by replace_chips included.
  class Waveform final : public IWaveform,
                         public ICollectionStart,
                         public IParamUpdate,
                         public IParamUpdateModel {
   public:
    // The authored family, as the parameters name it.
    enum class Variant : std::uint8_t {
      lfm,
      gaussian,
      rectangular,
      barker13,
      phase_code,
      barker,
      polyphase,
      stepped_fm,
      ideal_fd
    };
    // A named code's generator inputs; chips generated from equal inputs are equal.
    struct NamedCode {
      bool valid = false;
      std::uint8_t family = 0;  // radio::PhaseCodeFamily
      std::int64_t count = 0, sequence_index = 0;
      bool operator==(const NamedCode&) const = default;
    };
    // Everything replace_params replaces, apart from the device tables.
    struct HostState {
      Variant variant = Variant::lfm;
      WaveformInfo description{};
      WaveformForm law{};
      std::vector<c128> chips, param_chips;
      std::vector<double> edges, step_frequencies_hz, step_edges_s;
      NamedCode named{};
      std::int64_t authored_capacity = 0;
      bool overridden = false, upload_pending = false;
    };

    // `reuse`: a model whose named code, when generated from the same inputs, is copied
    // instead of generated again.
    explicit Waveform(const Params&, const Waveform* reuse = nullptr);
    ModelInfo info() const noexcept override;
    Status prepare(const RunContext&) noexcept override;
    std::int32_t count() const noexcept override { return 1; }
    WaveformInfo describe(std::uint32_t) const noexcept override;
    Status form(std::uint32_t, WaveformForm&) const noexcept override;

    // Write c64[N] baseband samples at sample_origin_s + i / sample_rate_hz.
    Status samples(std::uint32_t,
                   double sample_rate_hz,
                   TensorView,
                   const ExecCtx&) const noexcept override;
    // Baseband spectrum at arbitrary frequencies of ideal-FD, rectangular,
    // coded and stepped-FM pulses. LFM and Gaussian pulses are refused: the
    // LFM quadrature needs a known grid (form_grid_spectrum).
    Status spectrum(std::uint32_t,
                    const TensorView&,
                    TensorView,
                    const ExecCtx&) const noexcept override;
    // Pulsed waveforms have no FMCW phase law; always unsupported.
    Status phase(std::uint32_t,
                 const TensorView&,
                 TensorView,
                 const ExecCtx&) const noexcept override;
    // Phase codes of every named or authored form, ID zero, after prepare:
    // same count, normalized as authored phase_code chips.
    Status check_chips(std::uint32_t, std::span<const c128>) const noexcept override;
    Status replace_chips(std::uint32_t, std::span<const c128>) noexcept override;

    // The parameters of the configured family whose tables keep their size
    // (waveform_params.cpp).
    Status check_params(const Params& params) const noexcept override;
    Status replace_params(const Params& params) noexcept override;
    std::uint64_t params_revision() const noexcept override { return revision; }

    // The collection start rewrites the device tables after a replacement and
    // drops the state kept for a restore.
    Status check_collection_start(const CollectionStart&) const noexcept override {
      return success();
    }
    Status apply_collection_start(const CollectionStart&) noexcept override;

    WaveformInfo description{};
    WaveformForm law{};
    Variant variant = Variant::lfm;

    std::vector<c128> chip_storage;    // Host chips [phase_code.count].
    std::vector<double> edge_storage;  // Host chip edges [count + 1], seconds.
    // Device copy: chips [chip_capacity], then edges [chip_capacity + 1].
    Tensor code_storage;
    Stream upload_stream;  // The setup stream that wrote the device tables.
    // Phase codes: chip slots of the device table (chip_capacity, or the
    // configured count when it is absent: authored_capacity 0).
    std::int64_t chip_capacity = 0, authored_capacity = 0;
    // The chips of the parameters while replace_chips overrides them
    // (`overridden`); reserved for the count, so replace_chips allocates
    // nothing.
    std::vector<c128> param_chips;
    bool overridden = false;
    NamedCode named{};

    std::vector<double> step_frequencies_hz;  // Host [num_steps].
    std::vector<double> step_edges_s;         // Host [num_steps + 1].
    Tensor step_storage;                      // Device copy of frequencies then edges.

    bool prepared = false;
    // The host tables differ from the device ones until the next collection start.
    bool upload_pending = false;
    // The state before the first replacement since the last collection start.
    bool trial = false;
    HostState backup{};
    std::uint64_t revision = 0;  // replace_params calls that succeeded

   private:
    // The model constructed from `params` (with this one's named code reused), when this one
    // can take its parameters in place.
    Status candidate_of(const Params& params, std::optional<Waveform>& out) const noexcept;
    // Swap the replaceable host state with `state`, keeping the device pointers.
    void swap_state(HostState& state) noexcept;
    // Point the law at the device tables (after prepare).
    void point_law() noexcept;
    // Copy the host tables to the device tables on the upload stream and wait.
    Status upload_tables() noexcept;
  };

  // curf.simulation.waveform.fmcw: the ramp law of an FMCW sweep. An up or
  // down sawtooth has one waveform ID; a sampled triangle has two, the up
  // ramp (ID 0) and the down ramp (ID 1). Each form is the exact local phase
  // law on [0, L) with L the actual ramp support; there are no device tables.
  class FmcwWaveform final : public IWaveform {
   public:
    explicit FmcwWaveform(const Params&);
    ModelInfo info() const noexcept override;
    Status prepare(const RunContext&) noexcept override;
    std::int32_t count() const noexcept override { return chirp.law_count; }
    WaveformInfo describe(std::uint32_t) const noexcept override;
    Status form(std::uint32_t, WaveformForm&) const noexcept override;
    // Samples and spectra are not provided: FMCW synthesis evaluates the law.
    Status samples(std::uint32_t, double, TensorView, const ExecCtx&) const noexcept override;
    Status spectrum(std::uint32_t,
                    const TensorView&,
                    TensorView,
                    const ExecCtx&) const noexcept override;
    // Local modulation phase in cycles (reduced modulo one) at f64 times
    // since the ramp start, into f64 out_cycles, both CUDA [N].
    Status phase(std::uint32_t,
                 const TensorView&,
                 TensorView,
                 const ExecCtx&) const noexcept override;

    radio::FmcwChirp chirp{};
    bool prepared = false;
  };

  // Check a form returned by any IWaveform: a known family, finite header,
  // positive counts and rates and, with `device`, non-null device tables.
  Status check_form(const WaveformForm&, bool device) noexcept;

  // Read and check the form of waveform ID zero.
  Status waveform_form(const IWaveform&, bool device, WaveformForm&) noexcept;

  // W(rf0_hz + k df_hz - carrier_hz) / scale_s into c64 out[K]. The exact
  // families use their closed forms (`panels` LFM quadrature panels, already
  // admitted by the caller); a sampled form calls the model's spectrum() with
  // baseband frequencies written to `frequencies` (f64[K] CUDA scratch, unused
  // otherwise) and then divides by scale_s. Gaussian pulses are refused.
  Status form_grid_spectrum(const IWaveform&,
                            const WaveformForm&,
                            double rf0_hz,
                            double df_hz,
                            double carrier_hz,
                            double scale_s,
                            std::int64_t panels,
                            TensorView frequencies,
                            TensorView out,
                            const ExecCtx&) noexcept;

  // ---------------------------------------------------------------------------
  // Propagation
  // ---------------------------------------------------------------------------

  // Vacuum or a constant power loss. apply scales amplitudes by 1/sqrt(loss)
  // and marks the atmosphere applied.
  class Propagation final : public IPropagation,
                            public CollectionIndependent,
                            public IParamUpdateModel {
   public:
    Propagation(const Params&, bool is_constant);
    ModelInfo info() const noexcept override;
    Status prepare(const RunContext&) noexcept override;
    Status apply(const PulseBlock&,
                 CarrierBatch&,
                 ICarrierSink*,
                 const ExecCtx&) const noexcept override;

   private:
    double one_way_power_loss_ = 1;
    bool constant_ = false, prepared_ = false;
  };

  // ---------------------------------------------------------------------------
  // Stepped-FD normalization
  // ---------------------------------------------------------------------------

  // Fourier scale for N authored FD samples spaced df apart:
  // scale_s = sqrt(E / (N df)) and observation_s = 1 / df. Multiplying the
  // normalized sqrt(W) samples by scale_s recovers sqrt(W) s. The square roots
  // are taken separately so N df cannot overflow.
  inline Status fd_scales(const TimelineDescription& timing,
                          double energy_s,
                          double& scale_s,
                          double& observation_s) noexcept {
    if (timing.domain != Domain::fd_stepped || timing.sample_count < 1 ||
        !std::isfinite(timing.axis_step) || timing.axis_step <= 0 || !std::isfinite(energy_s) ||
        energy_s <= 0)
      return invalid("physical FD normalization metadata is invalid");

    const double interval = 1 / timing.axis_step;
    const double scale = std::sqrt(energy_s) / std::sqrt(static_cast<double>(timing.sample_count)) /
                         std::sqrt(timing.axis_step);
    if (!std::isfinite(interval) || interval <= 0 || !std::isfinite(scale) || scale <= 0)
      return invalid("physical FD normalization is not representable");

    scale_s = scale;
    observation_s = interval;
    return success();
  }
}  // namespace curf::scene::detail
