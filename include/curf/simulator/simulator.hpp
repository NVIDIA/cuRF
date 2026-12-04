// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Simulator: a typed, YAML-free radar simulator for embedding in a program.
 *
 * A Simulator runs one radar dwell by dwell over point targets and, in pulse-Doppler and FMCW,
 * land clutter (sim::LandClutter), in SAR terrain and vegetation (sim::Terrain), in
 * pulse-Doppler and SAR the ocean surface and sea clutter (sim::Sea) with vessel wakes
 * (sim::Wakes) and ships riding the sea (MotionKind::seakeeping), and in every mode meshes
 * scattered by physical optics and ray-traced bounces (sim::Mesh, in a build with OptiX): a
 * pulse-Doppler radar and a SAR collection in fast time or in
 * stepped frequency (SimulatorConfig::sar), the SAR phase history left for image formation
 * outside the Simulator (sim::SarDescription), or an
 * FMCW radar whose dechirped beat signal it samples ramp by ramp, with several transmit
 * antennas taking turns (TDM-MIMO). The radar is monostatic (one platform transmits and
 * receives) or, in pulse-Doppler, bistatic (a transmitter and a receiver on two platforms; see
 * sim::PlatformRole). setup() takes the whole radar as one
 * SimulatorConfig; the update_* calls change one part between dwells; execute() runs one whole
 * dwell and leaves its raw receive IQ in one buffer shaped [channels, pulses, samples]. Targets
 * and the platforms move on time-sampled trajectories (cubic Hermite positions, slerp attitudes
 * between knots) or by the scenario's built-in motion models (sim::MotionModel), and the pulses
 * follow a fixed or staggered PRF or explicit times (sim::Timing::pulse_times_s).
 *
 * Every value is a plain SI double whose unit is in its name; a part's default value means what
 * the scenario file's default means (docs/reference/simulation/scenario.md). Spans are read only
 * during the call that receives them: the Simulator keeps its own copies. No call throws, reads or
 * writes YAML, or loads a plug-in file.
 *
 * Failures: a refused input (an invalid value, knots that do not cover the dwell, an
 * unsupported request, a configuration the pipeline refuses, budgets the pipeline does not fit)
 * returns invalid_argument, not_supported or work_limit and changes no configuration, pending
 * update, dwell count, identity or output; a refusal at the pipeline's prepare can release the
 * prepared pipeline (see setup() and execute()). A runtime failure (a device fault, out of
 * memory, an I/O or internal error, a failed dwell) that happens once a call has begun to
 * change the Simulator leaves it broken: every later call except setup(), moving and
 * destruction returns that failure. That covers building, configuring or preparing a pipeline
 * (other than the pipeline's refusals), applying updates in place, allocating the dwell buffer,
 * running the dwell, copying it to the host, and any allocation failure outside the input
 * checks below. A runtime failure that happens before anything changes returns its code and
 * leaves the object as it was: logical device 0 cannot be made current (any call that touches
 * CUDA); the consumer stream cannot be created (setup()); the pinned host copy cannot be
 * allocated (host_output(), out_of_memory); and an allocation failure (out_of_memory) or an
 * unexpected internal error while an input is checked: checking and copying a part (setup(),
 * the update_* calls), the rules between parts, the dwell timing (setup(), execute(),
 * next_dwell()) and the knot coverage (execute(), and setup() with SimulatorConfig::targets).
 * last_error() holds the detail of the last refusal or failure. A returned Status::message is
 * always a static string.
 *
 * Where last_error().path points:
 * - a typed field, such as "timing.prf_hz" or "targets.targets[2].position_m[0]", for every
 *   range check of the typed parts and for the rules between parts;
 * - "start", "storage", "targets.times", "platform.times" (monostatic) or
 *   "platforms[i].trajectory.times" (bistatic, i the platform's index in
 *   SimulatorConfig::platforms) or "motions[i].trajectory.times" (a sampled motion model) for an
 *   overlapping start, caller storage that does not fit, and knots that do not cover the dwell;
 * - a pipeline path starting with "$." (such as "$.models.waveform.params.chips") for a
 *   refusal by the pipeline that the typed checks do not foresee, except the land clutter
 *   model's, which name the typed part ("clutter.regions[1]" for the pipeline's
 *   "$.models.clutter.params.regions[1]"), and the terrain and sea models', which name the
 *   field their message names ("terrain.clutter.region", "sea.clutter.patch_spacing_m");
 * - the typed part followed by the scenario key below it (such as "timing.pulses" or
 *   "waveform.duration") when the scenario rules refuse a key that one typed field sets, and
 *   "scenario $..." for any other scenario-rule refusal;
 * - "" for refusals without a field (calls before setup, no dwell yet) and for runtime
 *   failures, except a failure of the pipeline's configuration, run context or preparation
 *   that breaks the Simulator: its path is the one the pipeline reported, which may be a "$."
 *   pipeline path.
 *
 * CUDA: every call that touches CUDA (setup, execute, host_output, set_output_storage, move
 * assignment and destruction) makes logical device 0 current for its duration and restores the
 * caller's current device before it returns. setup() and execute() first clear a non-sticky
 * CUDA error left pending in the calling thread (cudaGetLastError), because the pipeline's
 * kernel-launch checks read that state and would report the caller's error as their own. The
 * other calls do not clear a pending error. A failing CUDA call records its own error as the
 * thread's last error, replacing any pending one: when one of their own CUDA calls fails,
 * set_output_storage() and host_output() clear that error again only if none was pending when
 * they began (so a pending error of the caller is then replaced by theirs), and the other
 * failures leave it pending.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulator/config/schema.hpp>
#include <limits>
#include <optional>
#include <span>
#include <string_view>

#if defined(_WIN32)
#if defined(CURF_SIMULATOR_BUILD)
#define CURF_SIMULATOR_EXPORT __declspec(dllexport)
#else
#define CURF_SIMULATOR_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_SIMULATOR_EXPORT __attribute__((visibility("default")))
#endif

/** The Simulator's configuration, update and output types. */
namespace curf::sim {
  /** Knot grid of one trajectory update: knot k is at `reference` + times_s[k] seconds. */
  struct TrajectoryTimes {
    Epoch reference{};                ///< reference epoch of the knot times
    std::span<const double> times_s;  ///< finite, strictly increasing knot times, s
  };

  /** Swerling fluctuation model of a point target's RCS. */
  enum class Fluctuation : std::uint8_t {
    swerling_0,  ///< constant RCS
    swerling_1,
    swerling_2,
    swerling_3,
    swerling_4
  };

  /**
   * One point target on its own sampled trajectory: a position (and optionally a velocity) at
   * each knot of the update's TrajectoryTimes, and its scattering properties.
   */
  struct TargetTrajectory {
    std::int64_t id = 0;  ///< target ID, at least 1; selects its RCS draws
    double rcs_sqm = 1;   ///< RCS, m^2, finite and at least 0
    Fluctuation fluctuation = Fluctuation::swerling_0;  ///< RCS fluctuation model
    std::array<double, 2> coefficient{1, 0};            ///< complex scattering coefficient [re, im]
    /// Forward-scatter silhouette area, m^2, finite and above 0; absent: no forward-scatter lobe.
    std::optional<double> silhouette_area_m2;
    std::span<const std::array<double, 3>> position_m;  ///< scene-frame position per knot, m
    /**
     * Scene-frame velocity per knot, m/s; empty: each knot takes the centered difference of its
     * neighbors' positions (one-sided at the ends).
     */
    std::span<const std::array<double, 3>> velocity_m_s;
  };

  /**
   * One point target as the scenario writes it (`scene.targets[]`): a position and a constant
   * velocity, in the scene frame or on a motion model (`body`), and its scattering properties.
   * The position is the target's at the motion reference, the start of the first dwell after
   * setup() (see "Motion models" at curf::Simulator): at time t the target is at
   * x = position_m + velocity_m_s (t - reference) in its frame; on a body with pose (p, R, w)
   * at p + R x, moving with velocity v + w x (R x) + R velocity_m_s.
   */
  struct PlainTarget {
    std::int64_t id = 0;  ///< target ID, at least 1; selects its RCS draws
    double rcs_sqm = 1;   ///< RCS, m^2, finite and at least 0
    Fluctuation fluctuation = Fluctuation::swerling_0;  ///< RCS fluctuation model
    std::array<double, 2> coefficient{1, 0};            ///< complex scattering coefficient [re, im]
    /// Forward-scatter silhouette area, m^2, finite and above 0; absent: no forward-scatter lobe.
    std::optional<double> silhouette_area_m2;
    std::array<double, 3> position_m{};    ///< position at the motion reference, m, finite
    std::array<double, 3> velocity_m_s{};  ///< constant velocity in its frame, m/s, finite
    /// The motion model it rides: an index into SimulatorConfig::motions; absent: the scene frame.
    std::optional<std::size_t> body;
  };

  /**
   * A new target list: it replaces every target. The trajectory targets share one knot grid;
   * the plain targets move at constant velocity, in the scene frame or on a motion model.
   */
  struct TargetUpdate {
    TrajectoryTimes times;  ///< shared knots; may be empty with no targets
    /// The targets; empty (with an empty `plain`): no point targets, so noise and any clutter,
    /// terrain, sea or meshes of the configuration only.
    std::span<const TargetTrajectory> targets;
    /**
     * Plain targets (the scenario's `scene.targets`), after the trajectory targets in the
     * scene. Any plain target selects the scene's plain form, which every target update
     * rebuilds (see "Motion models" at curf::Simulator).
     */
    std::span<const PlainTarget> plain{};
  };

  /**
   * The platform's sampled trajectory: position, optional velocity and optional attitude at
   * each knot. With no knots the platform is static at the scene origin with the identity
   * attitude.
   */
  struct PlatformTrajectory {
    TrajectoryTimes times;                              ///< the platform's knots
    std::span<const std::array<double, 3>> position_m;  ///< scene-frame position per knot, m
    /// Velocity per knot, m/s; empty: centered differences of the positions.
    std::span<const std::array<double, 3>> velocity_m_s;
    /// Body-to-scene attitude quaternion [w, x, y, z] per knot, norm within 1e-3 of 1; empty:
    /// the identity.
    std::span<const std::array<double, 4>> attitude;
  };

  /** The built-in motion models (the scenario's `kinematics.<name>.type`). */
  enum class MotionKind : std::uint8_t {
    linear,       ///< constant velocity and attitude (curf.simulation.platform.linear)
    track,        ///< a horizontal track (curf.simulation.platform.track)
    oscillation,  ///< six sums of sinusoids on a base motion (platform.oscillation)
    sampled,      ///< knots (curf.simulation.platform.sampled); a body only, not a platform
    seakeeping    ///< a hull riding the sea on a base motion (platform.seakeeping; sim::Seakeeping)
  };

  /** The kinds of a track (the track model's `kind`). */
  enum class TrackKind : std::uint8_t {
    stationary,          ///< position_m, heading_rad
    constant_velocity,   ///< and speed_m_s along the heading
    constant_turn_rate,  ///< and turn_rate_rad_s
    serpentine  ///< speed_m_s, lateral_amplitude_m, wavelength_m, phase_rad about the heading
  };

  /** One term amplitude sin(2 pi t / period_s + phase_rad) of an oscillation. */
  struct Sinusoid {
    double amplitude = 0;  ///< m (surge, sway, heave) or rad (roll, pitch, yaw), finite
    double period_s = 1;   ///< period, s, finite and above 0
    double phase_rad = 0;  ///< phase, rad, finite
  };

  /** How a seakeeping model computes the hull's response (the model's `method`). */
  enum class SeakeepingMethod : std::uint8_t {
    /// Heave, roll and pitch modes driven by the sea under the waterplane, integrated in time
    /// from a steady start over a spin-up of max(5, 1.1 / least damping ratio) longest natural
    /// periods before the dwell: the table of every dwell covers that spin-up.
    wave_follower,
    /// The six-DOF response operators of a curf.rao file (Seakeeping::rao_path) applied to
    /// the sea's waves, with no spin-up: a dwell's table covers the dwell alone.
    rao
  };

  /** The outline of a hull's waterplane (the model's `hull.waterplane.shape`). */
  enum class WaterplaneShape : std::uint8_t { rectangle, ellipse };

  /** One value per mode of a hull, in the order the model names them. */
  struct HullModes {
    double heave = 0, roll = 0, pitch = 0;
  };

  /** The waterplane rule (the model's `hull.waterplane`), written when a value is set. */
  struct Waterplane {
    std::optional<WaterplaneShape> shape;  ///< absent: rectangle
    /// Gauss-Legendre nodes [along the length, across the beam], each 2 to 512; absent: [64, 16].
    std::optional<std::array<std::int32_t, 2>> points;
  };

  /**
   * A hull in its body frame (x bow, y port, z up, z = 0 the design waterline; the model's
   * `hull`). Give natural_periods_s, or both metacentric heights.
   */
  struct SeakeepingHull {
    double length_m = 0, beam_m = 0, draft_m = 0;  ///< each finite and above 0, m
    /// Center of gravity [x, y, z], m, in mesh coordinates: the point the pose describes and
    /// the rotation center a mesh on this model must have (sim::MeshBody::rotation_center_m).
    std::array<double, 3> center_of_gravity_m{};
    std::optional<HullModes> natural_periods_s;  ///< undamped periods, s, each above 0
    std::optional<double> gm_t_m, gm_l_m;        ///< transverse and longitudinal GM, m, above 0
    HullModes damping_ratio{};                   ///< modal damping ratios, each in (0, 1)
    Waterplane waterplane;
  };

  /**
   * Wave-driven ship motion (the scenario's `kinematics.<name>` with `type: seakeeping`; model
   * curf.simulation.platform.seakeeping): heave, roll and pitch (or the six RAO DOFs) of a
   * hull on SimulatorConfig::sea, about its center of gravity, added to the base motion
   * (MotionModel::base). The sea is the base sea, never the wakes over it. The motion is
   * computed by the model from the sea, not given: a program cannot pass the response itself.
   * Ranges as docs/reference/simulation/plugins/simulation.md gives them; the model's own reading
   * checks them at setup(). See "Ship motion" at curf::Simulator.
   */
  struct Seakeeping {
    std::optional<SeakeepingMethod> method;  ///< absent: wave_follower
    SeakeepingHull hull;
    /// SeakeepingMethod::rao only: a curf.rao version 1 JSON file (a relative path resolves
    /// against the working directory at setup()). setup() reads it with the model's reader and
    /// every execute() refuses, before anything runs, a file whose size, modification time or
    /// inode changed since setup() ("motions[i].seakeeping.rao_path").
    std::string_view rao_path;
    std::optional<double> step_s;  ///< response table step, s, above 0; absent: 0.05
  };

  /**
   * One built-in motion model (the scenario's `kinematics.<name>`): a body that plain targets
   * ride (PlainTarget::body) and that a platform may move by (Platform::motion). Its kind selects
   * the fields it reads, as Waveform's family does; the ranges are the models'
   * (docs/reference/simulation/plugins/simulation.md) and refusals name the field
   * ("motions[i].speed_m_s"). Model i is the scenario's `kinematics.m<i>`: its entity ID is the
   * largest platform entity ID (1 with no platform) plus 1 + i. A model is evaluated on the host
   * and must stay finite over every dwell that queries it: execute() refuses a pose that is not
   * finite at the dwell's first or last queried instant (invalid_argument, path "motions[i]").
   *
   * Bounds (the pipeline's point carriers hold positions and velocities in single precision):
   * setup() refuses a velocity component of a linear model, a track's speed and a
   * serpentine's peak speed above the speed of light, and a position component above half the
   * largest single-precision value (invalid_argument at the field); execute() refuses a model
   * whose position bound over the dwell exceeds that, or an oscillation whose speed bound (its
   * base's speed, the base's rate times its translation amplitudes, its terms' rates) exceeds the
   * speed of light ("motions[i]"). A sampled model's knots follow the knot bounds of
   * PlatformTrajectory. The bounds come from the parameters and are conservative.
   */
  struct MotionModel {
    MotionKind kind = MotionKind::linear;  ///< the model
    /**
     * linear, track, oscillation: the reference epoch (time zero of the motion and of the
     * sinusoids); absent: the start of the first dwell after setup(). sampled: ignored (its knots
     * carry their reference).
     */
    std::optional<Epoch> reference;
    std::array<double, 3> position_m{};          ///< linear, track: position at the reference, m
    std::array<double, 3> velocity_m_s{};        ///< linear: velocity, m/s, finite
    std::array<double, 4> attitude{1, 0, 0, 0};  ///< linear: [w, x, y, z], norm within 1e-3 of 1
    TrackKind track = TrackKind::stationary;     ///< track: the kind
    double heading_rad = 0;      ///< track: course from +x toward +y at the reference, rad, finite
    double speed_m_s = 0;        ///< track: speed, m/s, finite, >= 0 (serpentine: above 0)
    double turn_rate_rad_s = 0;  ///< constant_turn_rate: signed yaw rate, rad/s, finite
    double lateral_amplitude_m = 0;  ///< serpentine: signed lateral amplitude, m, finite
    double wavelength_m = 0;         ///< serpentine: weave wavelength, m, finite and above 0
    double phase_rad = 0;            ///< serpentine: phase, rad, finite
    /**
     * oscillation, seakeeping: the base motion, an index into SimulatorConfig::motions (another
     * model, no cycle); required for those kinds ("motions[i].base") and refused for the others,
     * which have no base (the scenario's `base`).
     */
    std::optional<std::size_t> base;
    /// @{
    /** oscillation: 0 to 64 terms each along (surge, sway, heave) or about (roll, pitch, yaw)
     * the base body's axes. */
    std::span<const Sinusoid> surge, sway, heave, roll, pitch, yaw;
    /// @}
    /// sampled: the knots (at least one), as a platform's trajectory; the motion does not
    /// extrapolate, so a queried body's knots must cover every dwell
    /// ("motions[i].trajectory.times"), and a seakeeping model's base knots its response table
    /// (the dwell and, with SeakeepingMethod::wave_follower, the spin-up before it).
    PlatformTrajectory trajectory;
    /**
     * seakeeping: the hull and its method; its base is `base` (another model, no cycle), and it
     * needs SimulatorConfig::sea ("motions[i]"). It has no reference (refused at
     * "motions[i].reference"): its response table is anchored to each dwell's own start. The
     * host checks (finite poses, the bounds, the mesh reach) take its base's pose, without the
     * wave response: if the response brings a mesh within reach of a radar on another body, the
     * dwell fails while it runs and the Simulator is broken until the next setup(). A base that is
     * a seakeeping model with a shorter spin-up is refused when the pipeline is prepared
     * ("$.execution").
     */
    Seakeeping seakeeping{};
  };

  /**
   * What a platform does in the collection (the scenario's `platform`, or its `platforms` with
   * `radar.transmitter` and `radar.receivers`). One monostatic platform carries both antennas.
   * A transmitter and a receiver on two platforms make the radar bistatic: the transmit pattern
   * (antenna.transmit), its mounting and the transmit offset ride the transmitter's body, the
   * receive pattern (antenna.receive), its mounting and the receive array's offsets the
   * receiver's body, and each pose is taken in its own platform's attitude. Each pulse's
   * transmitter pose is taken at its transmit time and the receiver's at the window's reference
   * time, which is the same instant; an echo's delay is the range sum over c and its amplitude
   * the two-leg radar equation.
   */
  enum class PlatformRole : std::uint8_t {
    monostatic,   ///< transmits and receives
    transmitter,  ///< transmits only (bistatic, with one receiver platform)
    receiver      ///< receives only (bistatic, with one transmitter platform)
  };

  /**
   * One platform carrying radar equipment. Its trajectory's paths are "platforms[i].trajectory."
   * at setup() (i its index in SimulatorConfig::platforms); afterwards update_platform names the
   * monostatic platform's fields "platform." and a bistatic platform's
   * "platforms[i].trajectory.".
   */
  struct Platform {
    PlatformRole role = PlatformRole::monostatic;  ///< role in the collection
    std::int64_t entity_id = 1;                    ///< entity ID, at least 1; distinct
    PlatformTrajectory trajectory;                 ///< its motion
    /**
     * A motion model to move by instead of knots: an index into SimulatorConfig::motions of a
     * linear, track, oscillation or seakeeping model (a sampled one is refused: give the knots as
     * `trajectory`), with no knots in `trajectory` (invalid_argument, "platforms[i].motion").
     * The platform model is that model with this platform's entity ID; the motion model stays a
     * body as well. update_platform replaces it with knots (see Simulator::update_platform).
     */
    std::optional<std::size_t> motion{};
  };

  /**
   * Pulse timing and receive sampling of one dwell (the scenario's `radar` timing keys). The
   * dwell's pulses start at its epoch; it lasts `pulses` PRIs (the sum of the staggered
   * pattern's intervals over the pulses).
   *
   * Mode::fmcw reads prf_hz (the ramp rate: a sawtooth ramp every 1 / prf_hz, a triangle's
   * up/down pair every 2 / prf_hz on the authoring grid; see Ramp), pulses (the ramps), samples,
   * sample_rate_hz, sample_delay_s (the first ADC sample after each ramp's start, at least 0; the
   * last, sample_delay_s + (samples - 1) / sample_rate_hz, must come before the ramp ends,
   * invalid_argument at timing.samples), first_window (the first ramp ID; 0 is read as 1, the
   * scenario's FMCW default) and collection_id. It ignores jitter_seed and refuses transmission_ids
   * and history_pulses (invalid_argument: the ramp IDs are the transmission IDs, and
   * Ramp::history_ramps is the look-back), and a staggered pattern or jitter (not_supported).
   *
   * Mode::sar with SampleDomain::frequency reads prf_hz (or pulse_times_s), pulses, samples (the
   * frequency steps of each pulse), transmission_ids, first_window and collection_id; the
   * frequency step is SarCollection::frequency_step_hz. sample_rate_hz and sample_delay_s must
   * be 0 (invalid_argument: the scenario forbids them in domain fd, and 0 means absent), and a
   * staggered pattern and jitter are refused with not_supported (the stepped-frequency timeline
   * takes fixed-PRF or explicit times only); jitter_seed is ignored.
   */
  struct Timing {
    double prf_hz = 0;          ///< pulse repetition frequency, Hz, above 0; 0 with pri_pattern_s
    std::int64_t pulses = 0;    ///< receive windows (pulses) per dwell, 1 to 2^31-1
    std::int64_t samples = 0;   ///< samples per receive window, 1 to 2^31-1
    double sample_rate_hz = 0;  ///< receive sample rate, Hz, above 0
    double sample_delay_s = 0;  ///< first sample time after each pulse, s, finite
    std::int64_t history_pulses = 0;  ///< earlier pulses whose echoes reach each window, >= 0
    /**
     * One base transmission ID per pulse, each at least 1 and distinct; empty: 1 to `pulses`.
     * Each dwell offsets them (see "Dwell identity" at curf::Simulator).
     */
    std::span<const std::int64_t> transmission_ids;
    std::int64_t first_window = 0;  ///< index of the first receive window, >= 0
    /**
     * Collection ID of the first dwell after setup(), 1 to 2^63-2. Later dwells count on from
     * it; an update_timing() after the first dwell does not change the count. Every dwell
     * needs its successor's ID to fit, so 2^63-1 is refused with work_limit at setup(), and a
     * dwell whose ID would reach it at execute().
     */
    std::int64_t collection_id = 1;
    /**
     * Staggered PRI: the repeating pattern of 1 to 64 intervals, s, each above 0; empty:
     * fixed PRF. With a pattern, prf_hz must be 0 and history_pulses 0.
     */
    std::span<const double> pri_pattern_s;
    /// Pulse-time jitter bound, s, >= 0 and below half every PRI; 0 with history_pulses (see
    /// Simulator::setup).
    double jitter_bound_s = 0;
    std::int64_t jitter_seed = 0;  ///< seed of the pulse-jitter stream, >= 0
    /**
     * Explicit transmit times of the pulses, s after the dwell's start (the timeline's
     * pulse_times_s); empty: generated from prf_hz or pri_pattern_s. Every dwell repeats them
     * from its own start. With times: one per pulse (`pulses` equals the count), finite, the
     * first at or after 0, strictly increasing; prf_hz 0, no pri_pattern_s, no history pulses
     * and no jitter. The dwell lasts as the timeline's explicit times do: last + (t1 - t0) when
     * every interval is within 64 ulp of the first (two or more pulses), otherwise last +
     * sample_delay_s + samples / sample_rate_hz; that end, rounded to the nanosecond, must come
     * after the last pulse. In SampleDomain::frequency a pulse has no receive window, so the
     * times must be uniform in that sense (two or more pulses; otherwise not_supported,
     * "timing.pulse_times_s"). Pulse-Doppler and SAR only. Refusals: invalid_argument
     * ("timing.pulse_times_s[k]", "timing.pulses", "timing.prf_hz", "timing.pri_pattern_s",
     * "timing.pulse_times_s" for the end), not_supported with history pulses
     * ("timing.history_pulses"), jitter ("timing.jitter_bound_s") and in Mode::fmcw
     * ("timing.pulse_times_s").
     */
    std::span<const double> pulse_times_s{};
  };

  /**
   * Pulsed waveform families: the fast-time pulses, fmcw (refused) and ideal_fd (SAR in the
   * frequency domain only). SAR in the frequency domain takes every family except gaussian
   * (not_supported) and fmcw; the time domain every family except ideal_fd.
   */
  enum class WaveformFamily : std::uint8_t {
    lfm,          ///< linear FM pulse: duration_s, bandwidth_hz
    gaussian,     ///< Gaussian pulse: sigma_s, support_sigma
    rectangular,  ///< rectangular pulse: duration_s, support_origin_s
    barker13,     ///< Barker-13 code: chip_duration_s, support_origin_s
    phase_code,   ///< custom phase code: chips, chip_duration_s, support_origin_s
    barker,       ///< Barker code: chip_count, chip_duration_s, support_origin_s
    polyphase,    ///< polyphase code: code, chip_count, sequence_index, chip timing
    stepped_fm,   ///< stepped FM: sample_rate_hz, num_steps, step_duration_s, step frequencies
    /// Refused by setup() and update_waveform() with not_supported: FMCW is selected by
    /// SimulatorConfig::mode, not by the pulsed waveform's family.
    fmcw,
    /**
     * The ideal frequency-domain pulse: a unit spectrum with the declared energy
     * pulse_energy_s. SAR in the frequency domain only (Mode::sar with
     * SampleDomain::frequency); refused with not_supported in every other mode and domain.
     */
    ideal_fd
  };

  /** Polyphase code families. */
  enum class PolyphaseCode : std::uint8_t { frank, p1, p2, p3, p4, zadoff_chu };

  /**
   * The transmitter and its waveform (the scenario's `radar.carrier_hz`, `radar.peak_power_w`
   * and `radar.waveform`). The pipeline reads only the fields `family` names, and only those
   * are checked. Outside Mode::fmcw the Simulator keeps the fields `family` does not read at
   * their defaults, so a change to one of them is no change (see "Applying updates" at
   * curf::Simulator). Mode::fmcw transmits SimulatorConfig::ramp instead of a pulse: it reads
   * carrier_hz (the RF start frequency of every ramp), peak_power_w and tx_loss, refuses the
   * fmcw family as every mode does, and ignores the other fields.
   */
  struct Waveform {
    double carrier_hz = 0;                        ///< carrier frequency, Hz, in (0, 1e12]
    double peak_power_w = 1;                      ///< peak transmit power, W, in [0, FLT_MAX]
    double tx_loss = 1;                           ///< transmit loss, linear power ratio, >= 1
    WaveformFamily family = WaveformFamily::lfm;  ///< the waveform family
    double duration_s = 0;                        ///< lfm, rectangular: pulse length, s, above 0
    double bandwidth_hz = 0;      ///< lfm: swept bandwidth, Hz, finite; negative sweeps down
    double sigma_s = 0;           ///< gaussian: standard deviation, s, above 0
    double support_sigma = 0;     ///< gaussian: half support in sigmas, in (0, 8]
    double support_origin_s = 0;  ///< rectangular and codes: support start, s, finite
    double chip_duration_s = 0;   ///< codes: chip length, s, above 0
    /// phase_code: the chips [re, im], 1 or more, each of unit magnitude within 1e-12.
    std::span<const std::array<double, 2>> chips;
    std::int64_t chip_count = 0;  ///< barker: 2, 3, 4, 5, 7, 11 or 13; polyphase: 1 to 2^31-1
    PolyphaseCode code = PolyphaseCode::frank;  ///< polyphase: the code family
    std::int64_t sequence_index = 1;  ///< polyphase: Zadoff-Chu root (ignored by other codes)
    double sample_rate_hz = 0;        ///< stepped_fm: the waveform's own sample rate, Hz, above 0
    std::int64_t num_steps = 0;       ///< stepped_fm: frequency steps, >= 1
    double step_duration_s = 0;       ///< stepped_fm: step length, s, above 0
    double frequency_step_hz = 0;     ///< stepped_fm: step size, Hz, finite
    double start_frequency_hz = 0;    ///< stepped_fm: first step's offset, Hz, finite
    double frequency_offset_hz = 0;   ///< stepped_fm: offset of every step, Hz, finite
    /// barker, polyphase, stepped_fm: most bytes their setup tables may take, >= 0.
    std::int64_t maximum_setup_bytes = std::numeric_limits<std::int64_t>::max();
    /// ideal_fd: the declared energy of the unit-power pulse, s, finite and above 0 (the
    /// scenario's `pulse_energy`); it sets the receiver's noise bandwidth samples / energy.
    double pulse_energy_s = 0;
  };

  /** Antenna model types. */
  enum class AntennaType : std::uint8_t {
    isotropic,  ///< uniform gain, no mounting
    analytic,   ///< scalar gaussian, sinc or cos_n pattern
    polarized,  ///< isotropic, gaussian, sinc or cos_n pattern with a polarization
    table       ///< tabulated H and V field on an azimuth-elevation grid
  };

  /** Pattern families of analytic and polarized antennas (isotropic: polarized only). */
  enum class PatternFamily : std::uint8_t { gaussian, sinc, cos_n, isotropic };

  /**
   * Polarization kinds of a polarized antenna. rhc and lhc are the IEEE Std 145 senses:
   * [1, -j]/sqrt(2) and [1, j]/sqrt(2) on the pattern basis H = z x d, V = d x H (d outgoing).
   */
  enum class PolarizationKind : std::uint8_t { h, v, rhc, lhc, slant, explicit_jones };

  /** A polarized antenna's polarization. */
  struct Polarization {
    PolarizationKind kind = PolarizationKind::h;  ///< the kind
    double angle_rad = 0;                         ///< slant: angle from H toward V, rad, finite
    /// explicit_jones: the Jones vector [[H re, H im], [V re, V im]], finite and nonzero.
    std::array<std::array<double, 2>, 2> jones{{{1, 0}, {0, 0}}};
  };

  /**
   * A table antenna's field on an azimuth-elevation grid (coordinate system az_el, field unit
   * sqrt(gain), phase center at the body origin). The Simulator copies the grid at setup() and
   * update_antenna() (32 N M bytes of host memory per pattern) and hands it to the antenna
   * model as arrays, not through the pipeline tree. A table of N azimuth and M elevation nodes
   * takes 8 (N + M) + 16 N M bytes of Advanced::device_memory_budget_bytes for each antenna
   * that uses it.
   */
  struct AntennaTable {
    double reference_frequency_hz = 0;    ///< frequency of the table, Hz, in [1, 1e12]
    std::span<const double> azimuth_rad;  ///< 2 to 4096 strictly increasing nodes in [-pi, pi]
    std::span<const double>
        elevation_rad;  ///< 2 to 4096 strictly increasing nodes in [-pi/2, pi/2]
    /// @{
    /** H and V field [re, im], row-major [elevation][azimuth], components in [-1e6, 1e6]. */
    std::span<const std::array<double, 2>> field_h, field_v;
    /// @}
    /// @{
    /** Constant H and V field [re, im] outside the grid. */
    std::array<double, 2> outside_h{0, 0}, outside_v{0, 0};
    /// @}
  };

  /** One antenna pattern (the scenario's `radar.tx_antenna` or `radar.rx_antenna`). */
  /**
   * One antenna pattern (the scenario's `radar.tx_antenna` or `radar.rx_antenna`). The
   * pipeline reads only the fields `type` names (and, for analytic and polarized patterns,
   * those of `family` and the polarization `kind`), and only those are checked, apart from an
   * isotropic pattern's pattern_to_body, which must be the identity. The Simulator keeps the
   * other fields at their defaults, so a change to one of them is no change.
   */
  struct AntennaPattern {
    AntennaType type = AntennaType::isotropic;       ///< the model type
    PatternFamily family = PatternFamily::gaussian;  ///< analytic and polarized: the family
    double az_beamwidth_rad = 0;  ///< gaussian: full one-way half-power beamwidth, rad, above 0
    double el_beamwidth_rad = 0;  ///< gaussian: as az_beamwidth_rad, in elevation
    double az_null_rad = 0;       ///< sinc: first-null half angle, rad, above 0
    double el_null_rad = 0;       ///< sinc: as az_null_rad, in elevation
    double az_exponent = 0;       ///< cos_n: voltage exponent, >= 0
    double el_exponent = 0;       ///< cos_n: as az_exponent, in elevation
    double power_gain = 1;        ///< peak gain, linear power ratio, >= 0 (table: at most 1e12)
    /// Pattern-to-body mounting quaternion [w, x, y, z] (not for isotropic).
    std::array<double, 4> pattern_to_body{1, 0, 0, 0};
    Polarization polarization;  ///< polarized: the polarization
    AntennaTable table;         ///< table: the tabulated field
  };

  /**
   * A receive array: one output channel per receive element. The transmit antennas are one
   * element (tx_offset_body_m, or the body origin) or, in Mode::fmcw only, several that take
   * turns ramp by ramp (tx_offsets_body_m with Ramp::tx_sequence: TDM-MIMO); giving both is
   * refused with invalid_argument, and several outside Mode::fmcw with not_supported (path
   * "antenna.array.tx_offsets_body_m").
   */
  struct ReceiveArray {
    /// Body-frame receive element offsets, m: 1 to 64 rows, one channel each.
    std::span<const std::array<double, 3>> rx_offsets_body_m;
    /// Body-frame offset of the one transmit element, m; absent: the body origin.
    std::optional<std::array<double, 3>> tx_offset_body_m;
    /**
     * Body-frame offsets of the transmit antennas, m: 1 to 64 rows (the scenario's
     * `radar.array.tx_offsets_body_m`); empty: tx_offset_body_m applies. Antenna i is row i;
     * Ramp::tx_sequence names the antenna of each ramp, and every row must be named.
     */
    std::span<const std::array<double, 3>> tx_offsets_body_m;
  };

  /** Antennas and their mounting (the scenario's antenna keys of `radar`). */
  struct Antenna {
    AntennaPattern transmit;            ///< transmit pattern
    AntennaPattern receive;             ///< receive pattern
    std::optional<ReceiveArray> array;  ///< receive array; absent: one channel
    /**
     * Nominal receive Jones vector [[H re, H im], [V re, V im]]; absent: derived from the
     * antennas. Required with a table antenna; refused when both antennas are scalar.
     */
    std::optional<std::array<std::array<double, 2>, 2>> nominal_rx_jones;
  };

  /** Sensitivity time control (needs the receiver hardware effects). */
  struct Stc {
    double range_m = 0;              ///< range where the attenuation ends, m, above 0
    double exponent = 4;             ///< range exponent, above 0
    double max_attenuation_db = 60;  ///< attenuation ceiling, dB, >= 0
  };

  /** Receiver noise modes. */
  enum class NoiseMode : std::uint8_t {
    off,       ///< system loss only, no noise
    hardware,  ///< thermal noise k T F B
    rms        ///< noise of a given complex RMS
  };

  /** System loss and receiver noise (the scenario's `system_loss` and `noise`). */
  struct Noise {
    NoiseMode mode = NoiseMode::hardware;  ///< the noise mode
    double system_loss = 1;                ///< system loss, linear power ratio, >= 1
    double temperature_k = 290;            ///< hardware: noise temperature, K, >= 0
    double noise_factor = 1;               ///< hardware: noise factor, linear, >= 1
    /// hardware: noise bandwidth, Hz, above 0; absent: the sample rate.
    std::optional<double> bandwidth_hz;
    double rms_sqrt_w = 0;  ///< rms: complex RMS, sqrt(W), >= 0
  };

  /** Residual phase error modes. */
  enum class PhaseErrorMode : std::uint8_t { polynomial, table };

  /** Residual receive phase error per transmission. */
  struct PhaseError {
    PhaseErrorMode mode = PhaseErrorMode::polynomial;  ///< the mode
    double quadratic_rad = 0;           ///< polynomial: quadratic coefficient, rad, finite
    double cubic_rad = 0;               ///< polynomial: cubic coefficient, rad, finite
    std::span<const double> phase_rad;  ///< table: one phase per pulse, rad, finite
    std::string_view source_id;         ///< table: source label, 1 to 63 bytes
  };

  /** Receiver filter families. */
  enum class FilterFamily : std::uint8_t { butterworth, chebyshev1, bessel };

  /** Receiver filter (needs the receiver hardware effects). */
  struct Filter {
    FilterFamily family = FilterFamily::butterworth;  ///< the family
    std::int64_t order = 5;                           ///< filter order, 1 to 10
    std::optional<double> cutoff_hz;  ///< cutoff, Hz, below half the sample rate; absent: 0.45 fs
    std::optional<double> ripple_db;  ///< chebyshev1 passband ripple, dB, above 0; absent: 0.5
    bool compensate_delay = true;     ///< remove the filter's group delay
  };

  /** IQ gain and quadrature imbalance. */
  struct IqImbalance {
    double gain_i = 1;  ///< I rail gain, linear voltage, in [FLT_MIN, FLT_MAX] (a normal float)
    double gain_q = 1;  ///< Q rail gain, linear voltage, in [FLT_MIN, FLT_MAX] (a normal float)
    double quadrature_error_rad = 0;  ///< quadrature error, rad, finite
  };

  /** Analog-to-digital converter (needs the receiver hardware effects). */
  struct Adc {
    std::int64_t bits = 14;  ///< resolution, 2 to 24
    /// @{
    /**
     * At most one scale: noise_lsb (receiver noise RMS in LSB, above 0), headroom_db (above 0)
     * or full_scale_sqrt_w (full scale, sqrt(W), above 0); none: 4 LSB of noise.
     */
    std::optional<double> noise_lsb, headroom_db, full_scale_sqrt_w;
    /// @}
  };

  /** A fixed complex correction applied to every sample. */
  struct Correction {
    std::array<double, 2> coefficient{1, 0};  ///< [re, im], finite and nonzero
    std::string_view id;                      ///< label, 1 to 63 bytes
  };

  /**
   * The receive chain (the scenario's `radar.receiver`). Each present effect is applied in
   * this member order: gate, STC, system loss and noise, phase error, filter, gain, IQ
   * imbalance, DC offset, ADC, correction, blanking.
   */
  struct Receiver {
    std::optional<std::array<double, 2>> gate_s;  ///< receive gate [begin, end), s from window
    std::optional<Stc> stc;                       ///< sensitivity time control
    std::optional<Noise> noise;                   ///< system loss and noise
    std::optional<PhaseError> phase_error;        ///< residual phase error
    std::optional<Filter> filter;                 ///< receiver filter
    /// Receiver gain, linear voltage: a normal single-precision value, in [FLT_MIN, FLT_MAX].
    std::optional<double> gain;
    std::optional<IqImbalance> iq;                   ///< IQ imbalance
    std::optional<std::array<double, 2>> dc_sqrt_w;  ///< DC offset [I, Q], sqrt(W), finite
    std::optional<Adc> adc;                          ///< analog-to-digital converter
    std::optional<Correction> correction;            ///< complex correction
    /// Blanking intervals [begin, end), s from the window reference, sorted and disjoint.
    std::span<const std::array<double, 2>> blanks_s;
  };

  /**
   * One beam pointing direction in the body frame of the platform that carries the antenna.
   * Each antenna side has its own beam (Simulator::update_beam(sim::AntennaSide, ...)); the
   * one-argument Simulator::update_beam gives both sides the same angles. A beam rotates its
   * side's configured antenna pattern: the steered pattern_to_body is R_z(azimuth)
   * R_y(-elevation) times the configured one, so a pattern whose boresight (pattern +x) the
   * mounting puts at body direction d points at R_z(azimuth) R_y(-elevation) d; with the
   * identity mounting that is (cos el cos az, cos el sin az, sin el). Isotropic patterns ignore
   * it. A steered analytic pattern that the rotation pitches or rolls becomes polarized
   * (docs/reference/simulation/plugins/simulation.md), which refuses synthesis.direct_path; in the
   * bistatic geometry such a beam is refused with not_supported by execute() (path
   * "beam.transmit.elevation_rad" or "beam.receive.elevation_rad" for a side set by
   * update_beam(side, beam), and "beam.elevation_rad" for one set by the one-argument update_beam),
   * and by setup() for one in SimulatorConfig::beam (the side's path), since the bistatic scatter
   * stage takes scalar patterns only. Every nonzero elevation of an analytic pattern does that.
   */
  struct Beam {
    double azimuth_rad = 0;    ///< azimuth from +x toward +y, rad, finite
    double elevation_rad = 0;  ///< elevation toward +z, rad, finite
  };

  /**
   * The beam of each antenna side at setup() (SimulatorConfig::beam): each rotates its side's
   * configured pattern from the antenna's mounting, as sim::Beam describes. The default steers
   * neither side. A later Simulator::update_beam replaces a side's beam (it rotates the
   * configured pattern, not this steered one).
   */
  struct Beams {
    Beam transmit;  ///< antenna.transmit's beam ("beam.transmit.azimuth_rad", ...)
    Beam receive;   ///< antenna.receive's beam ("beam.receive.azimuth_rad", ...)
  };

  /** The antenna a beam steers: the transmit or the receive pattern. */
  enum class AntennaSide : std::uint8_t {
    transmit,  ///< antenna.transmit, on the monostatic platform or the transmitter
    receive    ///< antenna.receive, on the monostatic platform or the receiver
  };

  /**
   * Scene capacities and settings. Target and knot updates within the capacities can be
   * applied to the prepared pipeline in place (the Simulator class comment lists what else
   * rebuilds); a larger update rebuilds it with the capacity raised to the larger of the need
   * and twice the old value.
   */
  struct SceneOptions {
    /// Target slots of the pipeline's scene, >= 0.
    std::int64_t max_targets = 0;
    /**
     * Knots reserved per trajectory, >= 0: the knot capacity of the targets' shared knot grid
     * and of each platform's trajectory (at least 1 in the pipeline).
     */
    std::int64_t max_knots = 0;
    std::int64_t rcs_seed = 42;  ///< seed of the Swerling RCS draws, >= 0
  };

  /** Propagation model types. */
  enum class PropagationType : std::uint8_t {
    vacuum,        ///< free space
    constant_loss  ///< free space with a constant power loss
  };

  /** The propagation model (the scenario's `radar.propagation`). */
  struct Propagation {
    PropagationType type = PropagationType::vacuum;  ///< the model
    double one_way_power_loss = 1;  ///< constant_loss: loss on each leg, linear power ratio, >= 1
  };

  /** Fractional delay sampling of synthesis. */
  enum class DelaySampling : std::uint8_t {
    automatic,  ///< the synthesis default (analytic fractional delay)
    analytic_fractional,
    integer_sample_hold
  };

  /** Motion within one pulse in synthesis. */
  enum class PulseMotion : std::uint8_t { stop_and_hop, intra_pulse_velocity };

  /** Echo synthesis options (the scenario's `radar.synthesis`). */
  struct Synthesis {
    DelaySampling delay_sampling = DelaySampling::automatic;  ///< delay sampling
    PulseMotion motion = PulseMotion::stop_and_hop;           ///< motion within a pulse
    bool direct_path = false;  ///< add the direct transmit-to-receive path (scalar antennas)
  };

  /** Run plumbing; every default is the scenario file's default. */
  struct Advanced {
    /// Run random-number key (receiver noise and other draws), two 64-bit words.
    std::array<std::uint64_t, 2> rng{0x672fd13a5ac2114fULL, 0x08bb6c7399fc3bfdULL};
    /// Device memory budget of the pipeline, bytes, at least 1; it also bounds block planning.
    std::int64_t device_memory_budget_bytes = 268435456;
    std::int64_t pinned_budget_bytes = 33554432;  ///< pinned host memory budget, bytes, >= 1
    std::int64_t host_budget_bytes = 33554432;    ///< host memory budget, bytes, >= 1
    /// Logical CUDA device; only 0 is supported (choose the GPU with CUDA_VISIBLE_DEVICES).
    std::int32_t device_index = 0;
    /**
     * Pulses per block, 0 to 512 and at most setup()'s timing.pulses; 0 lets the memory
     * planner choose. With history_pulses the blocks are not planned and 0 means min(pulses,
     * 512). It is an upper bound: a later dwell shorter than it runs as one block of its
     * pulses (with a sea, whose clutter reads the block size as given, a dwell with fewer
     * pulses is refused instead); a pipeline rebuilt for such a dwell keeps blocks of at most
     * its pulses for later, longer dwells applied in place (the same bytes, in more blocks).
     */
    std::int64_t pulses_per_block = 0;
    std::int64_t radar_id = 7;  ///< receiver and transmitter ID, 0 to 2^32-1
    Propagation propagation;    ///< propagation model
    Synthesis synthesis;        ///< synthesis options
  };

  /** FMCW sweep shapes (the scenario's `radar.ramp.sweep`). */
  enum class Sweep : std::uint8_t {
    up,       ///< sawtooth ramps sweeping up: slope_hz_per_s above 0
    down,     ///< sawtooth ramps sweeping down: slope_hz_per_s below 0
    triangle  ///< up/down pairs sampled on author_sample_rate_hz: slope_hz_per_s above 0
  };

  /**
   * The FMCW ramps (the scenario's `radar.ramp`), read when SimulatorConfig::mode is fmcw and
   * ignored otherwise; setup() is the only way to change it. Ramp i of a dwell (counted from 0)
   * starts at origin_s + i / Timing::prf_hz after the dwell's start for a sawtooth (up or down),
   * and a triangle's pair j at origin_s + j P, its down ramp L later, where L is duration_s
   * and P is 2 / Timing::prf_hz: prf_hz is the ramp rate for both sweeps, so a triangle with
   * prf_hz = 1 / L runs its pairs back to back. A triangle is drawn on its authoring grid (the
   * ramp generator's clock): duration_s and 1 / prf_hz must each be a whole number of samples
   * of author_sample_rate_hz, to rounding error, or setup() refuses them (invalid_argument at
   * ramp.duration_s or timing.prf_hz) rather than rounding them. The ranges are those the
   * scenario and the FMCW models check; the
   * refusals name the field (as "ramp.slope_hz_per_s"). Times are as the dechirped timeline
   * computes them: origin_s + i x (1 / prf_hz) and origin_s + j x P in double precision.
   */
  struct Ramp {
    double duration_s = 0;  ///< nominal ramp duration T, s, finite and above 0
    /**
     * Signed sweep slope, Hz/s (bandwidth slope * T): above 0 for up and triangle, below 0 for
     * down. A triangle needs slope * T, and its last sampled up frequency, at most half the
     * author_sample_rate_hz.
     */
    double slope_hz_per_s = 0;
    Sweep sweep = Sweep::up;  ///< the sweep shape
    /// Triangle: the authoring sample rate, Hz, finite and above 0, with duration_s and
    /// 1 / Timing::prf_hz whole numbers of its samples; up and down: 0.
    double author_sample_rate_hz = 0;
    /**
     * Start of the dwell's first ramp after the dwell's start, s, finite; any value the
     * scenario accepts, negative ones included (the ramps then start before the dwell, and the
     * dwell lasts the ramps' span without the origin; see NextDwell::duration_s).
     */
    double origin_s = 0;
    /**
     * Earlier ramps of the same dwell whose echoes reach each ramp's samples, 0 to 2^31-1. A dwell
     * hears no ramp of the previous dwell. A split dwell carries the required transmit rows
     * into each block. Every ramp's samples must end by the next ramp's start.
     */
    std::int64_t history_ramps = 0;
    /**
     * TDM-MIMO: the transmit antenna of each ramp, ramp i (counted from the dwell's first)
     * transmitting from antenna tx_sequence[i mod length], an index into
     * ReceiveArray::tx_offsets_body_m (0 for the single transmit element). 1 to 4096 entries,
     * Timing::pulses a whole number of repetitions, every antenna named. Empty: antenna 0 for
     * every ramp.
     */
    std::span<const std::int64_t> tx_sequence;
    /**
     * DDM codes in transmit antenna order. Supply either linear offsets in cycles per
     * chirp (sawtooth) or per pair (triangle), or a TX-major table of phase angles
     * in radians with one entry per chirp or pair. Both ramps of a pair share a code.
     * Optional initial phases in radians apply to linear offsets only.
     * Both code inputs empty leaves DDM disabled. DDM excludes tx_sequence.
     */
    std::span<const double> ddm_doppler_offsets, ddm_initial_phase_rad, ddm_phase_codes_rad;
  };

  /**
   * The radar mode (the scenario's `mode`): pulse_doppler and fmcw in the time domain, sar in
   * the time and frequency domains.
   */
  enum class Mode : std::uint8_t {
    pulse_doppler,  ///< pulsed radar, fixed or staggered PRI (scenario `pd`)
    /**
     * FMCW ramps, dechirped (scenario `fmcw`): SimulatorConfig::ramp gives the ramps, and the
     * output's pulse axis holds the ramps and its sample axis the ADC samples of the beat
     * signal (see curf::Simulator, "FMCW").
     */
    fmcw,
    /**
     * SAR collection (scenario `sar`): the pulse-Doppler radar without a receive array and
     * without history pulses, whose dwell is one phase history: fast-time samples in the time
     * domain, stepped-frequency samples in the frequency domain (SimulatorConfig::sar); see
     * sim::SarDescription.
     */
    sar
  };

  /**
   * The sample domain of the collection (the scenario's `domain`). The scenario allows
   * frequency with SAR only, so setup() refuses frequency with any other mode with
   * invalid_argument (last_error().path "domain").
   */
  enum class SampleDomain : std::uint8_t {
    time,      ///< fast-time samples (scenario `td`)
    frequency  ///< stepped-frequency samples (scenario `fd`), Mode::sar only
  };

  /**
   * SAR in the frequency domain (the scenario's `radar.frequency_step_hz` and its
   * `processing.image.center_m` and `delay_support_s`), read with Mode::sar and
   * SampleDomain::frequency only and ignored otherwise; set by setup() only. Pulse p is sampled
   * at the RF frequencies f_k = carrier_hz - (samples - 1) / 2 x frequency_step_hz + k x
   * frequency_step_hz, k = 0 to timing.samples - 1, and its phase is referenced to the scene
   * reference point (see sim::SarDescription). Refusals: invalid_argument at the field.
   */
  struct SarCollection {
    /// The scene reference point every pulse is referenced to, scene frame, m, finite.
    std::array<double, 3> scene_reference_m{0, 0, 0};
    /**
     * The two-way delay support [earliest, latest] around the scene reference point that every
     * target's differential delay must stay in at every pulse, s, finite, earliest <= latest. A
     * dwell without targets declares [0, 0] instead (the pipeline requires a zero support of a
     * source without scatterers), which sim::SarDescription::delay_support_s reports.
     */
    std::array<double, 2> delay_support_s{-1.0e-6, 1.0e-6};
    /**
     * The frequency step, Hz, finite and above 0, with a first frequency carrier_hz -
     * (samples - 1) / 2 x frequency_step_hz above 0 and a last frequency that is finite
     * (checked with the waveform and the timing, so an update of either is checked again).
     */
    double frequency_step_hz = 0;
  };

  /** The shape of a land clutter region (the scenario's `clutter.regions[i].shape`). */
  enum class ClutterShapeKind : std::uint8_t {
    annulus,  ///< an annular sector about a center (ClutterShape::annulus)
    polygon   ///< a simple polygon (ClutterShape::polygon)
  };

  /** An annular sector on the ground plane z = 0 (the scenario's `shape.annulus`). */
  struct ClutterAnnulus {
    std::array<double, 2> center_m{0, 0};  ///< [x, y], m, within 1e9 m of the origin
    std::array<double, 2> range_m{0, 0};  ///< [min, max] about the center, m, 0 <= min < max <= 1e9
    /**
     * [min, max] counterclockwise from +x, degrees: 0 < max - min <= 360 and |min| <= 1e6 (it may
     * wrap); absent: the full circle.
     */
    std::optional<std::array<double, 2>> azimuth_deg;
  };

  /** Where a land clutter region lies (the scenario's `shape`, one of annulus or polygon). */
  struct ClutterShape {
    ClutterShapeKind kind = ClutterShapeKind::annulus;  ///< which of the two is read
    ClutterAnnulus annulus;                             ///< read when kind is annulus
    /**
     * Read when kind is polygon: 3 to 1024 [x, y] vertices, m, within 1e9 m of the origin; the
     * polygon must be simple with a nonzero area and no repeated consecutive vertex.
     */
    std::span<const std::array<double, 2>> polygon;
  };

  /** Terrain presets of the land clutter model (the scenario's `terrain` preset names). */
  enum class ClutterTerrainPreset : std::uint8_t {
    urban,
    mountains,
    forest_high_relief,
    forest_low_relief,
    agricultural_high_relief,
    agricultural_moderate_relief,
    agricultural_low_relief,
    desert_marsh_grassland
  };

  /** How a land clutter region's mean reflectivity is given. */
  enum class ClutterTerrainKind : std::uint8_t {
    preset,       ///< a terrain preset (ClutterTerrain::preset), carriers 30 MHz to 12 GHz
    gamma,        ///< sigma0 = gamma sin(grazing) at every carrier (ClutterTerrain::gamma_db)
    sigma0_table  ///< sigma0 against grazing angle (ClutterTerrain::sigma0_table)
  };

  /** A user sigma0 table: sigma0_db[k] at grazing_deg[k], linear in dB between nodes. */
  struct Sigma0Table {
    /// 2 to 64 grazing angles, degrees, finite, strictly increasing, within [0, 90].
    std::span<const double> grazing_deg;
    std::span<const double> sigma0_db;  ///< sigma0 at each angle, dB, finite; as many as angles
  };

  /** A region's mean reflectivity (the scenario's `terrain`). */
  struct ClutterTerrain {
    ClutterTerrainKind kind = ClutterTerrainKind::preset;       ///< which value is read
    ClutterTerrainPreset preset = ClutterTerrainPreset::urban;  ///< read when kind is preset
    double gamma_db = 0;                                        ///< read when kind is gamma; finite
    Sigma0Table sigma0_table;                                   ///< read when kind is sigma0_table
  };

  /** Amplitude statistics families of land clutter (the scenario's `distribution.family`). */
  enum class ClutterFamily : std::uint8_t { k, weibull, lognormal, rayleigh };

  /** A region's amplitude statistics (the scenario's `distribution`). */
  struct ClutterDistribution {
    ClutterFamily family = ClutterFamily::k;  ///< the family
    /**
     * Its shape: k 0.05 to 1000, weibull 0.1 to 50, lognormal 0.01 to 8; rayleigh ignores it
     * (the scenario writes no shape for rayleigh).
     */
    double shape = 1;
  };

  /** One land clutter region (the scenario's `clutter.regions[i]`). */
  struct ClutterRegion {
    ClutterShape shape;      ///< where it lies on the ground plane z = 0
    ClutterTerrain terrain;  ///< its mean reflectivity
    /// Its amplitude statistics; absent: the model's default (K with shape 1).
    std::optional<ClutterDistribution> distribution;
    /**
     * Wind speed of the internal motion, m/s: 0 (off, the scenario's `off`) or 0.44704 to 26.8224;
     * on only at carriers of 30 MHz to 12 GHz.
     */
    double wind_mps = 0;
    /**
     * Patch spacing, m, above 0 and at most 1e5; absent: automatic, c / (2 B) for the waveform's
     * bandwidth B (the scenario's `auto`), which needs B above 0 (no rectangular waveform).
     */
    std::optional<double> patch_spacing_m;
    std::int64_t seed = 0;  ///< seed of the region's keyed draws, >= 0
  };

  /**
   * Land clutter (the scenario's `clutter` section; model curf.land_clutter.clutter): ground
   * regions whose patch centers, on a square lattice of each region's spacing, scatter the
   * radar's pulses (Mode::pulse_doppler and Mode::fmcw). See curf::Simulator, "Land
   * clutter", and docs/reference/simulation/simulator-config.md.
   */
  struct LandClutter {
    /**
     * Patch capacity, 1 to 2^31-1: the most patches all regions may hold together; a larger
     * patch count is refused at the region that exceeds it ("clutter.regions[i]").
     */
    std::int64_t max_patches = 100000;
    std::span<const ClutterRegion> regions;  ///< 1 to 256 regions
  };

  /** Presets of the terrain surface (the scenario's `terrain.surface.preset`). */
  enum class SurfacePreset : std::uint8_t { flat_farmland, rolling_mixed, hilly_forest };

  /** Relief styles of the terrain surface (the scenario's `terrain.surface.terrain.style`). */
  enum class ReliefStyle : std::uint8_t { flat, rolling, hilly };

  /**
   * The surface's relief (the scenario's `terrain.surface.terrain`). Each absent field takes the
   * value of the style (and the style the preset's); the model refuses an elevation range outside
   * (0, 2000] m, a roughness outside [2, 8] and a roll-off length at or below 0.
   */
  struct Relief {
    std::optional<ReliefStyle> style;         ///< absent: the preset's style
    std::optional<double> elevation_range_m;  ///< generated elevation span, m
    std::optional<double> roughness;          ///< spectral exponent beta, 1
    std::optional<double> rolloff_length_m;   ///< spectral roll-off length, m
  };

  /**
   * Land-cover fractions (the scenario's `terrain.surface.land_cover.fractions`): every class,
   * each in [0, 1], summing to 1 within 1e-6.
   */
  struct LandCoverFractions {
    double bare_soil = 0, grass = 0, crop = 0, shrub = 0, forest_broadleaf = 0, forest_conifer = 0,
           water = 0, road = 0;
  };

  /** Hedgerows (the scenario's `terrain.surface.land_cover.hedgerows`); absent: the preset's. */
  struct Hedgerows {
    std::optional<bool> enabled;
    std::optional<double> gap_fraction;  ///< [0, 1]
  };

  /**
   * The surface's land cover (the scenario's `terrain.surface.land_cover`); each absent field
   * takes the preset's value. Ranges as docs/reference/simulation/plugins/terrain.md gives them.
   */
  struct SurfaceCover {
    std::optional<LandCoverFractions> fractions;
    std::optional<double> parcel_size_m;           ///< > 0, m
    std::optional<double> road_width_m;            ///< > 0, m
    std::optional<double> forest_clumping;         ///< [0, 1]
    std::optional<double> terrain_preference;      ///< [0, 1]
    std::optional<double> isolated_trees_per_km2;  ///< [0, 10000]
    std::optional<double> stand_spacing;           ///< (0, 4]
    std::optional<double> height_correlation_m;    ///< > 0, m
    Hedgerows hedgerows;
    std::optional<bool> riparian, river;
  };

  /**
   * Soil statistics of the surface (the scenario's `terrain.surface.soil`); each absent field
   * takes the model's default (the value after "absent:").
   */
  struct Soil {
    std::optional<double> moisture_mean;   ///< m^3/m^3, [0.09, 0.31]; absent: 0.2
    std::optional<double> valley_wetness;  ///< [0, 1]; absent: 0.5
    /// [low, high] rms height, m, 0.0025 <= low <= high <= 0.029; absent: [0.005, 0.02].
    std::optional<std::array<double, 2>> rms_height_m;
    /// [low, high] correlation length, m, 0.013 <= low <= high <= 0.097; absent: [0.02, 0.08].
    std::optional<std::array<double, 2>> correlation_length_m;
  };

  /**
   * Foliage spread of the vegetation (the scenario's `templates.foliage_variation`); each absent
   * field takes the model's default.
   */
  struct FoliageVariation {
    std::optional<double> tree_db;        ///< per tree, dB, [0, 10]; absent: 3.5
    std::optional<double> clump_db;       ///< per clump, dB, [0, 10]; absent: 2
    std::optional<double> clump_scale_m;  ///< clump size, m, [0.25, 10]; absent: 1
  };

  /**
   * Vegetation templates (the scenario's `terrain.surface.templates`); each absent field takes
   * the model's default.
   */
  struct VegetationTemplates {
    std::optional<bool> variations;     ///< absent: true
    std::optional<double> crown_scale;  ///< factor on the crown diameter, [0.5, 2.5]; absent: 1
    FoliageVariation foliage_variation;
  };

  /**
   * The terrain surface (the scenario's `terrain.surface`; model curf.terrain.surface): a
   * rectangle of raster layers (elevation, land cover, canopy, soil) that the model generates on
   * the GPU from `seed` when the pipeline is prepared, or partly imports from `layers_import`.
   * Its layers take 38 bytes per cell of device memory outside
   * Advanced::device_memory_budget_bytes (see "Terrain" at curf::Simulator).
   */
  struct TerrainSurface {
    std::int64_t seed = 1;                         ///< generator seed, >= 0
    std::array<double, 2> origin_m{-1000, -1000};  ///< lower-left corner [x, y], m, finite
    /// Extent [x, y], m, each in [1, 2000] and a whole number of spacing_m cells.
    std::array<double, 2> extent_m{2000, 2000};
    double spacing_m = 0.5;  ///< layer cell, m, [0.25, 1]
    SurfacePreset preset = SurfacePreset::rolling_mixed;
    Relief terrain;  ///< the relief (the model's key `terrain`)
    SurfaceCover land_cover;
    Soil soil;
    VegetationTemplates templates;
    /**
     * A directory of layers to import (read at every pipeline build), or empty
     * to generate every layer. It must hold the manifest layers.json, and every file the
     * manifest lists must be a readable regular file: setup() and execute() check both
     * (invalid_argument, "terrain.surface.layers_import"). The model checks the grid and the
     * values when the pipeline is prepared.
     */
    std::string_view layers_import;
  };

  /** The clutter region (the scenario's `terrain.clutter.region`). */
  struct TerrainRegion {
    std::array<double, 2> origin_m{0, 0};  ///< lower-left corner [x, y], m
    std::array<double, 2> extent_m{0, 0};  ///< extent [x, y], m, each above 0
  };

  /** The clutter's component switches (the scenario's `terrain.clutter.components`). */
  struct TerrainComponents {
    bool ground = true, canopy = true, trunk = true, shadow = true, motion = true;
  };

  /**
   * Terrain clutter (the scenario's `terrain.clutter`; model curf.terrain.clutter): diagonal
   * HH/VV carriers of the surface's ground, canopy layers and trunks inside `region`, with
   * terrain and crown shadow, speckle and Billingsley wind motion. Ranges as
   * docs/reference/simulation/plugins/terrain.md gives them.
   */
  struct TerrainClutter {
    std::int64_t seed = 1;  ///< seed of the speckle, canopy dither and motion draws, >= 0
    /// The region: inside the surface and on its layer grid, a whole number of patches.
    TerrainRegion region;
    /// Patch spacing, m: the layer spacing divided by a whole number; absent: automatic.
    std::optional<double> patch_spacing_m;
    std::int32_t canopy_layers = 2;  ///< 1 to 8
    TerrainComponents components;
    double wind_mps = 4;  ///< 2 to 20
    /// Horizon test interval, ns, >= 0 (0: every pulse); absent: automatic.
    std::optional<std::int64_t> visibility_interval_ns;
    /**
     * Footprint culling radius about each window's scene reference point, m, above 0; absent:
     * no culling. SampleDomain::frequency only (not_supported in the time domain, whose blocks
     * carry no scene reference point).
     */
    std::optional<double> footprint_radius_m;
    std::int64_t max_tile_carriers = 4194304;  ///< largest sub-batch, carriers, >= 1
    std::optional<std::int64_t> max_trunks;    ///< trunk capacity, >= 0; absent: automatic
    /**
     * Most transmit rows (pulses) in one block, 1 to 2^20. The Simulator plans blocks of at most
     * this many pulses, and refuses a larger Advanced::pulses_per_block.
     */
    std::int64_t max_block_rows = 16;
  };

  /** How a terrain object stands on the surface (the scenario's `terrain.objects.<name>.mode`). */
  enum class ObjectMode : std::uint8_t {
    upright,  ///< vertical, its base at the lowest terrain under its footprint
    conform   ///< pitched and rolled to the plane fitted to the terrain under its footprint
  };

  /**
   * One object standing on the terrain surface (the scenario's `terrain.objects.<name>`; model
   * curf.terrain.placement): a static pose that a sim::Mesh can ride (Mesh::placement) and,
   * with `shadow`, a box of its footprint and height that shadows the terrain clutter. Ranges as
   * docs/reference/simulation/plugins/terrain.md gives them; the footprint's corners must lie on
   * the surface's layers (checked when the pipeline is prepared). Each absent value takes the
   * model's default and is not written. The Simulator gives the objects their entity IDs.
   */
  struct TerrainObject {
    std::array<double, 2> position_m{0, 0};   ///< footprint center [x, y], m, finite
    std::optional<double> heading_deg;        ///< azimuth of body x, deg, finite; absent: 0
    std::optional<ObjectMode> mode;           ///< absent: upright
    std::array<double, 2> footprint_m{0, 0};  ///< [length, width], m, each above 0
    double height_m = 0;                      ///< top above the base, m, above 0
    std::optional<double> base_offset_m;      ///< added to the base height, m; absent: 0
    /**
     * Whether the terrain clutter binds the object (its `objects` slot), which shadows the
     * clutter behind its box. An object without it must place a mesh.
     */
    bool shadow = true;
  };

  /**
   * Terrain and vegetation (the scenario's `terrain: {surface, clutter, objects}`): the surface,
   * its clutter, scattering in the radar's scatter stage after the point targets, and the objects
   * standing on it. Mode::sar only (both domains), in the monostatic geometry. See "Terrain" at
   * curf::Simulator and docs/reference/simulation/simulator-config.md.
   */
  struct Terrain {
    TerrainSurface surface;
    TerrainClutter clutter;
    /**
     * The objects on the surface (the scenario's `terrain.objects`, object i named `o<i>`); empty:
     * none. Built in every build; a mesh on an object needs the complex scene (see sim::Mesh).
     */
    std::span<const TerrainObject> objects{};
  };

  /**
   * Replacements for the sea state's preset values (the scenario's `sea.surface.overrides`);
   * each absent value keeps the preset's. Ranges as
   * docs/reference/simulation/plugins/ocean_surface.md gives them.
   */
  struct SeaOverrides {
    std::optional<double> hs_m;             ///< significant wave height, m, (0, 30]
    std::optional<double> tp_s;             ///< peak period, s, [1, 30]
    std::optional<double> gamma;            ///< JONSWAP peak enhancement, [1, 10]
    std::optional<double> spreading_s_max;  ///< peak cos-2s spreading exponent, [1, 100]
    /// Wind speed U10, m/s, [0, 60]; with the sea clutter the wind must be above 0.
    std::optional<double> wind_speed_mps;
  };

  /**
   * The scene area the sea covers without visible repetition (the scenario's
   * `sea.surface.region`); each absent value takes the model's default.
   */
  struct SeaRegion {
    std::optional<std::array<double, 2>> center_m;  ///< [x, y], m, finite; absent: [0, 0]
    /// [x, y], m, each in (0, 100000]; absent: [2000, 2000].
    std::optional<std::array<double, 2>> extent_m;
    std::optional<double> spacing_m;  ///< finest raster spacing, m, (0, 100]; absent: 0.25
  };

  /** One explicit FFT tile of the sea's cascade (the scenario's `sea.surface.cascade[i]`). */
  struct SeaTile {
    double size_m = 0;   ///< tile period, m, finite and above 0
    std::int32_t n = 0;  ///< samples per side, even, 16 to 4096
  };

  /** The sea's second-order (bound) waves (the scenario's `sea.surface.second_order`). */
  struct SeaSecondOrder {
    std::optional<bool> enabled;       ///< absent: true
    std::optional<std::int32_t> rank;  ///< terms per kernel, 1 to 64; absent: 8
  };

  /**
   * The ocean surface (the scenario's `sea.surface`; model curf.ocean_surface.sea): a
   * deep-water JONSWAP sea from a sea-state preset and overrides, with choppy waves and a uniform
   * current, generated on the GPU when the pipeline is prepared. Every absent value takes the
   * model's default and is not written, as a scenario that omits the key. Ranges as
   * docs/reference/simulation/plugins/ocean_surface.md gives them. Its device memory (up to
   * max_device_bytes) is outside Advanced::device_memory_budget_bytes (see "Sea" at
   * curf::Simulator).
   */
  struct OceanSurface {
    std::optional<std::int64_t> seed;       ///< realization seed, >= 0; absent: 0
    std::optional<std::int32_t> sea_state;  ///< 0 to 9; absent: 3
    /// Direction the waves travel toward, degrees counterclockwise from +x; absent: 0.
    std::optional<double> direction_deg;
    /// Uniform surface current [x, y], m/s, magnitude at most 5; absent: [0, 0].
    std::optional<std::array<double, 2>> current_mps;
    std::optional<double> choppiness;    ///< horizontal displacement factor, [0, 1]; absent: 1
    std::optional<double> mean_level_m;  ///< mean water level z, m; absent: 0
    SeaOverrides overrides;              ///< written when any value is set
    SeaRegion region;                    ///< written when any value is set
    /// Explicit FFT tiles, coarsest first, 1 to 4; empty: the model plans them.
    std::span<const SeaTile> cascade;
    SeaSecondOrder second_order;  ///< written when any value is set
    /// Most device memory the sea may hold, bytes, at least 64 MiB; absent: 4 GiB.
    std::optional<std::int64_t> max_device_bytes;
    /**
     * The sea's time origin (the model's epoch_gps_ns), GPS nanoseconds >= 0. Absent: the start
     * of the first dwell after setup() (config.epoch, or the start of a first execute(start)),
     * the scenario's default for that dwell, written for every later dwell so the waves
     * continue (see "Sea" at curf::Simulator).
     */
    std::optional<Epoch> epoch;
  };

  /** The sea clutter's component switches (the scenario's `sea.clutter.components`). */
  struct SeaComponents {
    bool bragg = true, specular = true, breaking = true, modulation = true, speckle = true;
  };

  /** The sea clutter's patch region (the scenario's `sea.clutter.region`). */
  struct SeaPatchRegion {
    std::array<double, 2> origin_m{0, 0};  ///< lower corner [x, y], m, finite
    std::array<double, 2> extent_m{0, 0};  ///< extent [x, y], m, each finite and above 0
  };

  /**
   * Sea clutter (the scenario's `sea.clutter`; model curf.sea_clutter.ocean): moving patches
   * of the ocean surface with diagonal HH/VV carriers (Bragg toward and away, specular,
   * breakers), with speckle and hydrodynamic modulation. Ranges as
   * docs/reference/simulation/plugins/sea_clutter.md gives them. Its max_block_rows is the block
   * size the Simulator plans (the scenario's execution.pulses_per_block).
   */
  struct SeaClutter {
    std::int64_t seed = 0;  ///< clutter seed (speckle, breakers), >= 0
    SeaPatchRegion region;
    /// Patch spacing, m, at least 0.5; 3 carriers per patch plus the breaker pool fit an int32.
    double patch_spacing_m = 1;
    /**
     * The clutter's radar frequency, Hz, in the C band [4, 8) GHz or the X band [8, 12) GHz, the
     * carrier within 1% of it; absent: the carrier (Waveform::carrier_hz).
     */
    std::optional<double> frequency_hz;
    SeaComponents components;  ///< all five written when one is off
    /// Breaker pool entries per transmit row, 0 to the patch count; absent: derived.
    std::optional<std::int64_t> breaker_pool_capacity;
    /// Knot step of the sea sampling, s: 0 (exact) or a whole number of ns dividing 1 s; absent:
    /// derived (at most 50 ms).
    std::optional<double> sea_time_step_s;
  };

  /**
   * The ocean surface and its sea clutter (the scenario's `sea: {surface, clutter}`), the clutter
   * scattering in a scatter stage of its own (sea_scatter). Mode::pulse_doppler and Mode::sar
   * (both domains), in the monostatic geometry. See "Sea" at curf::Simulator and
   * docs/reference/simulation/simulator-config.md.
   */
  struct Sea {
    OceanSurface surface;
    /**
     * The sea clutter (the scenario's `sea.clutter`); absent: the sea has no clutter (the
     * scenario's `sea` without `clutter`): the surface alone, which a seakeeping model
     * (MotionKind::seakeeping) or SimulatorConfig::mesh_scene with MeshSurface::sea reads;
     * refused when nothing reads it ("sea.clutter"), and with hulls or wakes that nothing reads.
     * The clutter's rules (a polarized antenna, the C or X band, no history pulses, blocks of 16)
     * then do not apply.
     */
    std::optional<SeaClutter> clutter;
    /**
     * The hulls (the scenario's `sea.hulls`): indices into SimulatorConfig::meshes of closed
     * meshes that hide the sea's patches behind them (the clutter's `hulls` slot), each at most
     * once; empty: none. A hull may also scatter (sim::Mesh::scattering). Builds without the
     * complex scene refuse a hull with not_supported ("sea.hulls").
     */
    std::span<const std::size_t> hulls{};
  };

  /** A procedural shape of a mesh (the scenario's `meshes.<name>.mesh.procedural.shape`). */
  enum class MeshShape : std::uint8_t {
    plate,      ///< width_m x height_m in the z = 0 plane, normal +z, subdivisions per edge
    box,        ///< closed box size_x_m x size_y_m x size_z_m centered on the origin
    dihedral,   ///< right dihedral, fold of fold_length_m along x, plates of plate_width_m
    trihedral,  ///< square trihedral of edge_m with its corner at the origin
    sphere      ///< icosphere of radius_m, 20 x 4^refinement triangles
  };

  /**
   * A procedural perfectly conducting mesh (the scenario's `meshes.<name>.mesh.procedural`):
   * only the fields of `shape` are read and written. Sizes finite and above 0, subdivisions 1 to
   * 4096, refinement 0 to 10 (the model's rules).
   */
  struct ProceduralMesh {
    MeshShape shape = MeshShape::plate;
    double width_m = 0, height_m = 0;                 ///< plate
    double size_x_m = 0, size_y_m = 0, size_z_m = 0;  ///< box
    double fold_length_m = 0, plate_width_m = 0;      ///< dihedral
    double edge_m = 0;                                ///< trihedral
    double radius_m = 0;                              ///< sphere
    std::int32_t subdivisions = 1;                    ///< plate, dihedral, trihedral
    std::int32_t refinement = 0;                      ///< sphere
  };

  /**
   * A mesh's geometry and materials (the scenario's `meshes.<name>.mesh`; the params `mesh` of
   * curf.complex_scene.mesh): exactly one of an OBJ file, a procedural shape and a
   * scattering-center table file (scattered by MeshMethod::table only; no materials). The files
   * are paths (a relative path resolves against the working directory at setup()); setup() reads
   * them with the model's own loaders and refuses one it cannot read or parse at its field, and
   * every execute() refuses, before anything runs, a file whose size, modification time or
   * inode changed since setup() (invalid_argument at its field). The meshes are given as files or
   * shapes only.
   */
  struct MeshSource {
    std::string_view obj;                      ///< Wavefront OBJ file, or empty
    std::optional<ProceduralMesh> procedural;  ///< a procedural shape, exclusive with obj
    /// Scattering-center table file, or empty; exclusive with obj and procedural, and the
    /// source of exactly the meshes with MeshMethod::table.
    std::string_view table;
    /// Materials file, or empty (every face is a perfect conductor).
    std::string_view materials;
    /// Material map file (OBJ labels to catalog names), or empty; needs materials.
    std::string_view material_map;
    /// Frequency the materials are evaluated at, Hz, above 0; with materials only; absent: the
    /// carrier (Waveform::carrier_hz), as the scenario derives it.
    std::optional<double> material_frequency_hz;
    std::optional<std::int64_t> id;  ///< instance ID of every carrier of the mesh, >= 0; absent: 0
  };

  /** The static mesh-to-body transform (the scenario's `meshes.<name>.body`). */
  struct MeshBody {
    std::array<double, 3> rotation_center_m{0, 0, 0};  ///< body origin in mesh coordinates, m
    /// Mesh-to-body rotation [w, x, y, z], norm within 1e-3 of 1.
    std::array<double, 4> attitude{1, 0, 0, 0};
  };

  /** How a mesh scatters (the scenario's `meshes.<name>.scattering.method`). */
  enum class MeshMethod : std::uint8_t {
    none,   ///< it does not scatter: a sea hull, a terrain shadow or a wake vessel only
    po,     ///< single-bounce physical optics (curf.complex_scene.po)
    sbr,    ///< physical optics plus ray-traced bounces (curf.complex_scene.sbr)
    scene,  ///< scattered with the other scene meshes by SimulatorConfig::mesh_scene
    /// a scattering-center table's centers for the dwell's mid-dwell look direction
    /// (curf.complex_scene.table; MeshSource::table); takes no solver controls
    table
  };

  /** Diffuse scattering of the mesh's materials (the solver key `diffuse`), written when set. */
  struct MeshDiffuse {
    std::optional<bool> enabled;           ///< absent: false
    std::optional<double> density_per_m2;  ///< points per m^2, finite and above 0; absent: 16
    std::optional<std::int64_t> seed;      ///< >= 0; absent: 1
  };

  /** The launch grid of the SBR discovery (`discovery.grid`), written when set. */
  struct MeshGrid {
    std::optional<std::int64_t> launch_nodes;       ///< 0 or 64 to 2^26; absent: the model's
    std::optional<std::int32_t> refinement_levels;  ///< 0 to 8, needs launch nodes; absent: 0
  };

  /** The facet seeds of the SBR discovery (`discovery.facet_seeds`), written when set. */
  struct MeshFacetSeeds {
    std::optional<std::int32_t> rays;  ///< 0, 1 or 4 rays per triangle; absent: 1
  };

  /** The SBR candidate-path discovery (the solver key `discovery`), written when any is set. */
  struct MeshDiscovery {
    std::optional<std::int64_t> anchors;  ///< >= 2, exclusive with coverage_rad
    std::optional<double> coverage_rad;   ///< finite and above 0; absent: 0.75 deg
    MeshGrid grid;
    MeshFacetSeeds facet_seeds;
    std::optional<bool> from_receiver;  ///< absent: true
  };

  /**
   * The solver controls of a mesh's mechanism (the scenario's `meshes.<name>.scattering`, the
   * params of curf.complex_scene.po or .sbr) or of SimulatorConfig::mesh_scene (its
   * scene_sbr params). Each absent value takes the model's default and is not written. Ranges as
   * docs/reference/simulation/plugins/complex_scene.md gives them; the model's own reading checks
   * them at setup().
   */
  struct MeshScattering {
    /// The mesh's mechanism; not read for SimulatorConfig::mesh_scene.
    MeshMethod method = MeshMethod::none;
    double max_tile_m = 0;          ///< largest tile edge, m, above 0 (required)
    std::optional<bool> shadowing;  ///< absent: true
    /// [transmit row, tile] entries per device chunk, a power of two in 256 to 2^24.
    std::optional<std::int64_t> max_chunk_entries;
    std::optional<std::int32_t> max_bounces;  ///< sbr and scene: 2 to 8; absent: 3
    /// sbr and scene: path slots per transmit row, 1 to 2^24 (required by sbr, and by the scene
    /// without a surface).
    std::optional<std::int64_t> max_paths_per_row;
    MeshDiscovery discovery;  ///< sbr and scene
    MeshDiffuse diffuse;
  };

  /**
   * One mesh (the scenario's `meshes.<name>`, mesh i named `m<i>`; model
   * curf.complex_scene.mesh): its geometry, its body transform, how it is posed and how it
   * scatters. The pose: by `kinematics` (an index into SimulatorConfig::motions), by `placement`
   * (an index into Terrain::objects, Mode::sar), or, with neither, the linear motion of
   * position_m, velocity_m_s and attitude (the scenario's linear keys; those keys must keep their
   * defaults with either index). A mesh that does not scatter must be a sea hull or shade the
   * terrain clutter. Needs a build with the complex scene (OptiX); without it every mesh is
   * refused with not_supported ("meshes"). See "Meshes" at curf::Simulator.
   */
  struct Mesh {
    MeshSource mesh;
    std::optional<MeshBody> body;                 ///< absent: the identity, not written
    std::array<double, 3> position_m{0, 0, 0};    ///< at the first dwell's start, m, finite
    std::array<double, 3> velocity_m_s{0, 0, 0};  ///< constant, m/s, finite
    std::array<double, 4> attitude{1, 0, 0, 0};   ///< body-to-scene [w, x, y, z]
    std::optional<std::size_t> kinematics;        ///< a motion model the mesh rides
    std::optional<std::size_t> placement;         ///< a terrain object the mesh stands on
    /// With placement on an object with `shadow`: the terrain clutter's mesh shadows bind it.
    bool terrain_shadow = false;
    MeshScattering scattering;
  };

  /** The surface SimulatorConfig::mesh_scene traces (the scenario's `mesh_scene.surface`). */
  enum class MeshSurface : std::uint8_t {
    none,     ///< the meshes alone
    terrain,  ///< the terrain surface (needs SimulatorConfig::terrain)
    sea       ///< the ocean surface (needs SimulatorConfig::sea)
  };

  /** The roughness reduction of the traced surface (`surface_patch.roughness`). */
  enum class SurfaceRoughness : std::uint8_t { miller_brown, ament };

  /**
   * The surface in the scene's ray tracer (the scenario's `mesh_scene.surface_patch`), written
   * when a value is set; with a surface only. Ranges as
   * docs/reference/simulation/plugins/complex_scene.md gives them.
   */
  struct MeshSurfacePatch {
    std::optional<double> spacing_m, max_extent_m, update_s;
    std::optional<double> sea_temperature_c, salinity_psu;
    std::optional<SurfaceRoughness> roughness;
    std::optional<bool> sample_every_pulse;
    std::optional<double> foam_void_fraction;
  };

  /**
   * One scene of every mesh whose method is MeshMethod::scene (the scenario's `mesh_scene`;
   * model curf.complex_scene.scene_sbr): physical optics of every mesh, shadowed by every mesh,
   * with ray-traced paths that may cross between meshes and, with a surface, bounce on it.
   */
  struct MeshScene {
    MeshSurface surface = MeshSurface::none;
    MeshScattering scattering;  ///< the scene's solver controls (method not read)
    MeshSurfacePatch surface_patch;
    std::optional<double> anchor_max_s;  ///< longest time between discovery anchors, s, above 0
  };

  /**
   * The wake's component switches (the scenario's `wakes.components`), each on by default; all
   * four are written when one is off.
   */
  struct WakeComponents {
    bool kelvin = true;   ///< the Kelvin waves of each vessel's hull
    bool film = true;     ///< the surfactant film that damps the short waves behind each vessel
    bool bubbles = true;  ///< the bubbles of vessels with WakeVessel::bubble_source_m
    bool foam = true;     ///< the stern foam
  };

  /** How the wake is evaluated (the scenario's `wakes.evaluation`). */
  enum class WakeEvaluation : std::uint8_t {
    per_pulse,  ///< at every sample time
    frozen      ///< once at a reference epoch, then moved with each vessel
  };

  /**
   * The Kelvin source's refinement (the scenario's `wakes.kelvin_refinement`), written when one
   * is set: x and z double the panel counts and t halves the history step that many times, each
   * 0 to 3; absent: 0.
   */
  struct KelvinRefinement {
    std::optional<std::int32_t> x, z, t;
  };

  /**
   * One vessel of the wakes (the scenario's `wakes.vessels[j]`): the mesh that is its hull and
   * carries its motion, and the overrides of its wake rules. Each absent value takes the model's
   * rule from the hull's waterline length and beam and its speed, and is not written. Ranges as
   * docs/reference/simulation/plugins/wake.md gives them; the model's own reading checks them at
   * setup().
   */
  struct WakeVessel {
    /**
     * Its hull: an index into SimulatorConfig::meshes, each mesh at most once, whose
     * MeshSource::id no other vessel's mesh has (the wake tells its vessels apart by mesh id).
     * The mesh need not scatter (MeshMethod::none): a vessel is then seen through its wake only.
     */
    std::size_t mesh = 0;
    std::optional<double> initial_width_m;    ///< initial dark-wake width, m, above 0
    std::optional<double> diffusivity_m2_s;   ///< the width's diffusive growth, m^2/s, >= 0
    std::optional<double> entrainment_m_s;    ///< the width's linear growth, m/s, >= 0
    std::optional<double> film_source_mol_m;  ///< film deposited per meter of track, mol/m, >= 0
    /// Film yield of the rising bubbles, mol/m^2, >= 0; needs bubble_source_m.
    std::optional<double> film_yield_mol_m2;
    std::optional<double> film_lifetime_s;  ///< s, above 0
    /// Bubble content per meter of track, m, >= 0; absent: the vessel emits no bubbles.
    std::optional<double> bubble_source_m;
    std::optional<double> bubble_lifetime_s;       ///< s, above 0
    std::optional<double> foam_coverage;           ///< stern foam coverage, [0, 1]
    std::optional<double> foam_width_m;            ///< m, above 0
    std::optional<double> foam_lifetime_s;         ///< s, above 0
    std::optional<double> kelvin_amplitude_scale;  ///< the thin-ship source's scale, above 0
  };

  /**
   * Vessel wakes over the sea (the scenario's `wakes`; model curf.wake.vessels): the Kelvin
   * waves, the surfactant film, the bubbles and the stern foam of every vessel, layered over
   * SimulatorConfig::sea so that the sea clutter (and a mesh scene tracing the sea) sees them.
   * Each absent value takes the model's default and is not written, as a scenario that omits
   * the key. Ranges as docs/reference/simulation/plugins/wake.md gives them. See "Wakes" at
   * curf::Simulator.
   */
  struct Wakes {
    WakeComponents components;
    std::optional<double> max_age_s;  ///< cap on the wake history, s, above 0; absent: no cap
    /// Bragg contrast below which the film counts as faded, dB, >= 0 (0 needs max_age_s or the
    /// film off); absent: 0.2.
    std::optional<double> fade_threshold_db;
    std::optional<WakeEvaluation> evaluation;  ///< absent: per_pulse
    /**
     * The frozen evaluation's reference epoch (the model's frozen_epoch_gps_ns), with
     * WakeEvaluation::frozen only. With the Kelvin waves on it must lie at most 0.5 s after each
     * dwell's last window and, when the Kelvin history is known (kelvin_history_s, else
     * max_age_s), at least that history before its first window, or that dwell is refused when
     * its pipeline is prepared; the film, bubbles and foam take any epoch. Absent: each dwell's
     * run center.
     */
    std::optional<Epoch> frozen_epoch;
    std::optional<double> kelvin_k_max_rad_m;  ///< Kelvin band cap, rad/m, above 0; absent: 2 pi
    /// Kelvin history, s, above 0; absent: the horizon the model measures for the region.
    std::optional<double> kelvin_history_s;
    KelvinRefinement kelvin_refinement;
    /// The vessels; empty: the wake is its sea unchanged (the sea clutter's IQ is the plain
    /// sea's). Builds without the complex scene refuse a vessel (not_supported).
    std::span<const WakeVessel> vessels{};
  };

  /**
   * Sizes set at setup() for in-place pulse-count and code-length changes. Only setup() sets
   * them; an update beyond max_pulses raises it, as targets raise scene.max_targets.
   */
  struct Capacity {
    /**
     * Pulses per dwell, from timing.pulses to 2^31-2 - timing.history_pulses (so that pulses
     * plus history_pulses plus 1 stays within 2^31-1); 0: timing.pulses. Where the pipeline
     * re-arms (see "Applying updates" at curf::Simulator) and without history pulses, a later
     * timing.pulses up to max_pulses is applied in place: the prepared pipeline runs the dwell
     * as more or fewer blocks of the shape it was prepared with (sized for its own pulse
     * count), so a dwell longer than the prepared one costs more blocks than a pipeline built
     * for it. It reserves no device memory in the pipeline: only the library-owned output
     * buffer, and the pinned host copy, are sized for max_pulses pulses (channels * max_pulses
     * * samples * 8 bytes), so a longer dwell within it does not allocate them again. That
     * sizing is best-effort: when the device (or pinned host memory) cannot hold max_pulses
     * pulses, the buffer is sized for the dwell, and a longer dwell allocates it again; only a
     * dwell that does not fit by itself fails. A timing.pulses above it rebuilds the pipeline
     * once, with max_pulses raised to the larger of timing.pulses and twice the old value (at
     * most 2^31-2 - timing.history_pulses). The raised value decides only when a later pulse
     * count rebuilds: the buffers stay sized for the max_pulses setup() was given, and a dwell
     * longer than that gets a buffer of its own size, allocated again for each dwell longer
     * than any before it.
     */
    std::int64_t max_pulses = 0;
    /**
     * Chips of the waveform's code, at least the configured code's length (phase_code: the
     * chips; barker and polyphase: chip_count; barker13: 13) and at most what the family
     * allows (phase_code and polyphase: 2^31-1; barker and barker13: 13); 0: the configured
     * length. In the time domain outside Mode::fmcw the waveform model's device table holds
     * max_chips chips (and max_chips + 1 chip boundaries, 24 bytes per chip, charged to the
     * device budget and the memory plan; a table the budget cannot hold is refused by setup()
     * with work_limit), so a later code of up to max_chips chips is applied in place where the
     * pipeline re-arms: phase_code chips of another count, a barker chip_count, a polyphase
     * code and chip_count. A longer code rebuilds the pipeline once, with max_chips raised to
     * the larger of the code's length and twice the old value (at most 2^31-1); when the
     * device budget cannot hold that table, the rebuild is tried again with max_chips at the
     * code's length. With a Barker family max_chips is at most 13: a larger one, raised for
     * another family, is lowered to 13 by the switch to Barker. Reserving changes no output: a
     * dwell is the same, byte for byte, with any max_chips. A family without chips (lfm,
     * gaussian, rectangular, stepped_fm, ideal_fd) and Mode::fmcw do not read it: setup()
     * neither checks it nor keeps it (0).
     */
    std::int64_t max_chips = 0;
  };

  /**
   * Everything setup() needs. The mode and the domain are fixed by setup(): no update call
   * changes them, and a new setup() is the way to change either.
   */
  struct SimulatorConfig {
    Timing timing;      ///< pulse timing and sampling
    Waveform waveform;  ///< transmitter and waveform
    Antenna antenna;    ///< antennas and receive array
    Receiver receiver;  ///< receive chain
    /**
     * The platforms: empty (one monostatic platform, entity 1, static at the origin), one
     * monostatic platform, or one transmitter and one receiver with distinct entity IDs, in
     * either order (bistatic: Mode::pulse_doppler only; see sim::PlatformRole). Any other roles
     * or a repeated entity ID are refused with invalid_argument ("platforms[i].role",
     * "platforms[i].entity_id"), three or more platforms with not_supported ("platforms").
     */
    std::span<const Platform> platforms;
    SceneOptions scene;                        ///< scene capacities and RCS seed
    Advanced advanced;                         ///< run plumbing
    Epoch epoch{};                             ///< start of the first dwell, GPS nanoseconds >= 0
    Mode mode = Mode::pulse_doppler;           ///< the radar mode
    SampleDomain domain = SampleDomain::time;  ///< the sample domain; frequency with sar only
    Ramp ramp;  ///< the FMCW ramps: read with Mode::fmcw only, set by setup() only
    /**
     * Land clutter; absent: none. Mode::pulse_doppler and Mode::fmcw in the monostatic geometry
     * only: refused with Mode::sar (invalid_argument, path "clutter", as the scenario refuses it)
     * and in the bistatic geometry (not_supported, path "clutter"). Set by setup() only: no
     * update call changes it.
     */
    std::optional<LandClutter> clutter;
    /**
     * The motion models (the scenario's `kinematics` section, model i named `m<i>`): bodies the
     * plain targets ride and motions the platforms may move by; empty: none. Set by setup() only:
     * no update call changes them (update_platform can only stop a platform from using one). See
     * "Motion models" at curf::Simulator.
     */
    std::span<const MotionModel> motions{};
    /// SAR in the frequency domain: read with Mode::sar and SampleDomain::frequency only.
    SarCollection sar{};
    /**
     * Terrain and vegetation; absent: none. Mode::sar in the monostatic geometry only: refused
     * with another mode (invalid_argument, path "terrain", as the scenario refuses it) and in the
     * bistatic geometry (not_supported, path "terrain"). Set by setup() only: no update call
     * changes it. See "Terrain" at curf::Simulator.
     */
    std::optional<Terrain> terrain;
    /**
     * The ocean surface and sea clutter; absent: none. Mode::pulse_doppler and Mode::sar in the
     * monostatic geometry only: refused with Mode::fmcw (invalid_argument, path "sea", as the
     * scenario refuses it), together with land clutter or terrain (invalid_argument, "sea") and
     * in the bistatic geometry (not_supported, "sea"). Set by setup() only: no update call
     * changes it. See "Sea" at curf::Simulator.
     */
    std::optional<Sea> sea;
    /**
     * The meshes (the scenario's `meshes`, mesh i named `m<i>`); empty: none. Every mode in the
     * monostatic geometry: refused in the bistatic geometry (not_supported, "meshes"), and with
     * history pulses or ramps (invalid_argument at that field). Builds without the complex scene
     * refuse them (not_supported, "meshes"). Set by setup() only. See "Meshes" at
     * curf::Simulator.
     */
    std::span<const Mesh> meshes{};
    /**
     * The scene over the meshes with MeshMethod::scene (the scenario's `mesh_scene`); absent:
     * none. It needs such a mesh, and such a mesh needs it ("mesh_scene",
     * "meshes[i].scattering.method", invalid_argument). Set by setup() only.
     */
    std::optional<MeshScene> mesh_scene{};
    /**
     * Vessel wakes over the sea (the scenario's `wakes`); absent: none. They need
     * SimulatorConfig::sea (invalid_argument, "wakes") and are refused wherever the sea is:
     * Mode::fmcw ("sea") and the bistatic geometry (not_supported, "sea"). A vessel needs a
     * build with the complex scene (OptiX; not_supported, "wakes.vessels"); a wake without
     * vessels runs in every build. Set by setup() only. See "Wakes" at curf::Simulator.
     */
    std::optional<Wakes> wakes{};
    /**
     * The point targets of the first dwell; absent: no point targets until an update_targets()
     * (the behavior without this field): the dwell then holds the receiver's noise and whatever
     * else the configuration scatters (land clutter, terrain, a sea, meshes). The type, the
     * checks and the refusal
     * paths are update_targets()'s ("targets.times", "targets.targets[i].position_m[k]",
     * "targets.plain[i].body"); the knot times are relative to TrajectoryTimes::reference and a
     * plain target is at PlainTarget::position_m at the motion reference, as in an update. The
     * scene capacities grow to fit them. setup() builds the first dwell's pipeline with them and
     * runs the coverage and geometry checks of the dwell at config.epoch (see setup()), so the
     * first execute() runs that pipeline. A later update_targets() replaces the whole list. See
     * "Targets and beam in the config" at curf::Simulator.
     */
    std::optional<TargetUpdate> targets{};
    /**
     * The beam of each antenna side for the first dwell; default: neither side steered (the
     * behavior without this field). Each side's angles are checked as update_beam(side, beam)
     * checks them ("beam.transmit.azimuth_rad", "beam.receive.elevation_rad"), and the rules
     * that read the steered patterns (in the bistatic geometry a beam that pitches or rolls an
     * analytic pattern, not_supported) refuse it at setup(). A later update_beam() replaces it.
     */
    Beams beam{};
    Capacity capacity;  ///< reserved pulse count and code length
  };

  /** How the last execute() applied its changes (Simulator::last_dwell). */
  enum class DwellRoute : std::uint8_t {
    as_prepared,  ///< the first dwell after setup(), run on the pipeline setup() built, as built
    /// The changes were applied to the prepared pipeline (no pipeline was built): a re-arm, or
    /// a restage of the first dwell of the pipeline setup() built.
    in_place,
    rebuilt  ///< a new pipeline was built and prepared for the dwell
  };

  /** What the last execute() did, as Simulator::last_dwell reports it. */
  struct DwellReport {
    DwellRoute route = DwellRoute::as_prepared;  ///< the route
    /**
     * Why it rebuilt: one of a fixed set of static strings (see "Applying updates" at
     * curf::Simulator); "" unless `route` is DwellRoute::rebuilt. Valid for the life of the
     * program.
     */
    const char* reason = "";
  };

  /**
   * One dwell's samples: complex float32 [re, im] pairs, row-major [channels, pulses,
   * samples], channel outermost (Mode::fmcw: pulses are the ramps, samples the ADC samples of
   * the beat signal; Mode::sar in SampleDomain::frequency: samples are the frequency steps, see
   * sim::SarDescription). The pointer stays valid until the next successful execute(), the next
   * successful setup(), a failed execute() (a runtime failure, after which the Simulator is
   * broken) or destruction; a refused execute() or setup(), and set_output_storage(), leave it
   * valid.
   */
  struct DwellOutput {
    void* data = nullptr;          ///< first sample
    Device device = Device::cuda;  ///< where the samples are
    /// @{
    /** Shape. */
    std::int64_t channels = 0, pulses = 0, samples = 0;
    /// @}
    std::size_t bytes = 0;  ///< channels * pulses * samples * 8
  };

  /**
   * What image formation needs to know about the last SAR dwell, as Simulator::collection()
   * reports it: the collection's timing and sampling, its waveform and, per pulse, its transmit
   * time and the antenna phase centers that synthesis used. Positions are in the scene frame
   * (the frame of the targets and the platform), in meters; times are seconds after `start`.
   *
   * The signal convention of the dwell's output in the time domain (domain
   * SampleDomain::time; sim::DwellOutput, one channel, [1, pulses, samples], complex float32 in
   * sqrt(W)):
   * - sample s of pulse p is the complex baseband received at transmit_time_s[p] +
   *   sample_delay_s + s / sample_rate_hz, that is t = sample_delay_s + s / sample_rate_hz
   *   after the pulse's transmit time;
   * - an echo of two-way delay tau = (|x - transmit_position_m[p]| + |x - receive_position_m[p]|)
   *   / c from a scatterer at x is the transmitted baseband pulse u evaluated at t - tau, times
   *   exp(-i 2 pi waveform.carrier_hz tau): a negative propagation phase, with the positions held
   *   at the transmit instant for the whole pulse. That envelope holds for
   *   Synthesis::delay_sampling automatic and analytic_fractional. With integer_sample_hold the
   *   envelope is u((round(t fs) - floor(tau fs)) / fs), fs = 1 / (1 / sample_rate_hz) and round
   *   to nearest with ties to even (a stepped_fm pulse received at its own sample_rate_hz takes
   *   its sample of that index), while the carrier phase keeps the exact tau;
   * - Synthesis::motion intra_pulse_velocity adds the phase exp(-i 2 pi f_D t), t as above, with
   *   f_D = waveform.carrier_hz / c times the two-way range rate of the scatterer (velocity v)
   *   relative to the transmitter (v_tx) and the receiver (v_rx) at pulse p, (v - v_tx) . (x -
   *   transmit_position_m[p]) / |x - transmit_position_m[p]| + (v - v_rx) . (x -
   *   receive_position_m[p]) / |x - receive_position_m[p]|; the positions and tau stay those of
   *   the transmit instant;
   * - the transmitter and the receiver share one phase reference, so no clock phase term
   *   applies;
   * - the samples are neither range compressed nor motion compensated. The receive chain
   *   (sim::Receiver) is applied as configured, and the effects that change the phase, the
   *   amplitude or the timing of the samples are not in the description: the gate and the
   *   blanks (zero samples), STC, the phase error (a phase per pulse), the filter (its phase
   *   response, and its group delay unless compensate_delay), the gain, IQ imbalance, DC
   *   offset, the ADC (quantization) and the correction (a complex factor).
   * The baseband pulse of each waveform family is documented in
   * docs/reference/simulation/plugins/simulation.md; an LFM pulse is exp(i 2 pi (0.5 (bandwidth_hz
   * / duration_s) t^2 - 0.5 bandwidth_hz t)) on [0, duration_s).
   *
   * The frequency domain (domain SampleDomain::frequency): the output's sample axis is RF
   * frequency, sample k of every pulse at f_k = first_frequency_hz + k frequency_step_hz, and
   * sample_rate_hz and sample_delay_s are 0 (they are time-domain fields). With s =
   * scene_reference_m, x_tx = transmit_position_m[p], x_rx = receive_position_m[p] and c the
   * speed of light, sample k of pulse p is
   *   Z[p, k] = sum_j A_{j,p} w_k exp(-i 2 pi f_k d_p(x_j)),
   *   d_p(x) = (|x - x_tx| - |s - x_tx| + |x - x_rx| - |s - x_rx|) / c:
   * - the phase is the negative propagation phase of the differential two-way delay d_p,
   *   referenced to the scene reference point (a scatterer on s has phase 0 at every frequency);
   *   the transmitter and the receiver share one phase reference, so no clock phase term
   *   applies;
   * - stop-and-hop: the positions are held at the pulse's transmit instant (intra-pulse motion
   *   is refused in this domain);
   * - A_{j,p} is scatterer j's received amplitude, sqrt(W): its scattering coefficient, the
   *   antenna fields and the propagation loss times sqrt(peak_power_w / tx_loss) / (4 pi |x_j -
   *   x_tx| |x_j - x_rx|), as in the time domain;
   * - w_k is the transmitted pulse's spectrum normalized: w_k = W(f_k - carrier_hz) / T_ref with
   *   W(nu) = integral of u(t) exp(-i 2 pi nu t) dt over the pulse's support (u the baseband
   *   pulse of the time domain) and T_ref = sqrt(E / (samples x frequency_step_hz)), E the
   *   energy the waveform model declares for its unit-power pulse, s: duration_s for lfm and
   *   rectangular; chips x chip_duration_s for the codes (13 for barker13, the number of chips
   *   for phase_code, chip_count for barker and polyphase); for stepped_fm num_steps x round(
   *   step_duration_s x sample_rate_hz) / sample_rate_hz (the steps on its own sample grid,
   *   rounded to nearest with ties to even, as the waveform model rounds them);
   *   pulse_energy_s for ideal_fd, where w_k = 1 (the gaussian family is refused in this
   *   domain). The Simulator does
   *   not expose w_k: an imager computes W from `waveform` (or takes w_k = 1);
   * - the receive chain is applied as configured (noise, phase error, gain and correction are
   *   the effects this domain takes).
   * There is no noise-equivalent value to report: the pipeline declares none for this domain.
   *
   * The spans and waveform.chips stay valid until the next successful execute() or setup(), a
   * failed execute() (a runtime failure, after which the Simulator is broken), or destruction;
   * a refused execute() or setup(), and set_output_storage(), leave them valid (as
   * sim::DwellOutput).
   */
  struct SarDescription {
    Epoch start{};              ///< start of the dwell, as Simulator::dwell_start() reports it
    std::int64_t pulses = 0;    ///< pulses of the dwell: the rows of the output
    std::int64_t samples = 0;   ///< samples per pulse
    double sample_rate_hz = 0;  ///< receive sample rate, Hz
    double sample_delay_s = 0;  ///< first sample, s after each pulse's transmit time
    Waveform waveform;          ///< the dwell's transmitter and pulse, carrier_hz included
    /// Transmit time of each pulse [pulses], s after `start`, as Simulator::pulse_times().
    std::span<const double> transmit_time_s;
    /// Transmit phase center of each pulse at its transmit time [pulses], m.
    std::span<const std::array<double, 3>> transmit_position_m;
    /// Receive phase center of each pulse at its receive window's reference time, which for
    /// this monostatic radar is the transmit time [pulses], m.
    std::span<const std::array<double, 3>> receive_position_m;
    /// The sample domain of the collection; the fields below are 0 in the time domain.
    SampleDomain domain = SampleDomain::time;
    /// Frequency domain: the RF frequency of sample 0, Hz, as the pipeline sampled it.
    double first_frequency_hz = 0;
    /// Frequency domain: the step between samples, Hz, as the pipeline sampled it.
    double frequency_step_hz = 0;
    /// Frequency domain: the scene reference point every pulse is referenced to, m.
    std::array<double, 3> scene_reference_m{};
    /// Frequency domain: the delay support the dwell declared to the pipeline, s ([0, 0] for a
    /// dwell without targets; see SarCollection::delay_support_s).
    std::array<double, 2> delay_support_s{};
  };

  /**
   * Caller storage for the dwells, 8-byte aligned. `device` names the kind of memory, which
   * set_output_storage() checks against the CUDA runtime's view of the pointer:
   * - Device::cuda: device memory of logical device 0 (cudaMalloc), or managed memory;
   * - Device::cuda_managed: managed memory (cudaMallocManaged); readable by the host too;
   * - Device::host_pinned: page-locked host memory (cudaMallocHost, cudaHostAlloc or
   *   registered with cudaHostRegister);
   * - Device::host: any host memory, pageable or page-locked.
   * A null pointer selects library-owned device storage.
   */
  struct OutputStorage {
    void* data = nullptr;          ///< storage, or null
    std::size_t bytes = 0;         ///< its size
    Device device = Device::cuda;  ///< what kind of memory it is
  };

  /**
   * The dwell the next execute() runs and the instants the knots must cover, as
   * Simulator::next_dwell reports them. Offsets are seconds after the dwell's start, as
   * doubles added to the start's integer nanoseconds without rounding: the target knots and
   * the knots of every platform (the monostatic one, or the transmitter and the receiver) must
   * have their first knot at or before start + first_query_s and their last knot at or after
   * start + last_query_s. These hold for any start passed to execute(start) as well. One
   * interval covers every trajectory, so for some trajectories it is wider than what the
   * pipeline queries: a bistatic receiver is queried at the windows' reference times (the
   * pulses' transmit times, not the history fills'), and in fmcw the platforms only at the
   * ramp starts, while the interval also holds the dwell's start, where the point scene takes
   * its snapshot of the targets.
   */
  struct NextDwell {
    Epoch start{};  ///< where execute() starts it
    /**
     * Its length, rounded to the nanosecond as the timeline rounds it; always at least one
     * nanosecond. With explicit pulse times the end is that of sim::Timing::pulse_times_s.
     * Mode::fmcw: pulses ramp intervals (sawtooth) or pulses / 2 pair periods (triangle), plus
     * ramp.origin_s when it is positive (computed as the timeline computes one interval after the
     * last ramp's start, or the next pair's start, of a schedule with origin max(origin_s, 0)). So
     * the next dwell's first ramp starts one interval or pair period after this dwell's last when
     * origin_s is at most 0, and one interval or pair period plus origin_s after it when origin_s
     * is positive; dwells never overlap.
     */
    double duration_s = 0;
    /**
     * Earliest instant queried. pulse_doppler and sar, <= 0: the first nominal transmit time
     * (the earliest history fill pulse, -(history_pulses + 1) PRIs, with history pulses; 0
     * without, and with explicit pulse times, where the point scene's snapshot at the dwell's
     * start comes first) minus timing.jitter_bound_s. fmcw: the start of the dwell's first ramp,
     * ramp.origin_s, when it is negative, else 0 (the point scene takes a snapshot of the
     * targets at the dwell's start; the platforms are queried at the ramp starts only, but one
     * interval covers every trajectory).
     */
    double first_query_s = 0;
    /**
     * Latest instant queried: the last pulse's nominal transmit time plus
     * timing.jitter_bound_s, below duration_s (fmcw: the start of the last ramp, or 0 when
     * every ramp starts before the dwell).
     */
    double last_query_s = 0;
  };

  /**
   * What the pipeline transmitted for one pulse (one ramp in Mode::fmcw) of the last dwell, as
   * Simulator::pulse_info() reports it, from the same transmit rows as Simulator::pulse_times().
   */
  struct PulseInfo {
    /// The pulse's transmission ID (see "Dwell identity" at curf::Simulator). For DDM this
    /// is the TX-zero emission ID. Receive noise and phase error use the corresponding ramp ID.
    std::int64_t transmission_id = 0;
    /// The waveform law of the pulse: 0 for a pulse, an up or down sawtooth ramp and a triangle's
    /// up ramp, 1 for a triangle's down ramp.
    std::uint32_t waveform_id = 0;
    /// The transmit antenna: the row of ReceiveArray::tx_offsets_body_m that transmitted the ramp
    /// (Ramp::tx_sequence); 0 for a single transmit element, the nominal DDM emission,
    /// and every other mode.
    std::uint32_t transmit_antenna = 0;
  };

  /** Authored codes and phase-center geometry for the last FMCW DDM dwell. */
  struct DdmDescription {
    bool triangle = false;
    std::int32_t num_tx = 0;
    std::int64_t ramps = 0;
    std::span<const double> doppler_offsets, initial_phase_rad, phase_codes_rad;
    std::span<const std::array<double, 3>> tx_offsets_body_m, rx_offsets_body_m;
  };

}  // namespace curf::sim

namespace curf {
  namespace simulator_detail {
    struct SimulatorImpl;  ///< The Simulator's private state, defined by the library.
  }  // namespace simulator_detail

  /**
   * A pulse-Doppler (monostatic or bistatic), SAR and FMCW radar simulator; see the file
   * comment. One object is
   * single-threaded for its caller: a call that overlaps another call on the same object
   * returns work_limit ("another Simulator call is active"), changes nothing and leaves
   * last_error() as the active call sets it. Several objects may exist and run concurrently in
   * one process. Every call needs logical CUDA device 0 to be usable.
   *
   * Applying updates: execute() applies the pending updates to the prepared pipeline in place
   * when the pipeline can take them (Session::rearm; for the first dwell after setup(),
   * Session::restage of the dwell the pipeline was built for): a new dwell start, targets and
   * their knots within scene.max_targets and scene.max_knots whose forward-scatter list is
   * unchanged, a platform trajectory within scene.max_knots when the prepared platform already
   * has one (each platform on its own: in the bistatic geometry the transmitter's, the
   * receiver's or both in one update), a new carrier_hz, peak_power_w or tx_loss, any other
   * waveform field of the same family (LFM duration and bandwidth, Gaussian sigma and support,
   * rectangular duration and support origin, a code's chip duration, support origin and chips,
   * a barker chip_count, a polyphase code, chip_count and sequence_index, a code of up to
   * capacity.max_chips chips, stepped-FM fields other than num_steps), a new beam of either side
   * (update_beam), a new receiver gain whose receiver is otherwise unchanged (an ADC whose step
   * follows the noise still rebuilds it), and, without history pulses or explicit pulse times, a
   * new timing.prf_hz or pri_pattern_s, jitter_bound_s or jitter_seed, sample_delay_s, pulses
   * within capacity.max_pulses and transmission_ids (the pulse count and the IDs only without a
   * receiver phase error). That holds where the pipeline can run another dwell: the
   * pulse-Doppler mode (monostatic and bistatic), the sar mode in the time domain, and land
   * clutter (without a carrier, range gate or waveform change, see below). Values are compared
   * field by field, bit for bit, equal values counting as unchanged; a target update is applied
   * (re-armed) even with equal values; after the first dwell, a timing that differs only in
   * collection_id stays in place and that value is ignored. Only the fields the pipeline reads
   * are compared: a waveform field its family does not read, a noise or phase-error field its
   * mode does not read (sim::Noise::mode, sim::PhaseError::mode), timing.jitter_seed while
   * timing.jitter_bound_s is 0, waveform.sequence_index of a polyphase code other than
   * zadoff_chu, an antenna pattern's field its type, family or polarization kind does not read
   * (sim::AntennaPattern), and a side's beam while its pattern is isotropic count as unchanged;
   * so does -0.0 against 0.0 in the beam angles and timing.jitter_bound_s. A table's grid counts
   * as unchanged when update_antenna() was given one equal, bit for bit, to the applied one.
   * Anything else rebuilds the pipeline, and last_dwell() gives the reason, one of:
   * - "the samples or sample rate changed", "timing.history_pulses changed", "the timing
   *   changed with history pulses", "timing.first_window changed", "the timing changed with
   *   explicit pulse times", "timing.pulses exceeded capacity.max_pulses", "the pulse count or
   *   transmission IDs changed with a receiver phase error" (its table follows the configured
   *   IDs);
   * - "the receiver changed": any receiver field the pipeline reads but the gain's value (a
   *   phase error's parameters among them);
   * - "the antenna patterns changed", "the receive array changed", "antenna.nominal_rx_jones
   *   changed" (update_antenna());
   * - "waveform.family changed", "waveform.num_steps changed" (stepped FM), "the code length
   *   exceeded capacity.max_chips";
   * - with land clutter, whose patch lattice and tables follow them: "timing.sample_delay_s
   *   changed with land clutter", "waveform.carrier_hz changed with land clutter", "the waveform
   *   changed with land clutter" (any waveform field but the transmit power and loss, and chips
   *   of the same count);
   * - "a scene capacity was raised" (scene.max_targets, scene.max_knots);
   * - "the platform gained or lost its trajectory" ("the transmitter platform ...", "the
   *   receiver platform ..." in the bistatic geometry), "a platform's motion model was replaced
   *   by its trajectory";
   * - "the target update has or replaces plain targets": any target update of a scene with a
   *   plain target (TargetUpdate::plain), or one that switches between that scene and one of
   *   trajectory targets only;
   * - "the forward-scatter targets changed": a target update whose forward-scatter list differs
   *   from the prepared pipeline's (the ID and silhouette area of each target that has a
   *   silhouette area, in target order, with the areas compared bit for bit), or "out of memory
   *   comparing the forward-scatter targets";
   * - a pipeline that cannot run another dwell (every dwell after the first, and the first when
   *   anything is pending or execute(start) starts it elsewhere than config.epoch): "a
   *   dechirped timeline cannot restart for a next collection" (the fmcw mode), "a stepped-FD
   *   timeline cannot restart for a next collection" (the sar mode in the frequency domain),
   *   "the terrain models cannot restart for a next collection", "the ocean surface and sea
   *   clutter cannot restart for a next collection", "the complex-scene models of a mesh other
   *   than a scatterer table cannot restart for a next collection" (a mesh of another method than
   *   MeshMethod::table, or a mesh_scene), "the vessel wakes cannot restart for a next
   *   collection";
   * - for the first dwell after setup(): "timing.collection_id changed before the first dwell"
   *   (a restage keeps the collection ID the pipeline was built with), and "the first dwell
   *   starts away from setup()'s epoch with motion clocks pinned there" (execute(start)
   *   elsewhere than config.epoch with land clutter, motion models, plain targets or meshes, whose
   *   clocks the pipeline pins to the first dwell's start);
   * - "no prepared pipeline (a refusal released it)", after a refusal at the pipeline's prepare
   *   (see setup() and execute());
   * - "the pipeline refused the in-place update": an in-place update the Session's re-arm or
   *   restage check refused (once; a refusal of the rebuilt pipeline is returned).
   * A rebuilt pipeline that can restage takes its trajectory targets as arrays after prepare,
   * with one restage of its dwell. The dwells are the same, byte for byte, either way. A
   * phase-error effect follows each dwell's transmission IDs, in place or rebuilt: its table or
   * polynomial runs over that dwell's pulses in order.
   *
   * Targets and beam in the config: SimulatorConfig::targets and SimulatorConfig::beam carry the
   * first dwell's point targets and beams, so setup() prepares the pipeline of that dwell and a
   * first execute() at config.epoch with nothing pending runs it as prepared. Both are checked
   * and copied as update_targets() and update_beam(side, beam) check and copy them (same paths),
   * and the scene capacities grow to fit the targets. With targets given (an empty list
   * included) setup() also runs these checks of execute() for the dwell at config.epoch, at the
   * same paths and codes: the rules between parts with the targets (a target standing still on a
   * phase center of a platform standing still), the knot coverage of the targets, the platforms
   * and the sampled motion models, the coverage of what the pipeline reads when it is prepared,
   * the motion poses, the frequency-domain geometry and the meshes' geometry. They are not all of
   * execute()'s checks: a first dwell setup() accepted can still be refused by execute(), for
   * example one whose end leaves the Epoch range ("start"). Without targets setup() takes knots
   * that do not cover the first dwell, as an update may follow. The rules that read a steered
   * pattern (the bistatic tilt rule, the terrain's and the sea's polarization rules) apply to the
   * configuration's beams at setup(). update_targets() replaces the configuration's whole list and
   * update_beam() a side's beam (each beam steers the configured mounting; angles do not add up);
   * anything pending before the first dwell, or a first execute(start) elsewhere than config.epoch,
   * is applied as above (a restage of the prepared dwell, or a rebuild), with the configuration's
   * targets and beams as the base the updates replace. The first dwell equals, byte for byte,
   * setup() without them followed by those update calls. Consequences: with targets on a seakeeping
   * model setup() computes its response table; in the frequency domain the first dwell declares the
   * real delay support (not [0, 0]); with targets the generated pipeline has no placeholder target;
   * plain targets select the plain form from the start (so every later target update rebuilds); the
   * knot times are relative to TargetUpdate::times.reference and a plain target is at its
   * position_m at the motion reference, as in an update.
   *
   * Dwell identity: the Simulator keeps a running transmission-ID offset O and collection
   * counter C. The first dwell after setup() has O_0 = 0 and C_0 = the collection_id of its
   * timing (setup()'s, or an update_timing() made before it). Dwell k runs with collection
   * ID C_k and transmission IDs T_k + O_k, where T_k are dwell k's base IDs (timing's
   * transmission_ids, or 1 to pulses) followed by the history fill IDs max + 1 to max +
   * history_pulses + 1; afterwards O_{k+1} = O_k + max(T_k) (the largest of those IDs, fills
   * included) and C_{k+1} = C_k + 1. Neither ever decreases, so no transmission ID repeats
   * within a setup() even when the timing changes, and keyed draws (noise, Swerling, jitter)
   * never repeat. Land clutter and terrain are the exceptions: land clutter's draws are keyed by
   * each region's seed, the region's index and the lattice cell, and terrain's by the surface's
   * seed, the clutter's seed and the patch, so they repeat in every dwell (see "Land clutter"
   * and "Terrain"). The sea's realization is keyed by its seed and its breakers by the clutter's
   * seed, the patch and the GPS second, so they repeat with those (see "Sea"). The meshes' diffuse
   * points are keyed by diffuse.seed, the tile and the point, and repeat in every dwell (see
   * "Meshes").
   * Every dwell's run context (its clock and phase reference) keeps its origin
   * at config.epoch. Dwell k equals, byte for byte, a fresh pipeline configured with its
   * epoch, collection ID C_k, base IDs T_k and transmission_id_offset O_k (a phase-error effect
   * keyed by the IDs T_k + O_k) and that run context, with every motion clock at the start of
   * the first dwell after setup() (see "Motion models"); with unchanged timing, a pipeline
   * re-armed k times gives the same IDs.
   *
   * SAR in the frequency domain: the stepped-frequency timeline has no offset either. Dwell k
   * writes its transmission IDs T_k + O_k as the scenario's `radar.transmission_ids`, so the
   * timeline's and the phase error's IDs both carry the offset, with the same O and C rules as
   * above. Dwell k equals, byte for byte, the scenario configured with its epoch, collection ID
   * C_k and that ID list. Every dwell after the first is a pipeline built for it (see
   * docs/reference/simulation/embedded-dwells.md for rebuild behavior). The timeline declares
   * each pulse's SRP Doppler, which the pipeline certifies against the platform's poses while the
   * dwell runs; for a platform on knots, explicit pulse times or a linear model whose motion
   * reference is not the dwell's epoch the Simulator computes it from the poses the pipeline
   * uses, with the scenario's formula, so it is certified by construction.
   *
   * FMCW: the ramp IDs are the transmission IDs, and the dechirped timeline has no offset.
   * Dwell k runs with first window (first ramp ID) F_k + O_k, where F_k is its timing's
   * first_window (0 read as 1), so its ramps have the IDs F_k + O_k to F_k + O_k + N_k - 1
   * for N_k ramps; afterwards O_{k+1} = O_k + F_k + N_k - 1 (the largest base ID) and C_{k+1} =
   * C_k + 1. Every ID of dwell k lies in [O_k + 1, O_{k+1}], so none repeats even when
   * first_window changes. Dwell k equals, byte for byte, a fresh pipeline configured with its
   * epoch, collection ID C_k and first window F_k + O_k (the scenario's `radar.first_window`,
   * which moves the timeline's first ramp ID, every block's first window and the phase-error
   * IDs together) and that run context. A dwell's ID range must end at or below 2^63-1 with one
   * ID to spare.
   *
   * FMCW, the output: the pulse axis holds the dwell's ramps in transmit order and the sample
   * axis the ADC samples of the dechirped beat signal, sample s of ramp p taken
   * timing.sample_delay_s + s / timing.sample_rate_hz after the ramp's start (pulse_times());
   * channel c is receive element c. With TDM-MIMO the ramps interleave the transmit antennas,
   * and pulse_info() names each ramp's antenna and, for a triangle, its sweep law. A dechirped
   * pipeline cannot restart for a next collection, so every dwell after the first is a pipeline
   * built for that dwell, whatever changed, which costs a pipeline build and prepare per dwell
   * (docs/reference/simulation/embedded-dwells.md describes rebuild behavior).
   *
   * Bistatic (pulse-Doppler, a transmitter and a receiver platform; see sim::PlatformRole): the
   * output, the pulse times (transmit times), the noise power and the dwell identity are those
   * of a monostatic dwell. Each platform has its own trajectory, changed with
   * update_platform(entity_id, trajectory), and each antenna side its own beam
   * (update_beam(sim::AntennaSide, beam)). The scenario's bistatic rules apply: point targets
   * (forward scatter included) only, scalar antennas (isotropic or analytic, neither mounted
   * nor steered with a pitch or roll), no STC; the direct path is accepted unless a receive
   * phase center falls on the transmit one while both platforms stand still or move on the
   * same trajectory or motion model (or two equal linear or track models; other moving platforms
   * whose centers meet at a pulse are not foreseen and fail the dwell at run time). A pipeline
   * whose platforms move on knots can be re-armed with new knots for either or both.
   *
   * Land clutter (SimulatorConfig::clutter, pulse_doppler and fmcw, monostatic): the
   * scenario's `clutter` section and its model curf.land_clutter.clutter, linked into this
   * library. Set by setup() only; without targets the point scene stays, so update_targets()
   * still applies in place. The clutter field is the same ground in every dwell: its draws
   * (texture, speckle, the internal motion's phasors) are keyed by region seed, region index
   * and lattice cell, and repeat in every dwell of one setup(). With wind the internal motion
   * runs on a clock that starts at the first dwell after setup() (config.epoch, or the start of
   * a first execute(start)); a re-armed pipeline keeps it, and a pipeline built for a dwell
   * whose epoch is not that start (every fmcw dwell after the first, every pulse-Doppler
   * rebuild) sets the model's motion_reference_epoch_gps_ns there, so the dwell is the same
   * either way: dwell k equals the scenario configured for it with that motion reference. Device
   * memory: the field (about 24 bytes per patch) and each block's carriers (at least 44 bytes per
   * patch and transmit row) count against Advanced::device_memory_budget_bytes, whose default is
   * often too small; with history pulses a budget the blocks do not fit is refused at prepare.
   * Refusals: the model's value rules at setup(), at the field; what needs the carrier, the
   * bandwidth or the patch lattice (a preset or wind outside 30 MHz to 12 GHz, not_supported; an
   * automatic spacing without bandwidth; a patch total above max_patches, at the region that
   * exceeds it) when the pipeline is configured, at setup() or at execute() after a waveform
   * update, named at the typed part with nothing changed. For a platform that stays at one position
   * (no knots, knots of one position and zero velocity, a linear motion model without velocity, a
   * stationary track, or a constant-velocity or constant-turn-rate track with zero speed and no
   * turn) the model's per-block geometry rules (a transmitter within half a patch spacing of a
   * patch center, path "clutter.regions[i]"; a grazing span outside a sigma0 table,
   * "clutter.regions[i].terrain.sigma0_table") are checked by setup() and execute()
   * (invalid_argument), at its transmit offsets when its attitude is fixed or every offset is
   * zero, and otherwise (a platform on knots turning in place) at its transmit phase centers at
   * every transmit time of the dwell, each attitude interpolated as the sampled platform does
   * (with jitter, over every point within the largest offset's norm of its position, which can
   * refuse a geometry that would run); the verdict is
   * kept while the clutter, the transmit phase centers, the carrier and the bandwidth stay.
   * For a moving platform they are not checked, and a dwell that breaks one fails at run time
   * and leaves the Simulator broken. A value the model refuses is refused before the bistatic
   * refusal of land clutter.
   *
   * Terrain (SimulatorConfig::terrain, sar in either domain, monostatic): the scenario's
   * `terrain: {surface, clutter}` section and its models curf.terrain.surface and
   * curf.terrain.clutter, linked into this library; the clutter scatters after the point
   * targets, and alone without targets (the point mechanism is then not bound, as in the
   * scenario, so the frequency domain keeps SarCollection::delay_support_s; the terrain clutter
   * certifies nothing against it, and a terrain beyond the unambiguous delay c / (2
   * frequency_step_hz) wraps without a report, as in the scenario). Set by setup() only. No
   * terrain model can restart for a next collection, so every dwell after the first is a
   * pipeline built for that dwell, which regenerates the surface's layers on the GPU (the cost
   * is in docs/reference/simulation/limitations.md); any update applies the same way. The
   * ground's draws are the same in every dwell: the surface's draws are keyed by its seed and the
   * clutter's (speckle, canopy dither, motion) by its seed and the patch, and repeat in every dwell
   * of one setup(); what the clutter derives from each dwell's planned platform poses (the
   * automatic visibility interval, its knot grid, and the aperture rule of the automatic patch
   * spacing) can differ from dwell to dwell for a moving platform, and a later dwell can be refused
   * at prepare where an earlier one ran. With components.motion the vegetation moves on a clock
   * that starts at the first dwell after setup() (config.epoch, or the start of a first
   * execute(start)): a pipeline built for a later dwell sets the clutter's
   * motion_reference_epoch_gps_ns there, so dwell k equals the scenario configured for it with that
   * motion reference. Requirements, refused with the Simulator unchanged: a carrier in the C band
   * [4, 8) GHz or the X band [8, 12) GHz
   * ("waveform.carrier_hz"); a polarized capability on the transmit or receive antenna (a
   * polarized or table antenna, or an analytic pattern its mounting or beam pitches or rolls;
   * "antenna"), since the clutter's carriers are diagonal [HH, VV]; blocks of at most
   * clutter.max_block_rows pulses (the Simulator plans them so and refuses a larger
   * Advanced::pulses_per_block, "advanced.pulses_per_block"); footprint_radius_m in the
   * frequency domain only (not_supported); a layer directory whose manifest and listed files are
   * readable ("terrain.surface.layers_import", at setup() and every execute()); with the clutter's
   * automatic patch_spacing_m or visibility_interval_ns (which read the platform's pose at every
   * planned transmission when the pipeline is prepared), platform knots that cover the first
   * dwell already at setup() ("platform.times"; so do meshes with SBR, a mesh scene and wake
   * vessels, whose models read poses when the pipeline is prepared). The models'
   * value rules are checked at setup(), at the field; the rules that need the layer grid, the
   * waveform or the platform (the region on the grid and inside the surface, a patch spacing
   * that divides the layer spacing, an automatic spacing without bandwidth) are refused when
   * the pipeline is configured, at the field the model names; those that need the generated
   * layers (more trunks than max_trunks, an aperture finer than the automatic spacing, a
   * platform below the surface) when it is prepared, at "$.execution", which releases the
   * prepared pipeline. Device memory: the surface's layers (38 bytes per cell) and the clutter's
   * tables, carrier lists and row scratch are allocated by the models when the pipeline is
   * prepared, outside Advanced::device_memory_budget_bytes; an allocation that fails there is a
   * runtime failure (out_of_memory) that leaves the Simulator broken. The carrier buffers of the
   * scatter stage, sized by the clutter's capacity per transmit row, count against the budget.
   *
   * Sea (SimulatorConfig::sea, pulse_doppler and sar in either domain, monostatic): the
   * scenario's `sea: {surface, clutter}` section and its models curf.ocean_surface.sea and
   * curf.sea_clutter.ocean, linked into this library; the clutter scatters after the point
   * targets, and alone without targets (the point mechanism is then not bound, so the frequency
   * domain keeps SarCollection::delay_support_s, against which the clutter certifies nothing).
   * Set by setup() only; the update calls keep working, every dwell being rebuilt. Neither model
   * can restart for a next collection, so every dwell after the first is a pipeline built for that
   * dwell, which creates the sea and prepares the clutter again (the cost is in
   * docs/reference/simulation/limitations.md). The blocks are Advanced::pulses_per_block
   * pulses, or with 0 the smaller of the pulses and 16, and that is the clutter's max_block_rows.
   * The sea's time origin is OceanSurface::epoch, or the start of the first dwell after setup()
   * (config.epoch, or the start of a first execute(start)), which a pipeline built for a later
   * dwell writes, so the waves continue (the clutter samples the sea and places its breakers on
   * absolute GPS time) and dwell k equals the scenario configured for it with that origin. The
   * clutter's per-patch speckle, Bragg phase and modulation start afresh in every pipeline, so
   * the clutter decorrelates at every dwell boundary. Requirements, refused with the Simulator
   * unchanged (invalid_argument): no history pulses ("timing.history_pulses"); without
   * SeaClutter::frequency_hz a carrier in the C band [4, 8) GHz or the X band [8, 12) GHz, with
   * it a carrier within 1% of it ("waveform.carrier_hz"); a polarized capability on the transmit
   * or receive antenna ("antenna").
   * The models' value rules (their factories, run on the host by setup()) are refused at the
   * field their message names, and a sea without wind at "sea.surface.overrides.wind_speed_mps".
   * Device memory: the sea (up to its max_device_bytes) and the clutter's state, knot cache and
   * block scratch are allocated by the models when the pipeline is prepared, outside
   * Advanced::device_memory_budget_bytes; a sea above its max_device_bytes is refused at prepare
   * (work_limit, "$.execution", the prepared pipeline released), and an allocation that fails
   * there is a runtime failure (out_of_memory) that leaves the Simulator broken. The scatter
   * stage's carrier buffers count against the budget.
   *
   * Meshes (SimulatorConfig::meshes and mesh_scene, Terrain::objects, Sea::hulls; every mode,
   * monostatic): the scenario's `meshes` and `mesh_scene` sections, `terrain.objects` and
   * `sea.hulls`, and the models curf.complex_scene.mesh, .po, .sbr and .scene_sbr, linked into
   * this library in a build with the OptiX headers (a build without them refuses a mesh, a mesh
   * scene and a hull with not_supported, at "meshes", "mesh_scene" and "sea.hulls"; terrain
   * objects run in every build). The mesh mechanisms run in the scatter stage when it binds
   * nothing else, and otherwise in a second scatter stage whose carriers reach synthesis on
   * carrier_1, as the scenario builds them. Set by setup() only. When every mesh is a
   * scatterer table (MeshMethod::table) and there is no mesh_scene, later dwells re-arm the
   * pipeline in place like any other (the other routing rules decide): the table mechanism
   * selects each dwell's bin at its start, from that dwell's mid-dwell look, as a pipeline built
   * for the dwell would; a look outside the table's coverage is refused as at setup(). Any other
   * mesh method or a mesh_scene cannot restart for a next collection, so every dwell after the
   * first is a pipeline built for that dwell, which reads the OBJ and material files again,
   * tiles the meshes, builds the ray tracer and,
   * for SBR, discovers the paths from that dwell's pulses (so with a moving geometry N dwells are
   * not one N-dwell collection); a mesh's own linear motion is referenced to the first dwell's
   * start, so it continues. setup() reads each table file once and keeps its host and device
   * copies for as long as the configuration is in use (until the next setup() or the
   * Simulator's destruction), so neither an in-place nor a rebuilt dwell reads or uploads a table
   * again; the device copy is the same storage the table mechanisms declare. Requirements, refused
   * with the Simulator unchanged (invalid_argument): no history pulses or ramps with a mesh of
   * another method than MeshMethod::table
   * ("timing.history_pulses", "ramp.history_ramps"); the files a mesh
   * reads (sim::MeshSource) as setup() found them (size, modification time and inode), at every
   * execute() ("meshes[i].mesh.obj", ...); with a mesh of MeshMethod::sbr or table or a mesh_scene,
   * whose discovery or bin selection reads the poses when the pipeline is prepared, platform knots
   * and the knots of every motion model the dwell evaluates that cover the first dwell already at
   * setup()
   * ("platform.times", "motions[i].trajectory.times"). Every motion model that poses a mesh is
   * evaluated by the dwell, so its knots' coverage and its bounds are checked before each dwell.
   * In the bistatic geometry meshes are refused with not_supported ("meshes", or "mesh_scene")
   * before their values are read. The models' value rules are checked by setup() on the host
   * (the mesh model reads its files with its own loaders), at the field their message names; a
   * solver control set on a mesh of MeshMethod::scene or none, which takes none, is refused at
   * it; a mesh the tiler's limits refuse is work_limit. Device memory: the meshes' tracer, tiles,
   * diffuse points and path slots count against Advanced::device_memory_budget_bytes; a plan the
   * budgets do not fit is refused at prepare (work_limit, "advanced.device_memory_budget_bytes"
   * when the planner reports the device pool short, otherwise "$.execution"), which releases the
   * prepared pipeline. Before a dwell, execute() checks the tiles' sphere of each mesh posed by
   * its keys or a motion model against every transmit phase center of the radar at every
   * transmit time of the dwell, in every mode (it must not hold one; with jitter at the nominal
   * times) and, in the frequency domain, against the declared delay support (invalid_argument,
   * "meshes[i]"); the SBR paths, meshes on terrain objects and scene meshes are checked by the
   * mechanisms when the dwell runs, where a failure leaves the Simulator broken. See
   * docs/reference/simulation/simulator-config.md.
   *
   * Wakes (SimulatorConfig::wakes, with SimulatorConfig::sea; pulse_doppler and sar in either
   * domain, monostatic): the scenario's `wakes` section and its model curf.wake.vessels, linked
   * into this library in every build; the wake is the sea with each vessel's Kelvin waves, film,
   * bubbles and foam added, which the sea clutter (and a mesh scene tracing the sea) samples in
   * place of the plain sea. Each vessel is a mesh (sim::WakeVessel::mesh), so a vessel needs a
   * build with the complex scene (not_supported, "wakes.vessels"); a wake without vessels runs
   * in every build and gives the plain sea's IQ byte for byte. Set by setup() only. The wake
   * cannot restart for a next collection, so every dwell after the first is a pipeline built for
   * that dwell (with the sea's reason), which prepares the wake again; dwell k equals the scenario
   * configured for it with the sea's time origin and the vessels' motion referenced to the first
   * dwell's start. The sea clutter reads the wake outside a pipeline's run span by design (its
   * cubic stencil from t - dt to t + 2 dt, and with breaking on each one-second breaker slot's
   * start) and declares that reach when it reserves the wake; the film, bubble and foam fields
   * answer there, each vessel's as far as its motion model covers those times; so for a vessel
   * at constant speed the film, bubbles and foam of a rebuilt dwell continue one long
   * collection byte for byte (in the test, with the clutter's per-patch recursions off). A
   * vessel that changes speed is not continued so: each pipeline takes its film width, contents
   * and fade age from its mean speed over that pipeline's run. A motion model that ends inside
   * that reach
   * cuts it for its vessel (a warning names the mesh id), whose wake is then missing from the
   * reads outside what it covers. With the Kelvin
   * waves on a rebuilt dwell still differs from the long collection (about 0.2 of the peak in
   * the test), a known limitation. The Kelvin and film time
   * origins are also each pipeline's run center (nothing of the wake is pinned), and a frozen
   * wake without Wakes::frozen_epoch freezes again at each dwell's run center; the sea and the
   * vessels' motion continue. Requirements: a sea ("wakes", invalid_argument), whose clutter or
   * a mesh scene tracing it reads the wake; each vessel's mesh an index, at most once, with a
   * MeshSource::id no other vessel's mesh has ("wakes.vessels[j].mesh"); with vessels, the knots
   * of the sampled motion models on each vessel's motion chain must cover the first dwell and its
   * last window's receive span already at setup(), and with Wakes::max_age_s also that long before
   * the dwell, as the model checks the tracks when the pipeline is prepared (the platform's knots
   * are checked at execute() as usual; "motions[i].trajectory.times"). The model's value rules are
   * checked by setup() on the host, at the field its message names. Refused when the pipeline is
   * prepared (invalid_argument or not_supported at "$.execution", the prepared pipeline released
   * and the Simulator usable): a track that does not cover each component's measured history
   * (without max_age_s), a frozen epoch outside the
   * window Wakes::frozen_epoch gives, and the
   * Kelvin grids, which are admitted against 0.9 of the device memory free at that moment, so on
   * a shared GPU a dwell can be refused where it ran before. The wake's device memory is outside
   * Advanced::device_memory_budget_bytes. See docs/reference/simulation/simulator-config.md.
   *
   * Motion models (SimulatorConfig::motions, Platform::motion, TargetUpdate::plain): the
   * scenario's `kinematics` models. A platform may move by a linear, track, oscillation or
   * seakeeping model instead of knots (a linear one is the scenario's own platform keys, the
   * others the platform's `kinematics`). Plain targets move at constant velocity in the scene frame
   * or on a model. With no plain target the scene is the trajectory form (every target on the
   * shared knots; no body bound); with one it is the scenario's plain form, every model a body of
   * the scene and each trajectory target on a sampled body of its own, and every target update
   * rebuilds. The motion reference, the start of the first dwell after setup() (config.epoch, or
   * the start of a first execute(start)), is every motion clock: a re-armed pipeline keeps it,
   * and a pipeline built for a later dwell writes it as the linear platform's and each model's
   * reference epoch (a model's own `reference` excepted) and as the plain scene's anchor, so the
   * motion continues instead of restarting. Before each dwell every model the dwell evaluates,
   * and every plain target, must have a finite pose at the dwell's first and last queried
   * instants (invalid_argument, "motions[i]", "targets.plain[i]"), since a pose that is not
   * finite would fail the dwell at run time.
   *
   * Ship motion (MotionKind::seakeeping, sim::Seakeeping; with SimulatorConfig::sea, in
   * pulse_doppler and sar's time domain, monostatic): the scenario's `kinematics` with `type:
   * seakeeping` and its model curf.simulation.platform.seakeeping, a hull riding the base sea
   * (never the wakes over it) on a base motion; targets ride it, a platform moves by it (one
   * model for the ship, the platform's) and meshes ride it (rotating about the hull's center of
   * gravity). The model computes the motion from the sea: a program cannot pass it. SAR's
   * frequency domain refuses it (not_supported, "motions[i].kind"): its host certification
   * cannot evaluate the wave response. A sea without clutter (Sea::clutter absent) is the
   * surface a seakeeping model rides. Set by setup() only. The model cannot restart for a next
   * collection, so every dwell after the first is a pipeline built for that dwell, which computes
   * the response table again, spin-up included (SeakeepingMethod::wave_follower: max(5, 1.1 /
   * least damping ratio) longest natural periods before the dwell; SeakeepingMethod::rao has
   * none and is the cheap method per dwell), so a dwell costs about the same whatever its
   * length. The table is anchored to each dwell's start and begins from the steady response, so
   * the motion continues across rebuilt dwells to within the table's interpolation and the
   * decayed start transient, not bit for bit; the sea and the base are referenced to the first
   * dwell's start, and nothing of the model draws at random. The knots of a sampled model on a
   * seakeeping model's base chain must cover its response table (at setup() when the pipeline it
   * prepares evaluates the model, and at every execute(); "motions[k].trajectory.times"), and in
   * the plain scene (which reads every body at the dwell's start) explicit pulse times must start
   * within the table's lead of the dwell's start ("timing.pulse_times_s"). The host checks take the
   * base's pose and bounds, without the wave response. The model's memory is outside
   * Advanced::device_memory_budget_bytes. See docs/reference/simulation/simulator-config.md.
   *
   * Moving: the moved-to object takes the state; the moved-from object behaves as a
   * default-constructed one (or, when that allocation fails, refuses every call with
   * out_of_memory). Moving an object while a call on it is active is undefined.
   */
  class CURF_SIMULATOR_EXPORT Simulator {
   public:
    /** An empty Simulator; call setup() before anything else. */
    Simulator() noexcept;
    /** Waits for outstanding work and releases every resource. */
    ~Simulator();
    Simulator(const Simulator&) = delete;
    Simulator& operator=(const Simulator&) = delete;
    /** Take `other`'s state; `other` becomes empty. */
    Simulator(Simulator&& other) noexcept;
    /** Release this object's state, then take `other`'s; `other` becomes empty. */
    Simulator& operator=(Simulator&& other) noexcept;

    /**
     * Copy and check `config` and prepare the pipeline of the first dwell at config.epoch, with
     * the configuration's targets and beams (`SimulatorConfig::targets` and
     * `SimulatorConfig::beam`), which a first execute() with nothing pending runs as prepared.
     * Refusals, which leave the Simulator as it was (working, empty or broken):
     * - invalid_argument for a value outside its range (last_error() names the field, as
     *   "timing.prf_hz"), including a non-identity pattern_to_body on an isotropic antenna, an
     *   epoch below 0, a capacity outside the range sim::Capacity gives ("capacity.max_pulses",
     *   "capacity.max_chips"), advanced.pulses_per_block above timing.pulses, a mode or domain that
     * is not one of the enumerators, the frequency domain with a mode other than sar ("domain"),
     * and a rule between parts, among them the scenario's rules for sar: no receive array
     * ("antenna.array") and no history pulses
     *   ("timing.history_pulses"), and those of fmcw: the ramp law and schedule the FMCW
     *   models accept (a sawtooth ramp interval 1 / timing.prf_hz of at least the ramp,
     *   "timing.prf_hz"; an even ramp count for a triangle, "timing.pulses"), no transmission
     *   IDs or history pulses, no delay_sampling other than automatic ("advanced.synthesis"),
     *   a tx_sequence of the array's transmit antennas whose length divides the pulses;
     * - invalid_argument for platform roles other than none, one monostatic, or one transmitter
     *   and one receiver ("platforms[i].role"), and for two platforms with one entity ID
     *   ("platforms[1].entity_id"); in the bistatic geometry also the direct path when a
     *   receive phase center falls on the transmit one while both platforms stand still or
     *   move on the same trajectory or motion model ("advanced.synthesis.direct_path");
     * - invalid_argument for land clutter with Mode::sar ("clutter") and for a land clutter value
     *   the model refuses, at its field (see sim::LandClutter and "Land clutter" above);
     *   not_supported for land clutter in the bistatic geometry ("clutter");
     * - invalid_argument for terrain with a mode other than sar ("terrain"), for a terrain value
     *   the models refuse, at its field ("terrain.surface.spacing_m"), and for terrain's
     *   requirements (see "Terrain" above); not_supported for terrain in the bistatic geometry
     *   ("terrain") and footprint culling in the time domain
     *   ("terrain.clutter.footprint_radius_m");
     * - invalid_argument for the sea with Mode::fmcw or together with land clutter or terrain
     *   ("sea"), for a sea value the models refuse, at its field ("sea.surface.region.extent_m"),
     *   and for the sea's requirements (see "Sea" above); not_supported for the sea in the
     *   bistatic geometry ("sea");
     * - for meshes (see "Meshes" above): not_supported in a build without the complex scene
     *   ("meshes", "mesh_scene", "sea.hulls") and in the bistatic geometry ("meshes");
     *   invalid_argument for a value the models refuse, at its field ("meshes[0].mesh.obj",
     *   "meshes[0].scattering.max_tile_m", "terrain.objects[0].footprint_m"), a file that cannot be
     *   read, an index out of range, the placement and scattering rules (sim::Mesh), history
     *   pulses or ramps;
     * - invalid_argument for a motion model value outside its model's range (at its field, such
     *   as "motions[2].speed_m_s"), an oscillation base that is the model itself, out of range
     *   or on a cycle ("motions[i].base"), and a platform motion that is sampled, out of range
     *   or given with knots ("platforms[i].motion"); the explicit pulse times' rules (see
     *   sim::Timing::pulse_times_s);
     * - not_supported for three or more platforms ("platforms"); in the bistatic geometry a
     *   mode other than pulse_doppler ("mode"), a polarized or table antenna
     *   ("antenna.transmit.type", "antenna.receive.type"), an analytic pattern whose mounting
     *   pitches or rolls it ("antenna.transmit.pattern_to_body", "antenna.receive.pattern_to_body")
     *   and STC ("receiver.stc");
     * - for Mode::sar with SampleDomain::frequency: invalid_argument for a SarCollection value
     *   ("sar.scene_reference_m", "sar.delay_support_s", "sar.frequency_step_hz", the last also
     *   for a first frequency at or below 0), a nonzero timing.sample_rate_hz or sample_delay_s,
     *   a hardware noise bandwidth ("receiver.noise.bandwidth_hz"), a delay sampling other than
     *   automatic ("advanced.synthesis.delay_sampling") and intra-pulse motion
     *   ("advanced.synthesis.motion"); not_supported for a staggered PRI, jitter, non-uniform
     *   explicit pulse times, the gaussian waveform, the receive effects other than noise, phase
     *   error, gain and correction (at their field), and a track or oscillation platform
     *   ("platforms[i].motion"); and the ideal_fd waveform in any other mode or domain
     *   (not_supported, "waveform.family");
     * - not_supported for an FMCW waveform family
     * (FMCW is a mode, not a waveform; the message names SimulatorConfig::mode), several transmit
     * antennas outside fmcw, and in fmcw a staggered PRI, jitter or STC ("receiver.stc"); a device
     * index other than 0, history pulses (timing.history_pulses above 0) together with a staggered
     * PRI (timing.pri_pattern_s not empty; last_error().path "timing.pri_pattern_s") or with jitter
     *   (timing.jitter_bound_s above 0; path "timing.jitter_bound_s"), because the look-back
     *   of history pulses cannot take staggered or jittered pulse times (the message names both
     *   fields), or an STC, filter or ADC effect in a build without the receiver hardware
     *   effects;
     * - work_limit when the dwell's IDs, its collection ID (see sim::Timing::collection_id) or
     *   its byte size overflow;
     * - for SimulatorConfig::targets and SimulatorConfig::beam: update_targets()'s and
     *   update_beam(side, beam)'s value refusals at their paths ("targets.plain[0].body",
     *   "beam.transmit.azimuth_rad"); with targets given, the refusals of execute()'s coverage
     *   and geometry checks for the dwell at config.epoch, at their paths and codes (knots that
     *   do not cover it: "targets.times", "platform.times", "platforms[i].trajectory.times",
     *   "motions[i].trajectory.times"; a target on a phase center or outside the
     *   frequency-domain delay support: "targets.targets[i]", "targets.plain[i]"; the motion
     *   bounds; a pulse on the scene reference point; the meshes' geometry); and the rules that
     *   read a steered pattern, such as a beam that pitches or rolls an analytic pattern in the
     *   bistatic geometry (not_supported, "beam.receive.elevation_rad"); see "Targets and beam in
     *   the config";
     * - the pipeline's own refusals (invalid_argument, not_supported, work_limit), with the
     *   pipeline path in last_error(), including budgets the memory plan does not fit.
     * A setup() refused by a check before the pipeline is built changes nothing. One the
     * pipeline refuses at prepare (budgets, plan) has released the previously prepared
     * pipeline; everything else is kept: the configuration, the pending updates, the dwell
     * counter, the ID bookkeeping and the last dwell's outputs, so the next execute() rebuilds
     * the pipeline from them (paying one rebuild) with the same results. A runtime failure
     * leaves the Simulator broken, except one in the input checks or of the consumer stream,
     * before anything changed (see the file comment).
     * A successful setup() discards the previous state: the pending updates, the dwell
     * counter and the ID bookkeeping restart, caller output storage reverts to
     * library-owned storage, and the last dwell's outputs become invalid.
     */
    Status setup(const sim::SimulatorConfig& config) noexcept;

    /// @{
    /**
     * Replace one part from the next execute() on. The value is checked against its ranges
     * and copied now, under the rules of the mode set up; a refusal (as for setup) leaves the
     * pending state unchanged. Rules that relate two parts are checked by execute():
     * invalid_argument for a phase-error table without one phase per pulse, jitter not below
     * half of every PRI, with a sea pulses_per_block above the pulses, history pulses in the sar
     * mode,
     * and in the fmcw mode a ramp schedule the timing breaks (see setup()); not_supported for
     * a staggered PRI or jitter with history pulses, and in the fmcw mode STC or history ramps
     * beyond one block (as at setup()); in the bistatic geometry not_supported for STC
     * ("receiver.stc") and for a beam that pitches or rolls an analytic pattern (see
     * sim::Beam). Later updates of the same part replace earlier ones. update_beam rotates the
     * configured antenna patterns, not the last steered ones, and gives both antenna sides the
     * same angles, replacing a pending update of either side. update_timing does not change the
     * collection counter (see "Dwell identity"). invalid_argument before setup.
     */
    Status update_timing(const sim::Timing& timing) noexcept;
    Status update_waveform(const sim::Waveform& waveform) noexcept;
    Status update_receiver(const sim::Receiver& receiver) noexcept;
    Status update_beam(const sim::Beam& beam) noexcept;
    /// @}

    /**
     * Steer one antenna side from the next execute() on, in any geometry: `side` names the
     * pattern (antenna.transmit or antenna.receive) and `beam` its angles in the body frame of
     * the platform that carries it (see sim::Beam). The other side keeps its beam. Refusals as
     * for update_beam, naming "beam.transmit.azimuth_rad" (or receive, elevation); a `side`
     * that is not an enumerator is refused with invalid_argument (path "side"). A beam that
     * tilts an analytic pattern in the bistatic geometry is refused by execute(), which keeps
     * it pending. invalid_argument before setup.
     */
    Status update_beam(sim::AntennaSide side, const sim::Beam& beam) noexcept;

    /**
     * Replace the antennas, everything sim::SimulatorConfig::antenna holds (both patterns, a
     * table's grid, the receive array and nominal_rx_jones), from the next execute() on. The
     * value is checked as setup() checks config.antenna, with the same refusals and paths
     * ("antenna.transmit.power_gain", ...), and copied now: the caller's spans are read only
     * during the call. A table's grid is copied into new storage, unless it equals, bit for
     * bit, the applied or the pending grid of the same pattern, whose storage it then shares.
     * A refusal leaves the pending state unchanged; a later update_antenna() before execute()
     * replaces this one; a successful setup() discards it; invalid_argument before setup.
     *
     * An antenna that differs from the applied one in a field the pipeline reads always
     * rebuilds the pipeline (last_dwell() gives the reason); an equal one changes nothing. The
     * rules that relate the antennas to other parts are checked by that execute(), against
     * the configuration the dwell uses, with the refusals setup() gives for them and the update
     * left pending (in the bistatic geometry scalar patterns only; the terrain's and the sea's
     * polarization rules; nominal_rx_jones absent with a table antenna or given with two scalar
     * ones; synthesis.direct_path with a pattern that is not scalar; several transmit antennas
     * outside Mode::fmcw), a table or a channel count that the device budget or the memory plan
     * cannot hold (a refusal at the new pipeline's prepare, which has released the prepared one;
     * see execute()), and caller storage smaller than the dwell with the new channel count
     * ("storage"). From that dwell on, the output has one channel per receive-array row (1
     * without an array).
     *
     * Memory: while an update with a table is pending, the Simulator holds the applied and the
     * pending grid, 32 N M bytes each per table pattern of N by M nodes (and, during an
     * update_antenna() that replaces a pending table by another one, the earlier pending grid
     * until the call returns); while the rebuild runs, the antenna models of the previous and
     * the new pipeline also hold their host copies, 16 N M bytes each. The previous pipeline is
     * released before the new one is prepared, so device memory holds one table per pattern at
     * a time. The previously applied grid is released once the new pipeline is prepared.
     */
    Status update_antenna(const sim::Antenna& antenna) noexcept;

    /**
     * Replace every target from the next execute() on, those of SimulatorConfig::targets included
     * (plain targets included: their values as for trajectory targets, positions and velocities
     * finite, a body that indexes SimulatorConfig::motions, "targets.plain[i].body"). Each
     * target needs as many positions (and velocities, when given) as knots; the knot times must
     * increase strictly and lie within 2^35 s of the reference; derived velocities must be finite;
     * on every knot interval of h seconds, with P and V the largest |position| and |velocity|
     * components of its two knots (velocities given or derived), P, P / h, V and h V must be at
     * most DBL_MAX / 8, so the interpolation cannot overflow ("targets.targets[i].position_m[k]").
     * The pipeline's point carriers hold positions and velocities in single precision, so every
     * position component must be at most half the largest single-precision value
     * (1.7014117331926443e38 m) and every velocity component, given or derived, and every knot
     * interval's mean velocity at most the speed of light ("...position_m[k]",
     * "...velocity_m_s[k]"; for a plain target "targets.plain[i].position_m" and
     * ".velocity_m_s"); the same bounds apply to platform knots. execute() also refuses a plain
     * target without a body a component of whose position over the dwell exceeds them, and one
     * on a body whose composed position or velocity bound (the body's speed, its angular rate
     * times the target's distance from the body's origin, the target's own speed) exceeds them
     * or is not finite ("targets.plain[i]"). Targets with a silhouette area
     * need distinct IDs. Targets without one may share an ID
     * (they then share their Swerling draws). An update beyond scene.max_targets or
     * scene.max_knots raises that capacity to the larger of the need and twice the old value
     * (a rebuild); one whose forward-scatter list differs from the prepared pipeline's also
     * rebuilds (see the class comment). Refusals as for setup.
     */
    Status update_targets(const sim::TargetUpdate& update) noexcept;

    /**
     * Replace the monostatic platform's trajectory from the next execute() on; no knots make
     * the platform static. A platform that moves by a motion model (Platform::motion) stops
     * using it: the knots replace it (a rebuild), and no knots make it static at the origin.
     * Refusals as for update_targets (the interpolation bound included); attitudes need a norm
     * within 1e-3 of 1, and the slerp rate between consecutive attitudes must be finite
     * ("platform.attitude[k]"). With two platforms (bistatic) it is refused with invalid_argument
     * (path "platform"): name the platform with update_platform(entity_id, trajectory).
     */
    Status update_platform(const sim::PlatformTrajectory& trajectory) noexcept;

    /**
     * Replace the trajectory of the platform with entity ID `entity_id` from the next execute()
     * on: the transmitter's or the receiver's in the bistatic geometry (paths
     * "platforms[i].trajectory.", i its index in SimulatorConfig::platforms), or the monostatic
     * platform's (entity 1 when SimulatorConfig::platforms was empty), which is
     * update_platform(trajectory). Refusals as for update_platform(trajectory); an ID that
     * names no platform is refused with invalid_argument (path "entity_id"), and
     * invalid_argument before setup.
     */
    Status update_platform(std::int64_t entity_id,
                           const sim::PlatformTrajectory& trajectory) noexcept;

    /**
     * Start and duration of the dwell the next execute() runs, with the pending updates
     * applied: the first dwell starts at config.epoch, a later one where the last dwell ended
     * (its start plus its duration, rounded to the nanosecond as the timeline rounds it).
     * invalid_argument before setup, or when that start or the dwell's end would leave the
     * Epoch range.
     */
    Status next_dwell(Epoch& start, double& duration_s) const noexcept;

    /**
     * As next_dwell(start, duration_s), with the interval the knots must cover (see
     * sim::NextDwell): knots at start + first_query_s and start + last_query_s, or anything
     * wider, are never refused for coverage. In pulse_doppler and sar without history pulses
     * and jitter, first_query_s is 0 and knots at start and start + duration_s suffice; in fmcw
     * they suffice when ramp.origin_s is at least 0.
     */
    Status next_dwell(sim::NextDwell& next) const noexcept;

    /**
     * Write the next dwells into caller storage instead of library-owned device memory; a
     * null `storage.data` returns to library-owned storage. The library keeps its own buffer
     * (and the last dwell in it) until the next dwell needs it or the Simulator is destroyed.
     * invalid_argument before setup, for a nonzero size with a null pointer, a pointer that is
     * not 8-byte aligned, or memory that is not of the kind `storage.device` names on logical
     * device 0 (see sim::OutputStorage). The size is checked by execute(). Does not change
     * the last dwell's outputs.
     */
    Status set_output_storage(const sim::OutputStorage& storage) noexcept;

    /// @{
    /**
     * Run one whole dwell and wait until its samples are written. Applies the pending
     * updates first, in place or by a rebuild (see the class comment). execute() starts the
     * dwell where the last one ended (config.epoch for the first); execute(start) starts it at
     * `start`, which may not precede the last dwell's end.
     * Refusals, after which the pending updates stay pending and the last dwell's outputs,
     * the dwell counter and the ID bookkeeping are unchanged: invalid_argument for an
     * overlapping start ("start"), trajectories whose knots do not cover the dwell
     * ("targets.times", "platform.times", "platforms[i].trajectory.times"; see
     * next_dwell(sim::NextDwell&)), caller storage
     * that is too small ("storage"), a rule between parts (see update_timing), a motion model
     * or plain target beyond the bounds over the dwell ("motions[i]", "targets.plain[i]"; see
     * sim::MotionModel), a target that stands still exactly on a transmit or receive phase center
     * of a platform that stands still, whose scattering leg would have zero length (exact
     * coincidence only: a target a nanometer away is accepted)
     * ("targets.targets[i]", "targets.plain[i]"; a moving target or platform whose phase center
     * meets it is not foreseen), and in the frequency domain a geometry the pipeline would not
     * certify (a pulse whose phase center is on the scene reference point, "sar.scene_reference_m";
     * a target whose differential delay leaves the delay support at a pulse, "targets.targets[i]"
     * or "targets.plain[i]"); not_supported for a staggered PRI or jitter with history pulses;
     * work_limit when the dwell's IDs, collection ID or size overflow; and the pipeline's refusals
     * of a rebuilt configuration. A refusal of the rebuilt pipeline's configuration keeps the
     * prepared pipeline; one at its prepare (budgets it does not fit) or of its targets loaded
     * after prepare has released it, so the next execute() rebuilds, and is refused the same way
     * until the updates change. A runtime failure
     * leaves the Simulator broken (except one in the input checks, before anything changed; see the
     * file comment); no part of the dwell is exposed, and no copy of it writes into the output
     * storage after execute() returns.
     */
    Status execute() noexcept;
    Status execute(Epoch start) noexcept;
    /// @}

    /**
     * The last dwell's samples in device memory (library-owned or caller device or managed
     * storage). invalid_argument before the first dwell or when caller host storage holds
     * the dwell.
     */
    Status device_output(sim::DwellOutput& output) noexcept;

    /**
     * The last dwell's samples in host memory: the caller's host or managed storage, or else
     * a pinned copy the library makes once per dwell on the first call. invalid_argument
     * before the first dwell. When the pinned buffer cannot be allocated, out_of_memory is
     * returned and nothing else changes: the dwell stays available from device_output() and
     * a later host_output() tries again. A failed copy is a runtime failure.
     */
    Status host_output(sim::DwellOutput& output) noexcept;

    /** Start of the last dwell. invalid_argument before the first dwell. */
    Status dwell_start(Epoch& start) const noexcept;

    /**
     * Transmit time of each pulse of the last dwell, seconds after dwell_start(), as the
     * pipeline scheduled them (staggering and jitter included). `count` receives the number of
     * pulses; a span shorter than that is refused with invalid_argument and left unchanged.
     * invalid_argument before the first dwell.
     */
    Status pulse_times(std::span<double> times_s, std::size_t& count) const noexcept;

    /**
     * The transmission ID, waveform law and transmit antenna of each pulse of the last dwell
     * (each ramp in the fmcw mode), in pulse order (see sim::PulseInfo), on the terms of
     * pulse_times(): `count` receives the number of pulses; a span shorter than that is refused
     * with invalid_argument and left unchanged. invalid_argument before the first dwell.
     */
    Status pulse_info(std::span<sim::PulseInfo> info, std::size_t& count) const noexcept;

    /** Describe the last completed DDM dwell. Spans borrow the current configuration until the
     * next successful setup() or execute(); an uncoded dwell returns invalid_argument.
     * Each geometry span has at least one element. Default TX or RX geometry is a
     * single phase center at the body origin. Code index zero applies at the first
     * ramp, or at both ramps of the first triangle pair.
     */
    Status ddm_description(sim::DdmDescription& out) const noexcept;

    /**
     * Declared noise power per complex sample of the last dwell's output, W. A receive filter
     * uses its full impulse response for this value. Early samples in each window can have lower
     * variance. invalid_argument before the first dwell.
     */
    Status noise_power(double& power_w) const noexcept;

    /**
     * The collection of the last dwell of the sar mode, for image formation outside the
     * Simulator (see sim::SarDescription, which also states how long its spans stay valid). It
     * describes that dwell as it ran, with the timing and waveform its updates gave it, whether
     * they were applied in place or by a rebuild.
     * invalid_argument before setup, before the first dwell (path ""), and when the mode set
     * up is not sar (path "mode"), checked in that order: before the first dwell of another
     * mode the path is "". A refusal leaves `description` unchanged.
     */
    Status collection(sim::SarDescription& description) const noexcept;

    /**
     * How the last dwell applied its changes: as prepared (the first dwell after setup(), with
     * nothing to change), in place, or rebuilt, with the reason when it rebuilt (a static
     * string; see sim::DwellReport and "Applying updates"). Optional and read-only: execute()
     * chooses the route whether or not this is called. A refused execute() leaves the report of
     * the last dwell that ran (after a runtime failure the call returns that failure, as every
     * call of a broken Simulator does); a successful setup() clears it. invalid_argument before
     * the first dwell after setup().
     */
    Status last_dwell(sim::DwellReport& report) const noexcept;

    /**
     * Path and message of the last refusal or failure of a call that ran (an overlapping
     * call that was refused does not change it); empty after a success.
     */
    [[nodiscard]] const config::Error& last_error() const noexcept;

   private:
    using Impl = simulator_detail::SimulatorImpl;
    Impl* impl_ = nullptr;
  };
}  // namespace curf
